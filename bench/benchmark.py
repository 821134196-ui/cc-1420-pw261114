#!/usr/bin/env python3
"""主基准：同一批请求分别驱动两条共享路径，逐请求对照等待与内存。

两条路径使用：
- 完全相同的请求文本、提交节奏
- 完全相同的冷启延迟序列（固定种子抽取，逐模型一致）
- 同一批训练好的模型工件

输出 results/benchmark_<ts>/：
- per_request_inprocess.csv / per_request_subprocess.csv（逐请求计时与缓存来源）
- summary.json（内存、等待构成、冷启事件、磁盘占用）
- parity.json（逐请求结果对照）
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference_proxy import config  # noqa: E402
from inference_proxy.data import load_dataset  # noqa: E402
from inference_proxy.memory import MemorySampler  # noqa: E402
from inference_proxy.preprocess import current_rule, set_rule_version  # noqa: E402
from inference_proxy.proxy import InProcessBackend, SubprocessBackend  # noqa: E402
from inference_proxy.worker import sample_cold_starts  # noqa: E402


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    flat = []
    for r in rows:
        row = dict(r)
        cache = row.pop("cache", None) or {}
        pred = row.pop("prediction", None) or {}
        row.update({f"cache_{k}": v for k, v in cache.items()})
        row["pred_label"] = pred.get("label")
        row["pred_name"] = pred.get("label_name")
        row["pred_proba"] = json.dumps(pred.get("proba", []))
        flat.append(row)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(flat[0].keys()))
        writer.writeheader()
        writer.writerows(flat)


def run_path(backend, texts, prefetch_texts, n_per_model, inter_arrival):
    """跑一条路径，返回 (逐请求 rows, 内存摘要, 缓存字节, 冷启事件, 缓存统计)。"""
    backend.start()
    # 冷启窗口内只预取指定比例的公共向量；其余在请求到达时按需单飞计算
    backend.prefetch(prefetch_texts)

    sampler = MemorySampler(backend.worker_pids(), interval_s=0.05)
    sampler.start()
    try:
        handles = []
        for i in range(n_per_model):
            text = texts[i % len(texts)]
            for model in config.MODEL_NAMES:
                handles.append(backend.submit(text, model))
            time.sleep(inter_arrival)  # 固定提交节奏，两条路径一致
        backend.wait_ready()
        backend.wait_all(handles, timeout=180)
    finally:
        sampler.stop()
        mem_summary = sampler.summary()
        cache_bytes = backend.cache_bytes()
        cache_stats = backend.cache_stats()
        cold_events = getattr(backend, "cold_events", [])
        backend.close()
    rows = [h.result.as_row() for h in handles]
    return rows, mem_summary, cache_bytes, cold_events, cache_stats


def summarize(rows, mem, cache_bytes, cold_events, backend_name, cache_stats):
    done = [r for r in rows if r["status"] == "done"]
    by_source = {}
    for r in done:
        s = (r["cache"] or {}).get("cache_source", "?")
        by_source.setdefault(s, []).append(r)
    lat = [r["total_latency_s"] for r in done]
    waits = [(r["cache"] or {}).get("cache_wait_s", 0.0) for r in done]
    computes = [(r["cache"] or {}).get("cache_compute_s", 0.0) for r in done]
    # 冷启排队时间 = 提交到模型就绪之间的等待（就绪前请求只能排队）
    cold_queue = [
        max(0.0, (r["model_ready_at"] or 0.0) - r["t_submit"])
        for r in done
    ]
    return {
        "backend": backend_name,
        "n_requests": len(rows),
        "n_done": len(done),
        "n_cancelled": sum(1 for r in rows if r["status"] == "cancelled"),
        "cache_sources": {k: len(v) for k, v in by_source.items()},
        "cache_backend_stats": cache_stats,
        "latency_s": {
            "mean": round(sum(lat) / len(lat), 4) if lat else None,
            "p50": round(sorted(lat)[len(lat) // 2], 4) if lat else None,
            "p90": round(sorted(lat)[int(len(lat) * 0.9)], 4) if lat else None,
            "max": round(max(lat), 4) if lat else None,
            "sum": round(sum(lat), 4) if lat else None,
        },
        "cache_wait_s": {
            "mean": round(sum(waits) / len(waits), 6) if waits else None,
            "sum": round(sum(waits), 6),
        },
        "cache_compute_s": {"sum": round(sum(computes), 6)},
        "cold_queue_s": {
            "mean": round(sum(cold_queue) / len(cold_queue), 4) if cold_queue else None,
            "max": round(max(cold_queue), 4) if cold_queue else None,
        },
        "memory": mem,
        "shared_cache_bytes": cache_bytes,
        "cold_events": cold_events,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-model", type=int, default=24)
    ap.add_argument("--inter-arrival", type=float, default=0.12)
    ap.add_argument("--prefetch-frac", type=float, default=0.5,
                    help="冷启窗口内预取的请求比例；其余按需单飞计算")
    ap.add_argument("--mp-context", choices=["fork", "spawn"], default="fork",
                    help="子进程启动方式：fork 冷启由 sleep 主导，spawn 含真实 import 开销")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    set_rule_version(1)
    rule = current_rule()
    dataset = load_dataset(n_train=800, n_test=120)
    texts = dataset.test_texts[: args.n_per_model]
    n_prefetch = max(1, int(round(args.n_per_model * args.prefetch_frac)))
    prefetch_texts = texts[:n_prefetch]

    # 同一序列的冷启延迟，两条路径逐模型一致
    delays = sample_cold_starts(len(config.MODEL_NAMES))
    cold = dict(zip(config.MODEL_NAMES, delays))

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else config.RESULTS_DIR / f"benchmark_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[bench] rule=v{rule.version}({rule.content_hash()[:8]}) "
          f"requests={args.n_per_model * 2} prefetch={n_prefetch}/{args.n_per_model} "
          f"mp={args.mp_context} cold_starts={ {k: round(v,3) for k,v in cold.items()} }")

    # ---- 路径 1：进程内共享 ----
    print("[bench] === 路径1: 进程内共享 (InMemoryCache) ===")
    mem_backend = InProcessBackend(config.MODEL_DIR, cold)
    rows_mem, memsum_mem, bytes_mem, cold_mem, stats_mem = run_path(
        mem_backend, texts, prefetch_texts, args.n_per_model, args.inter_arrival
    )
    summary_mem = summarize(
        rows_mem, memsum_mem, bytes_mem, cold_mem, "inprocess", stats_mem
    )
    _write_csv(out_dir / "per_request_inprocess.csv", rows_mem)
    print(f"[bench] 完成 {summary_mem['n_done']} 条, "
          f"延迟均值 {summary_mem['latency_s']['mean']}s, 来源 {summary_mem['cache_sources']}, "
          f"峰值RSS {summary_mem['memory'].get('peak_rss_kb')} KiB")

    # ---- 路径 2：子进程 + 落盘共享（独立空目录）----
    print("[bench] === 路径2: 子进程落盘共享 (DiskCache) ===")
    disk_root = Path("/tmp/infproxy_bench_disk")
    shutil.rmtree(disk_root, ignore_errors=True)
    disk_backend = SubprocessBackend(
        config.MODEL_DIR, disk_root, cold, mp_context=args.mp_context
    )
    rows_disk, memsum_disk, bytes_disk, cold_events, stats_disk = run_path(
        disk_backend, texts, prefetch_texts, args.n_per_model, args.inter_arrival
    )
    summary_disk = summarize(
        rows_disk, memsum_disk, bytes_disk, cold_events,
        "subprocess-disk", stats_disk
    )
    _write_csv(out_dir / "per_request_subprocess.csv", rows_disk)
    print(f"[bench] 完成 {summary_disk['n_done']} 条, "
          f"延迟均值 {summary_disk['latency_s']['mean']}s, 来源 {summary_disk['cache_sources']}, "
          f"峰值RSS {summary_disk['memory'].get('peak_rss_kb')} KiB, 磁盘 {bytes_disk} B")

    # ---- 逐请求对照 ----
    parity = check_parity(rows_mem, rows_disk)
    with open(out_dir / "parity.json", "w") as fh:
        json.dump(parity, fh, indent=2, ensure_ascii=False)
    with open(out_dir / "summary.json", "w") as fh:
        json.dump(
            {
                "experiment": {
                    "n_per_model": args.n_per_model,
                    "inter_arrival_s": args.inter_arrival,
                    "prefetch_frac": args.prefetch_frac,
                    "n_prefetch": n_prefetch,
                    "mp_context": args.mp_context,
                },
                "rule": {"version": rule.version, "content_hash": rule.content_hash()},
                "cold_starts_scheduled": cold,
                "inprocess": summary_mem,
                "subprocess_disk": summary_disk,
                "parity": parity["summary"],
            },
            fh, indent=2, ensure_ascii=False,
        )
    print(f"[bench] 逐请求对照: {parity['summary']}")
    print(f"[bench] 产物目录: {out_dir}")


def check_parity(rows_a, rows_b):
    """两条路径必须同序、同状态、同预测。"""
    mismatches = []
    assert len(rows_a) == len(rows_b), "两条路径请求数不一致"
    for i, (a, b) in enumerate(zip(rows_a, rows_b)):
        if a["model"] != b["model"]:
            mismatches.append({"index": i, "field": "model"})
            continue
        if a["status"] != b["status"]:
            mismatches.append({"index": i, "field": "status",
                               "a": a["status"], "b": b["status"]})
            continue
        if a["status"] != "done":
            continue
        pa, pb = a["prediction"], b["prediction"]
        if pa["label"] != pb["label"] or pa["proba"] != pb["proba"]:
            mismatches.append({"index": i, "model": a["model"],
                               "field": "prediction",
                               "a_label": pa["label"], "b_label": pb["label"]})
    return {
        "summary": {
            "compared": len(rows_a),
            "mismatches": len(mismatches),
            "all_equal": not mismatches,
        },
        "mismatches": mismatches,
    }


if __name__ == "__main__":
    main()
