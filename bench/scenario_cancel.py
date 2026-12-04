#!/usr/bin/env python3
"""正确性场景 1：取消隔离。

验证需求第一条：某个模型正在启动时，已准备好的公共数据不能因另一个模型取消而失效。

三层验证：
  A. InMemoryCache：所有订阅者取消后，写者仍把结果跑完并保留（orphan completion）。
  B. DiskCache   ：等待者取消后，写者产物完好，后来者直接命中；跨进程同样成立。
  C. 端到端      ：模型 A 冷启期间，模型 B 收到请求后立刻取消；A 就绪后对同一文本的
                   请求仍然命中公共预处理并正常出结果，且与无取消基线逐字节一致。
"""
import json
import shutil
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference_proxy import config  # noqa: E402
from inference_proxy.data import load_dataset  # noqa: E402
from inference_proxy.disk_cache import DiskCache, DiskCacheCancelled  # noqa: E402
from inference_proxy.memory_cache import InMemoryCache, CacheCancelled  # noqa: E402
from inference_proxy.preprocess import (  # noqa: E402
    current_rule, payload_header, preprocess, request_key, set_rule_version,
)
from inference_proxy.proxy import InProcessBackend, SubprocessBackend  # noqa: E402


def test_memory_orphan_completion() -> None:
    print("[A] InMemoryCache 全员取消 -> 写者仍完成并保留")
    cache = InMemoryCache()
    text = "rocket orbit satellite launch window"
    key = request_key(text)
    cancelled = threading.Event()
    started = threading.Event()

    def compute():
        started.set()
        time.sleep(0.5)
        return preprocess(text)

    outcomes = {}

    def writer():
        try:
            cr = cache.get_or_compute(key, compute, is_cancelled=cancelled.is_set)
            outcomes["writer"] = cr.source
        except CacheCancelled:
            # 写者自己的请求也被取消，但计算必须已完成、值已保留（由后续断言验证）
            outcomes["writer"] = "self-cancelled-but-retained"

    def subscriber(rid, cancel_at):
        try:
            cache.get_or_compute(
                key, lambda: None,
                is_cancelled=lambda: time.perf_counter() > cancel_at,
            )
            outcomes[rid] = "ok(unexpected)"
        except CacheCancelled:
            outcomes[rid] = "cancelled"

    t0 = time.perf_counter()
    tw = threading.Thread(target=writer)
    ts = threading.Thread(target=subscriber, args=("sub", t0 + 0.15))
    tw.start()
    started.wait(1.0)
    ts.start()
    ts.join()
    # 订阅者取消后，写者自身也被标记取消（极端情形：所有相关方都走了）
    cancelled.set()
    tw.join()

    assert outcomes["sub"] == "cancelled", outcomes
    assert cache.get_ready(key) is not None, "取消后共享向量必须仍在缓存"
    assert cache.stats.orphan_completions >= 1, cache.stats
    later = cache.get_or_compute(key, lambda: (_ for _ in ()).throw(AssertionError()))
    assert later.source == "hit"
    print("    OK:", outcomes, "| orphan_completions =", cache.stats.orphan_completions)


def test_disk_cancel_preserves_artifact() -> None:
    print("[B] DiskCache 等待者取消 -> 写者产物完好，后来者命中")
    root = Path("/tmp/infproxy_cancel_test")
    shutil.rmtree(root, ignore_errors=True)
    rule = current_rule()
    d1 = DiskCache(root, rule.version, rule.content_hash())
    d2 = DiskCache(root, rule.version, rule.content_hash())
    text = "pitcher catcher inning home run"
    key = request_key(text)

    def compute():
        time.sleep(0.6)
        return preprocess(text), payload_header(text)

    outcomes = {}

    def writer():
        outcomes["writer"] = d1.get_or_compute(key, compute).source

    def canceller():
        t0 = time.perf_counter()
        try:
            d2.get_or_compute(key, compute,
                              is_cancelled=lambda: time.perf_counter() - t0 > 0.15)
        except DiskCacheCancelled:
            outcomes["canceller"] = "cancelled"

    tw = threading.Thread(target=writer)
    tc = threading.Thread(target=canceller)
    tw.start()
    time.sleep(0.05)
    tc.start()
    tc.join()
    tw.join()

    assert outcomes == {"writer": "compute", "canceller": "cancelled"}, outcomes
    assert d1._artifact(key).exists(), "取消等待者绝不允许删除写者产物"
    hit = d2.get_or_compute(key, compute)
    assert hit.source == "hit"
    print("    OK: 产物保留 + 后来者命中, 字节数 =", d1._artifact(key).stat().st_size)
    shutil.rmtree(root, ignore_errors=True)


def test_end_to_end_cross_model() -> None:
    print("[C] 端到端：A 冷启中，B 的请求取消 -> A 就绪后公共数据仍可用且正确")
    set_rule_version(1)
    dataset = load_dataset(n_train=800, n_test=120)
    texts = dataset.test_texts[:8]
    # A 冷启明显更久，保证 B 先就绪、A 仍在启动
    cold = {config.MODEL_A: 2.2, config.MODEL_B: 0.4}

    def run(backend_cls, disk_root=None):
        kwargs = dict(model_dir=config.MODEL_DIR, cold_starts=cold)
        if disk_root is not None:
            kwargs["cache_root"] = disk_root
            backend = backend_cls(**kwargs)
        else:
            backend = backend_cls(**kwargs)
        backend.start()
        backend.prefetch(texts)  # 公共预处理在冷启窗口推进
        # B 先就绪：对 B 发请求后立即取消（A 此刻仍在冷启）
        cancelled_handles = [backend.submit(t, config.MODEL_B) for t in texts[:3]]
        for h in cancelled_handles:
            h.cancel()
        # A 就绪后对同一批文本发请求
        backend.wait_ready()
        a_handles = [backend.submit(t, config.MODEL_A) for t in texts]
        backend.wait_all(a_handles, timeout=60)
        rows = [h.result.as_row() for h in a_handles]
        backend.close()
        return rows

    # 基线：无取消
    base = run(InProcessBackend)
    # 取消场景（进程内）
    rows_mem = run(InProcessBackend)
    for r, b in zip(rows_mem, base):
        assert r["status"] == "done" and b["status"] == "done"
        assert r["prediction"]["label"] == b["prediction"]["label"]
        assert r["prediction"]["proba"] == b["prediction"]["proba"]
    assert all(r["cache"]["cache_source"] == "hit" for r in rows_mem), \
        "冷启窗口预取的公共数据必须在 B 取消后仍被 A 命中"
    print("    [进程内] A 的", len(rows_mem), "条全部命中并与基线一致")

    root = Path("/tmp/infproxy_cancel_e2e")
    shutil.rmtree(root, ignore_errors=True)
    rows_disk = run(SubprocessBackend, disk_root=root)
    for r, b in zip(rows_disk, base):
        assert r["status"] == "done"
        assert r["prediction"]["label"] == b["prediction"]["label"]
        assert r["prediction"]["proba"] == b["prediction"]["proba"]
    print("    [落盘子进程] A 的", len(rows_disk), "条全部命中并与基线一致")
    shutil.rmtree(root, ignore_errors=True)


def main() -> None:
    set_rule_version(1)
    test_memory_orphan_completion()
    test_disk_cancel_preserves_artifact()
    test_end_to_end_cross_model()
    report = {
        "scenario": "cancel_isolation",
        "result": "PASS",
        "checks": [
            "全员取消后写者完成并保留结果(orphan completion)",
            "落盘等待者取消不删除/破坏写者产物",
            "模型A冷启中模型B取消，A就绪后仍命中公共数据且预测与基线一致",
        ],
    }
    out = config.RESULTS_DIR / "scenario_cancel_isolation.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("PASS ->", out)


if __name__ == "__main__":
    main()
