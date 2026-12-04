"""独立子进程 worker：模拟带可变冷启时长的模型服务。

通信协议（multiprocessing Pipe，两端收发 Python 对象）：
  parent -> worker : {"kind": "request", "id": ..., "text": ...}
                     {"kind": "cancel", "id": ...}
                     {"kind": "shutdown"}
  worker -> parent : {"kind": "cold_start_begin", ...}
                     {"kind": "ready", "cold_start_s": ...}
                     {"kind": "response", "id": ..., "prediction": ..., "cache": {...}}
                     {"kind": "cancelled", "id": ...}
                     {"kind": "error", "id": ..., "error": ...}

冷启期间 worker 不响应 request（请求在父进程的每模型队列里排队），这正是要测量的
"模型正在启动"窗口。冷启延迟由父进程按固定种子抽取后传入，保证两条对照路径
拿到完全相同的延迟序列。
"""
from __future__ import annotations

import random
import time
from pathlib import Path

from . import config
from .disk_cache import DiskCache, DiskCacheCancelled
from .model_core import ModelCore
from .preprocess import make_rule, payload_header, preprocess, request_key


def worker_main(conn, model_name: str, model_dir: str, rule_version: int,
                rule_content_hash: str, n_features: int, cold_start_s: float,
                cache_root: str, strict_rule: bool) -> None:
    """子进程入口。必须保持 import 安全（spawn 模式下重新 import 本模块）。"""
    started = time.perf_counter()
    conn.send({"kind": "cold_start_begin", "model": model_name,
               "cold_start_s": cold_start_s})

    # ---- 可变冷启：真实 sleep，模拟加载权重/初始化运行时 ----------------
    time.sleep(cold_start_s)

    rule = make_rule(rule_version, n_features)
    # 防御：重建出的规则内容哈希必须与父进程一致，否则立即拒绝启动
    assert rule.content_hash() == rule_content_hash, "子进程规则与父进程不一致"

    core = ModelCore(
        model_dir=Path(model_dir),
        model_name=model_name,
        rule=rule,
        strict_rule=strict_rule,
    )
    disk = DiskCache(
        root=Path(cache_root),
        rule_version=rule_version,
        rule_content_hash=rule_content_hash,
    )

    cancelled: set = set()
    conn.send({"kind": "ready", "model": model_name,
               "cold_start_s": cold_start_s,
               "actual_start_s": time.perf_counter() - started})

    try:
        while True:
            if not conn.poll(timeout=0.05):
                continue
            msg = conn.recv()
            kind = msg["kind"]
            if kind == "shutdown":
                break
            if kind == "cancel":
                cancelled.add(msg["id"])
                continue
            if kind != "request":
                continue

            req_id = msg["id"]
            text = msg["text"]
            key = request_key(text, rule)

            def compute():
                vec = preprocess(text, rule)
                return vec, payload_header(text, rule)

            try:
                cr = disk.get_or_compute(
                    key, compute, is_cancelled=lambda: req_id in cancelled
                )
            except DiskCacheCancelled:
                conn.send({"kind": "cancelled", "id": req_id, "model": model_name})
                cancelled.discard(req_id)
                continue

            if req_id in cancelled:
                # 预处理已完成并落盘（公共数据保住了），但本请求不再推理
                conn.send({"kind": "cancelled", "id": req_id, "model": model_name})
                cancelled.discard(req_id)
                continue

            pred = core.predict(cr.value)
            conn.send({
                "kind": "response",
                "id": req_id,
                "model": model_name,
                "prediction": pred.to_jsonable(),
                "cache": cr.as_row(),
            })
    finally:
        conn.close()


def sample_cold_starts(n: int, seed: int | None = None) -> list[float]:
    """固定种子抽取冷启延迟，使两条对照路径使用同一序列。"""
    rng = random.Random(config.SEED if seed is None else seed)
    return [rng.uniform(config.COLD_START_LOW, config.COLD_START_HIGH) for _ in range(n)]
