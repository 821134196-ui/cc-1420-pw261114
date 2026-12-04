"""推理代理：统一封装两条共享路径。

InProcessBackend  : 同一进程内多个模型线程 + InMemoryCache（进程内共享向量）
SubprocessBackend : 每模型一个独立子进程（可变冷启）+ DiskCache（落盘共享向量）

两者暴露完全相同的接口，benchmark 用同一批请求分别驱动，逐请求对照：
    start() -> prefetch(texts) -> submit(text, model) / cancel(handle)
    -> wait_all() -> close()
"""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import config
from .cache_base import Clock
from .disk_cache import DiskCache
from .memory_cache import InMemoryCache, CacheCancelled
from .model_core import ModelCore, Prediction
from .preprocess import (
    current_rule,
    payload_header,
    preprocess,
    request_key,
)
from .worker import worker_main


@dataclass
class InferenceResult:
    request_id: str
    model: str
    text: str
    prediction: Prediction | None = None
    status: str = "pending"            # pending / done / cancelled / error
    cache: dict | None = None
    error: str | None = None
    # 计时（秒，全部相对批次起点）
    t_submit: float = 0.0
    t_first_byte: float | None = None  # 拿到共享预处理结果的时刻
    t_done: float | None = None
    t_cancel: float | None = None
    model_ready_at: float | None = None

    @property
    def total_latency_s(self) -> float | None:
        if self.t_done is None:
            return None
        return self.t_done - self.t_submit

    def as_row(self) -> dict:
        row = {
            "request_id": self.request_id,
            "model": self.model,
            "status": self.status,
            "cache": self.cache,
            "total_latency_s": round(self.total_latency_s, 6)
            if self.total_latency_s is not None else None,
            "t_submit": round(self.t_submit, 6),
            "t_first_byte": round(self.t_first_byte, 6)
            if self.t_first_byte is not None else None,
            "t_done": round(self.t_done, 6) if self.t_done is not None else None,
            "model_ready_at": round(self.model_ready_at, 6)
            if self.model_ready_at is not None else None,
            "prediction": self.prediction.to_jsonable() if self.prediction else None,
            "error": self.error,
        }
        return row


class _Handle:
    def __init__(self, result: InferenceResult) -> None:
        self.result = result
        self._done = threading.Event()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    def cancel(self) -> None:
        raise NotImplementedError


# ============================================================ 进程内后端
class InProcessBackend:
    name = "inprocess"

    def __init__(self, model_dir: Path, cold_starts: dict[str, float],
                 prefetch_during_coldstart: bool = True,
                 strict_rule: bool = True) -> None:
        self.model_dir = Path(model_dir)
        self.cold_starts = dict(cold_starts)
        self.prefetch_during_coldstart = prefetch_during_coldstart
        self.strict_rule = strict_rule
        self.cache = InMemoryCache("shared-preprocess")
        self._cores: dict[str, ModelCore] = {}
        self._ready: dict[str, threading.Event] = {}
        self._ready_at: dict[str, float] = {}
        self._queues: dict[str, "queue.Queue"] = {}
        self._workers: list[threading.Thread] = []
        self._prefetch_pool = ThreadPoolExecutor(max_workers=8)
        self._handles: dict[str, _InProcHandle] = {}
        self._t0 = Clock.now()
        self._started = False
        self._closed = False
        self.rule = current_rule()
        self.cold_events: list[dict] = []

    # ------------------------------------------------------------ 生命周期
    def start(self) -> None:
        self._t0 = Clock.now()
        for name in config.MODEL_NAMES:
            self._ready[name] = threading.Event()
            self._queues[name] = queue.Queue()

        starter = threading.Thread(target=self._cold_start_loop, daemon=True)
        starter.start()
        self._started = True

    def _cold_start_loop(self) -> None:
        # 两个模型并行冷启（与子进程后端的独立进程并行 sleep 对称）
        starters = [
            threading.Thread(
                target=self._cold_start_one, args=(name,), daemon=True,
                name=f"coldstart-{name}",
            )
            for name in config.MODEL_NAMES
        ]
        for t in starters:
            t.start()

    def _cold_start_one(self, name: str) -> None:
        t_begin = Clock.now()
        delay = self.cold_starts[name]
        time.sleep(delay)  # 可变冷启：与落盘路径同分布、同序列
        self._cores[name] = ModelCore(
            self.model_dir, name, self.rule, strict_rule=self.strict_rule
        )
        ready_at = Clock.now() - self._t0
        self._ready_at[name] = ready_at
        self.cold_events.append({
            "model": name,
            "scheduled_s": delay,
            "actual_s": Clock.now() - t_begin,
            "ready_at": ready_at,
        })
        self._ready[name].set()

        t = threading.Thread(
            target=self._model_loop, args=(name,), daemon=True,
            name=f"model-{name}",
        )
        t.start()
        self._workers.append(t)

    def prefetch(self, texts: list[str]) -> None:
        """冷启窗口内预计算公共预处理，结果进共享缓存（跨模型复用）。"""
        if not self.prefetch_during_coldstart:
            return
        for text in texts:
            key = request_key(text, self.rule)
            if self.cache.get_ready(key) is not None:
                continue
            self._prefetch_pool.submit(self._prefetch_one, key, text)
        # 不阻塞：预取在后台进行，模型就绪后自然命中

    def _prefetch_one(self, key: str, text: str) -> None:
        try:
            self.cache.get_or_compute(key, lambda: preprocess(text, self.rule))
        except Exception:  # 预取失败不致命，正式请求路径会重算
            pass

    # ------------------------------------------------------------ 请求
    def submit(self, text: str, model: str) -> _Handle:
        result = InferenceResult(
            request_id=uuid.uuid4().hex[:12], model=model, text=text,
            t_submit=Clock.now() - self._t0,
        )
        handle = _InProcHandle(result)
        self._handles[result.request_id] = handle
        self._queues[model].put(result.request_id)
        return handle

    def _model_loop(self, model: str) -> None:
        q = self._queues[model]
        core = self._cores[model]
        while not self._closed:
            try:
                req_id = q.get(timeout=0.1)
            except queue.Empty:
                continue
            handle = self._handles.get(req_id)
            if handle is None:
                continue
            r = handle.result
            r.model_ready_at = self._ready_at.get(model)
            if handle.cancelled:
                r.status, r.t_cancel = "cancelled", Clock.now() - self._t0
                handle._signal()
                continue
            key = request_key(r.text, self.rule)
            try:
                cr = self.cache.get_or_compute(
                    key,
                    lambda: preprocess(r.text, self.rule),
                    is_cancelled=lambda: handle.cancelled,
                )
            except CacheCancelled:
                r.status, r.t_cancel = "cancelled", Clock.now() - self._t0
                handle._signal()
                continue
            r.t_first_byte = Clock.now() - self._t0
            r.cache = cr.as_row()
            r.prediction = core.predict(cr.value)
            r.status, r.t_done = "done", Clock.now() - self._t0
            handle._signal()

    def wait_ready(self, timeout: float = 60.0) -> None:
        for ev in self._ready.values():
            ev.wait(timeout)

    def wait_all(self, handles: list[_Handle], timeout: float = 120.0) -> None:
        deadline = Clock.now() + timeout
        for h in handles:
            h.wait(max(0.0, deadline - Clock.now()))

    def close(self) -> None:
        self._closed = True
        self._prefetch_pool.shutdown(wait=False, cancel_futures=True)
        time.sleep(0.15)
        self.cache.clear()

    # ------------------------------------------------------------ 观测
    def worker_pids(self) -> list[int]:
        # 进程内后端只有当前进程
        return [os.getpid()]

    def cache_bytes(self) -> int:
        return self.cache.memory_bytes()

    def cache_stats(self) -> dict:
        return self.cache.stats.as_dict()


class _InProcHandle(_Handle):
    def __init__(self, result: InferenceResult) -> None:
        super().__init__(result)
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def _signal(self) -> None:
        self._done.set()


# ============================================================ 子进程 + 落盘后端
class SubprocessBackend:
    name = "subprocess-disk"

    def __init__(self, model_dir: Path, cache_root: Path,
                 cold_starts: dict[str, float],
                 prefetch_during_coldstart: bool = True,
                 strict_rule: bool = True,
                 mp_context: str = "fork") -> None:
        self.model_dir = Path(model_dir)
        self.cache_root = Path(cache_root)
        self.cold_starts = dict(cold_starts)
        self.prefetch_during_coldstart = prefetch_during_coldstart
        self.strict_rule = strict_rule
        self.mp_context = mp_context
        self.rule = current_rule()
        self._ctx = mp.get_context(mp_context)
        self._procs: dict[str, mp.Process] = {}
        self._conns: dict[str, mp.connection.Connection] = {}
        self._ready: dict[str, threading.Event] = {}
        self._ready_at: dict[str, float] = {}
        self._handles: dict[str, _SubHandle] = {}
        self._prefetch_pool = ThreadPoolExecutor(max_workers=8)
        self._reader: threading.Thread | None = None
        self._t0 = Clock.now()
        self._closed = False
        self._disk: DiskCache | None = None
        self.cold_events: list[dict] = []

    def start(self) -> None:
        self._t0 = Clock.now()
        self._disk = DiskCache(
            self.cache_root, self.rule.version, self.rule.content_hash()
        )
        for name in config.MODEL_NAMES:
            self._ready[name] = threading.Event()
            parent_conn, child_conn = self._ctx.Pipe(duplex=True)
            p = self._ctx.Process(
                target=worker_main,
                name=f"worker-{name}",
                args=(
                    child_conn, name, str(self.model_dir),
                    self.rule.version, self.rule.content_hash(),
                    self.rule.n_features, self.cold_starts[name],
                    str(self.cache_root), self.strict_rule,
                ),
            )
            p.start()
            child_conn.close()
            self._procs[name] = p
            self._conns[name] = parent_conn
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def prefetch(self, texts: list[str]) -> None:
        """父进程在冷启窗口把共享向量预写进磁盘缓存（带版本头）。"""
        if not self.prefetch_during_coldstart:
            return
        for text in texts:
            self._prefetch_pool.submit(self._prefetch_one, text)

    def _prefetch_one(self, text: str) -> None:
        key = request_key(text, self.rule)
        try:
            self._disk.get_or_compute(
                key,
                lambda: (preprocess(text, self.rule), payload_header(text, self.rule)),
            )
        except Exception:
            pass

    def submit(self, text: str, model: str) -> _Handle:
        result = InferenceResult(
            request_id=uuid.uuid4().hex[:12], model=model, text=text,
            t_submit=Clock.now() - self._t0,
        )
        handle = _SubHandle(result, self._conns[model])
        self._handles[result.request_id] = handle
        self._conns[model].send(
            {"kind": "request", "id": result.request_id, "text": text}
        )
        return handle

    def _read_loop(self) -> None:
        conns = dict(self._conns)
        pending = set(conns)
        while pending and not self._closed:
            for name in list(pending):
                conn = conns[name]
                try:
                    if not conn.poll(0.05):
                        continue
                    msg = conn.recv()
                except (EOFError, BrokenPipeError):
                    pending.discard(name)
                    continue
                kind = msg.get("kind")
                if kind == "ready":
                    self._ready_at[name] = Clock.now() - self._t0
                    self.cold_events.append({
                        "model": name,
                        "scheduled_s": msg.get("cold_start_s"),
                        "actual_s": msg.get("actual_start_s"),
                        "ready_at": self._ready_at[name],
                    })
                    self._ready[name].set()
                elif kind in ("response", "cancelled", "error"):
                    handle = self._handles.get(msg.get("id"))
                    if handle is None:
                        continue
                    r = handle.result
                    r.model_ready_at = self._ready_at.get(name)
                    if kind == "response":
                        r.prediction = Prediction(
                            model=msg["prediction"]["model"],
                            label=msg["prediction"]["label"],
                            label_name=msg["prediction"]["label_name"],
                            proba=msg["prediction"]["proba"],
                        )
                        r.cache = msg["cache"]
                        r.t_first_byte = Clock.now() - self._t0
                        r.status, r.t_done = "done", Clock.now() - self._t0
                    elif kind == "cancelled":
                        r.status, r.t_cancel = "cancelled", Clock.now() - self._t0
                    else:
                        r.status, r.error = "error", msg.get("error")
                        r.t_done = Clock.now() - self._t0
                    handle._signal()

    def wait_ready(self, timeout: float = 60.0) -> None:
        for ev in self._ready.values():
            ev.wait(timeout)

    def wait_all(self, handles: list[_Handle], timeout: float = 120.0) -> None:
        deadline = Clock.now() + timeout
        for h in handles:
            h.wait(max(0.0, deadline - Clock.now()))

    def close(self) -> None:
        self._closed = True
        for conn in self._conns.values():
            try:
                conn.send({"kind": "shutdown"})
            except (BrokenPipeError, OSError):
                pass
        for p in self._procs.values():
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self._prefetch_pool.shutdown(wait=False, cancel_futures=True)

    def worker_pids(self) -> list[int]:
        # 内存口径必须包含父进程（预取池、读线程、父进程运行时都在这里）
        pids = [os.getpid()]
        pids += [p.pid for p in self._procs.values() if p.is_alive()]
        # 去重（fork 模式下子进程 pid 不会等于父进程，防御性处理）
        return list(dict.fromkeys(pids))

    def cache_stats(self) -> dict:
        return self._disk.stats.as_dict() if self._disk else {}

    def cache_bytes(self) -> int:
        return self._disk.total_bytes() if self._disk else 0


class _SubHandle(_Handle):
    def __init__(self, result: InferenceResult, conn) -> None:
        super().__init__(result)
        self._conn = conn
        self._cancel_sent = False

    def cancel(self) -> None:
        if self._cancel_sent:
            return
        self._cancel_sent = True
        try:
            self._conn.send({"kind": "cancel", "id": self.result.request_id})
        except (BrokenPipeError, OSError):
            pass

    def _signal(self) -> None:
        self._done.set()
