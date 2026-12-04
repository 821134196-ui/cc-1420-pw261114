"""进程内共享缓存：单飞（single-flight）Future + 订阅者引用计数。

核心不变量（对应需求第一条）：
- 同一个 key 全局只计算一次，并发调用方共享同一个计算。
- 取消 = 退订。调用方可以放弃等待，但**不能**取消不属于自己的共享计算；
  即使所有订阅者都走了，计算也会跑完并把结果留在缓存里（记 orphan_completions），
  后来者（比如仍在冷启动的另一个模型）照样命中。
- 已 READY 的条目不会被任何取消动作移除，只有显式 clear / 版本切换才清空。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

from .cache_base import CacheResult, CacheStats, Clock

RUNNING = "running"
READY = "ready"
FAILED = "failed"


class CacheCancelled(Exception):
    """调用方在拿到共享结果前主动取消（共享计算本身不受影响）。"""


@dataclass
class _Entry:
    key: str
    cond: threading.Condition
    state: str = RUNNING
    value: object = None
    error: BaseException | None = None
    refcount: int = 0          # 正在等待该条目完成的订阅者数
    compute_seconds: float = 0.0


class InMemoryCache:
    def __init__(self, name: str = "memory") -> None:
        self.name = name
        self._lock = threading.RLock()
        self._entries: dict[str, _Entry] = {}
        self.stats = CacheStats()

    # ------------------------------------------------------------------ 基础查询
    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._entries.keys())

    def ready_keys(self) -> list[str]:
        with self._lock:
            return [e.key for e in self._entries.values() if e.state == READY]

    def get_ready(self, key: str):
        """非阻塞读取已完成条目，未完成/不存在返回 None。"""
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry.state == READY:
                return entry.value
            return None

    # ------------------------------------------------------------------ 主路径
    def get_or_compute(
        self,
        key: str,
        compute_fn: Callable[[], object],
        is_cancelled: Callable[[], bool] | None = None,
    ) -> CacheResult:
        """返回共享结果；调用方用完必须调 release(key)。

        is_cancelled: 可选轮询回调，返回 True 时调用方放弃等待并抛 CacheCancelled，
                      但共享计算（若存在）继续执行、结果继续落缓存。
        """
        is_cancelled = is_cancelled or (lambda: False)
        t0 = Clock.now()

        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                # 本调用方成为单飞写者；refcount 只统计"订阅者"，写者自己不占名额
                entry = _Entry(key=key, cond=threading.Condition(self._lock))
                entry.refcount = 0
                self._entries[key] = entry
                is_writer = True
            elif entry.state == READY:
                self.stats.hits += 1
                self.stats.wait_seconds += Clock.now() - t0
                return CacheResult(key, entry.value, "hit", Clock.now() - t0, 0.0)
            elif entry.state == FAILED:
                raise entry.error
            else:
                # 已有写者在算 -> 订阅
                entry.refcount += 1
                is_writer = False

        if not is_writer:
            return self._wait_subscriber(entry, t0, is_cancelled)

        # 写者路径：计算不可取消（这是共享公共数据）
        c0 = Clock.now()
        try:
            value = compute_fn()
        except BaseException as exc:  # noqa: BLE001 - 失败也要唤醒订阅者
            compute_s = Clock.now() - c0
            with self._lock:
                entry.state = FAILED
                entry.error = exc
                entry.compute_seconds = compute_s
                entry.cond.notify_all()
            raise
        compute_s = Clock.now() - c0

        with self._lock:
            entry.state = READY
            entry.value = value
            entry.compute_seconds = compute_s
            self.stats.computes += 1
            self.stats.compute_seconds += compute_s
            if entry.refcount == 0:
                # 所有订阅者都取消了，结果依然保留——这正是要验证的保证
                self.stats.orphan_completions += 1
            entry.cond.notify_all()

        total_wait = Clock.now() - t0
        if is_cancelled():
            # 写者自己的请求被取消：结果留在缓存供他人复用，本调用方退出
            # （写者不占订阅名额，无需退订）
            raise CacheCancelled(key)
        return CacheResult(key, value, "compute", total_wait, compute_s)

    def _wait_subscriber(self, entry: _Entry, t0: float, is_cancelled) -> CacheResult:
        with self._lock:
            while entry.state == RUNNING:
                if is_cancelled():
                    self._unsubscribe(entry)
                    raise CacheCancelled(entry.key)
                entry.cond.wait(timeout=0.05)
            if is_cancelled():
                self._unsubscribe(entry)
                raise CacheCancelled(entry.key)
            if entry.state == FAILED:
                raise entry.error
            wait_s = Clock.now() - t0
            self.stats.shared_waits += 1
            self.stats.wait_seconds += wait_s
            return CacheResult(entry.key, entry.value, "shared-wait", wait_s, 0.0)

    def _unsubscribe(self, entry: _Entry) -> None:
        with self._lock:
            entry.refcount -= 1

    # ------------------------------------------------------------------ 维护
    def clear(self) -> None:
        """版本切换/场景清理时调用；普通取消绝不会走到这里。"""
        with self._lock:
            self._entries.clear()

    def memory_bytes(self) -> int:
        """估算当前缓存占用的进程内字节数（numpy 向量按 nbytes 精确统计）。"""
        total = 0
        with self._lock:
            for entry in self._entries.values():
                if entry.state == READY:
                    value = entry.value
                    total += getattr(value, "nbytes", 0) or 0
        return total
