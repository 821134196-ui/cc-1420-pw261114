"""两种缓存后端的公共类型与统计口径。"""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class CacheResult:
    """一次 get_or_compute 的结果与可观测信息。"""

    key: str
    value: object
    # hit          : 结果已存在，直接取用
    # shared-wait  : 另一个调用方正在计算/写入，本调用方等它完成后复用
    # compute      : 本调用方成为单飞写者，亲自计算
    source: str
    wait_seconds: float
    compute_seconds: float

    def as_row(self) -> dict:
        return {
            "cache_key": self.key,
            "cache_source": self.source,
            "cache_wait_s": round(self.wait_seconds, 6),
            "cache_compute_s": round(self.compute_seconds, 6),
        }


@dataclass
class CacheStats:
    hits: int = 0
    shared_waits: int = 0
    computes: int = 0
    rejected_stale: int = 0          # 读到版本/头不匹配的产物并拒绝
    orphan_completions: int = 0      # 订阅者全部取消后仍跑完的共享计算
    wait_seconds: float = 0.0
    compute_seconds: float = 0.0
    bytes_served: int = 0

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class Clock:
    """统一计时入口，方便测试里 monkeypatch。"""

    @staticmethod
    def now() -> float:
        return time.perf_counter()
