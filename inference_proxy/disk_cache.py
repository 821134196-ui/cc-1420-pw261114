"""落盘共享缓存：版本目录 + flock 单飞 + 原子 rename + 产物头校验。

对应需求的两条保证：
1. 取消不会破坏公共数据：等待者取消只是不再等锁，绝不删文件；拿到锁的写者
   一旦开始写就写到底（临时文件 -> fsync -> 原子 replace），其它进程随后直接命中。
2. 版本隔离：每个规则版本有独立目录，键里也带版本；读取时再校验产物头，
   任何版本/内容哈希/维度不符的产物都拒绝交付并隔离到 .stale/，绝不交给新版。
"""
from __future__ import annotations

import fcntl
import os
import pickle
import shutil
import threading
from pathlib import Path
from typing import Callable

from .cache_base import CacheResult, CacheStats, Clock

LOCK_WAIT_TIMEOUT_S = 120.0
_POLL_INTERVAL_S = 0.05


class DiskCacheCancelled(Exception):
    """等待者在拿到共享产物前主动取消（磁盘上的任何数据都不受影响）。"""


class StaleArtifactError(Exception):
    """产物头与当前规则不匹配。"""


class DiskCache:
    def __init__(self, root: Path, rule_version: int, rule_content_hash: str) -> None:
        self.root = Path(root)
        self.rule_version = rule_version
        self.rule_content_hash = rule_content_hash
        # 版本目录本身就是隔离边界：v1 的写者物理上不可能覆盖 v2 的文件
        self.version_dir = self.root / f"v{rule_version}-{rule_content_hash}"
        self.stale_dir = self.version_dir / ".stale"
        self.version_dir.mkdir(parents=True, exist_ok=True)
        self.stale_dir.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self.stats = CacheStats()

    # ------------------------------------------------------------------ 路径
    def _artifact(self, key: str) -> Path:
        return self.version_dir / f"{key}.pkl"

    def _lockfile(self, key: str) -> Path:
        return self.version_dir / f"{key}.lock"

    # ------------------------------------------------------------------ 校验
    def _validate_header(self, header: dict, key: str) -> None:
        checks = {
            "rule_version": header.get("rule_version") == self.rule_version,
            "rule_content_hash": header.get("rule_content_hash")
            == self.rule_content_hash,
            "request_key": header.get("request_key") == key,
        }
        bad = [name for name, ok in checks.items() if not ok]
        if bad:
            raise StaleArtifactError(f"产物头校验失败字段={bad} header={header}")

    # ------------------------------------------------------------------ 主路径
    def get_or_compute(
        self,
        key: str,
        compute_fn: Callable[[], tuple[object, dict]],
        is_cancelled: Callable[[], bool] | None = None,
    ) -> CacheResult:
        is_cancelled = is_cancelled or (lambda: False)
        t0 = Clock.now()
        artifact = self._artifact(key)

        # 第一次检查（无锁快路径）
        loaded = self._try_load(artifact, key)
        if loaded is not None:
            wait_s = Clock.now() - t0
            self.stats.hits += 1
            self.stats.wait_seconds += wait_s
            return CacheResult(key, loaded, "hit", wait_s, 0.0)

        lock_path = self._lockfile(key)
        with open(lock_path, "w") as lock_fh:
            if not self._acquire(lock_fh, is_cancelled, t0):
                raise DiskCacheCancelled(key)
            try:
                # 双检：可能在等锁期间别的进程已经写完
                loaded = self._try_load(artifact, key)
                if loaded is not None:
                    wait_s = Clock.now() - t0
                    self.stats.shared_waits += 1
                    self.stats.wait_seconds += wait_s
                    return CacheResult(key, loaded, "shared-wait", wait_s, 0.0)

                # 成为写者：计算与落盘不可取消
                c0 = Clock.now()
                value, header = compute_fn()
                self._validate_header(header, key)
                self._atomic_write(artifact, {"header": header, "value": value})
                compute_s = Clock.now() - c0
                self.stats.computes += 1
                self.stats.compute_seconds += compute_s

                if is_cancelled():
                    # 写者自身请求已取消：文件照样保留供他人复用
                    self.stats.orphan_completions += 1
                    raise DiskCacheCancelled(key)
                total = Clock.now() - t0
                return CacheResult(key, value, "compute", total, compute_s)
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _acquire(self, lock_fh, is_cancelled, t0: float) -> bool:
        """非阻塞抢锁 + 轮询，使等待可被调用方取消（取消不动任何数据）。"""
        while True:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                if is_cancelled():
                    return False
                if Clock.now() - t0 > LOCK_WAIT_TIMEOUT_S:
                    raise TimeoutError("等待磁盘缓存锁超时")
                # 短睡由 condition 风格轮询实现；等待期间不持有锁
                import time

                time.sleep(_POLL_INTERVAL_S)

    def _try_load(self, artifact: Path, key: str):
        if not artifact.exists():
            return None
        try:
            with open(artifact, "rb") as fh:
                blob = pickle.load(fh)
            self._validate_header(blob["header"], key)
            return blob["value"]
        except (OSError, pickle.PickleError, KeyError, StaleArtifactError):
            # 坏文件/旧版本产物：绝不交付，隔离后触发重算
            self.stats.rejected_stale += 1
            quarantine = self.stale_dir / f"{artifact.name}.rejected"
            try:
                shutil.move(str(artifact), str(quarantine))
            except OSError:
                pass
            return None

    @staticmethod
    def _atomic_write(artifact: Path, payload: dict) -> None:
        tmp = artifact.with_suffix(f".tmp.{os.getpid()}")
        with open(tmp, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, artifact)
        # 目录项落盘，保证崩溃后 rename 可见
        dir_fd = os.open(artifact.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    # ------------------------------------------------------------------ 观测/维护
    def total_bytes(self) -> int:
        total = 0
        for p in self.version_dir.rglob("*.pkl"):
            total += p.stat().st_size
        return total

    def artifact_count(self) -> int:
        return sum(1 for _ in self.version_dir.glob("*.pkl"))

    def clear(self) -> None:
        """只清当前版本目录；新版本永远不会通过这里动到别的版本。"""
        shutil.rmtree(self.version_dir, ignore_errors=True)
        self.version_dir.mkdir(parents=True, exist_ok=True)
        self.stale_dir.mkdir(parents=True, exist_ok=True)
