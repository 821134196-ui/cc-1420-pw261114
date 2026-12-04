"""进程内存观测：直接解析 /proc，不引入第三方依赖。

指标：
- RSS（常驻物理页）：每个进程各自的驻留量；多进程场景会把共享页重复计入。
- PSS（比例分摊）：共享页按共享它的进程数平摊，是比较"进程内 vs 多进程"
  真实物理内存成本的公平口径。仅 Linux 提供。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


def read_rss_kb(pid: int) -> int:
    """从 /proc/<pid>/statm 读常驻页数（页大小通常 4 KiB）。"""
    try:
        with open(f"/proc/{pid}/statm") as fh:
            fields = fh.read().split()
        rss_pages = int(fields[1])
        return rss_pages * (4096 // 1024)
    except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
        return 0


def read_smaps_rollup_kb(pid: int) -> dict[str, int]:
    """解析 /proc/<pid>/smaps_rollup，返回 Rss/Pss/Private/PShared 等 KiB 字典。"""
    out: dict[str, int] = {}
    try:
        with open(f"/proc/{pid}/smaps_rollup") as fh:
            for line in fh:
                if ":" not in line:
                    continue
                name, rest = line.split(":", 1)
                if name in ("Rss", "Pss", "Private_Clean", "Private_Dirty",
                            "Shared_Clean", "Shared_Dirty"):
                    out[name] = int(rest.strip().split()[0])
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    return out


@dataclass
class MemorySnapshot:
    ts: float
    rss_kb: int
    pss_kb: int
    private_kb: int
    per_process: dict = field(default_factory=dict)


class MemorySampler(threading.Thread):
    """后台周期性采样一组进程的内存，保留峰值与末次值。"""

    def __init__(self, pids: list[int], interval_s: float = 0.05) -> None:
        super().__init__(daemon=True, name="mem-sampler")
        self.pids = list(pids)
        self.interval_s = interval_s
        self._stop_evt = threading.Event()
        self.snapshots: list[MemorySnapshot] = []
        self.peak_rss_kb = 0
        self.peak_pss_kb = 0

    def run(self) -> None:
        t0 = time.perf_counter()
        while not self._stop_evt.is_set():
            per_proc, total_rss, total_pss, total_priv = {}, 0, 0, 0
            for pid in self.pids:
                rollup = read_smaps_rollup_kb(pid)
                rss = rollup.get("Rss", read_rss_kb(pid))
                pss = rollup.get("Pss", rss)  # 无 rollup 时退化为 RSS（偏保守）
                priv = rollup.get("Private_Clean", 0) + rollup.get("Private_Dirty", 0)
                per_proc[pid] = {"rss_kb": rss, "pss_kb": pss, "private_kb": priv}
                total_rss += rss
                total_pss += pss
                total_priv += priv
            snap = MemorySnapshot(
                ts=time.perf_counter() - t0,
                rss_kb=total_rss,
                pss_kb=total_pss,
                private_kb=total_priv,
                per_process=per_proc,
            )
            self.snapshots.append(snap)
            self.peak_rss_kb = max(self.peak_rss_kb, total_rss)
            self.peak_pss_kb = max(self.peak_pss_kb, total_pss)
            self._stop_evt.wait(self.interval_s)

    def stop(self) -> MemorySnapshot:
        self._stop_evt.set()
        self.join(timeout=2.0)
        return self.snapshots[-1] if self.snapshots else MemorySnapshot(0, 0, 0, 0, {})

    def summary(self) -> dict:
        if not self.snapshots:
            return {}
        last = self.snapshots[-1]
        return {
            "samples": len(self.snapshots),
            "steady_rss_kb": last.rss_kb,
            "peak_rss_kb": self.peak_rss_kb,
            "steady_pss_kb": last.pss_kb,
            "peak_pss_kb": self.peak_pss_kb,
            "steady_private_kb": last.private_kb,
            "per_process": last.per_process,
        }
