"""DiskCache：跨进程 flock 单飞、原子写、版本隔离、陈旧产物拒绝。"""
import pickle
import shutil
import threading
import time
from pathlib import Path

import pytest

from inference_proxy.disk_cache import DiskCache, DiskCacheCancelled
from inference_proxy.preprocess import (
    current_rule, payload_header, preprocess, request_key, set_rule_version,
)


@pytest.fixture()
def cache_root(tmp_path):
    root = tmp_path / "diskcache"
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(autouse=True)
def rule_v1():
    set_rule_version(1)
    return current_rule()


def _make_disk(root):
    rule = current_rule()
    return DiskCache(root, rule.version, rule.content_hash())


def test_hit_compute_and_atomic_artifact(cache_root):
    disk = _make_disk(cache_root)
    text = "galaxy nebula telescope cosmic"
    key = request_key(text)
    cr = disk.get_or_compute(
        key, lambda: (preprocess(text), payload_header(text))
    )
    assert cr.source == "compute"
    artifact = disk._artifact(key)
    assert artifact.exists()
    # 无临时文件残留
    assert not list(disk.version_dir.glob("*.tmp.*"))
    # 第二次命中，不重算
    cr2 = disk.get_or_compute(
        key, lambda: (_ for _ in ()).throw(AssertionError("must not recompute"))
    )
    assert cr2.source == "hit"


def test_in_process_single_flight_via_lock(cache_root):
    d1, d2 = _make_disk(cache_root), _make_disk(cache_root)
    text = "pitcher catcher inning"
    key = request_key(text)
    out = {}

    def compute():
        time.sleep(0.5)
        return preprocess(text), payload_header(text)

    def w1():
        out["w1"] = d1.get_or_compute(key, compute).source

    def w2():
        time.sleep(0.1)
        out["w2"] = d2.get_or_compute(key, compute).source

    t1, t2 = threading.Thread(target=w1), threading.Thread(target=w2)
    t1.start(); t2.start(); t1.join(); t2.join()
    assert out == {"w1": "compute", "w2": "shared-wait"}
    assert d1.artifact_count() == 1


def test_cancel_waiter_preserves_artifact(cache_root):
    d1, d2 = _make_disk(cache_root), _make_disk(cache_root)
    text = "senate governor amendment"
    key = request_key(text)

    def compute():
        time.sleep(0.6)
        return preprocess(text), payload_header(text)

    done = threading.Event()

    def writer():
        d1.get_or_compute(key, compute)
        done.set()

    def canceller():
        t0 = time.perf_counter()
        with pytest.raises(DiskCacheCancelled):
            d2.get_or_compute(
                key, compute,
                is_cancelled=lambda: time.perf_counter() - t0 > 0.15,
            )

    tw = threading.Thread(target=writer)
    tc = threading.Thread(target=canceller)
    tw.start(); time.sleep(0.05); tc.start(); tc.join(); tw.join()
    assert done.is_set()
    assert d1._artifact(key).exists()
    assert d2.get_or_compute(key, compute).source == "hit"


def test_stale_header_rejected_and_quarantined(cache_root):
    disk = _make_disk(cache_root)
    text = "rendering shader texture"
    key = request_key(text)
    disk.get_or_compute(
        key, lambda: (preprocess(text), payload_header(text))
    )
    # 篡改产物头
    artifact = disk._artifact(key)
    with open(artifact, "wb") as fh:
        pickle.dump(
            {"header": {"rule_version": 99, "rule_content_hash": "bogus",
                        "request_key": key},
             "value": "stale"},
            fh,
        )
    before = disk.stats.rejected_stale
    cr = disk.get_or_compute(
        key, lambda: (preprocess(text), payload_header(text))
    )
    assert disk.stats.rejected_stale == before + 1
    assert cr.source == "compute"
    assert any(disk.stale_dir.glob("*.rejected"))


def test_version_directories_are_isolated(cache_root):
    r1 = set_rule_version(1)
    d1 = DiskCache(cache_root, r1.version, r1.content_hash())
    text = "orbit mars rover"
    d1.get_or_compute(
        request_key(text, r1),
        lambda: (preprocess(text, r1), payload_header(text, r1)),
    )
    r2 = set_rule_version(2)
    d2 = DiskCache(cache_root, r2.version, r2.content_hash())
    assert d2.artifact_count() == 0
    assert d2.version_dir != d1.version_dir
    cr = d2.get_or_compute(
        request_key(text, r2),
        lambda: (preprocess(text, r2), payload_header(text, r2)),
    )
    assert cr.source == "compute"
    assert d1.artifact_count() == 1 and d2.artifact_count() == 1
    set_rule_version(1)


# ------------------------------------------------- 真正的跨进程 flock 单飞
def _cross_process_writer(conn, root, version, content_hash, key, text_payload):
    """独立进程写者：持锁计算并落盘。"""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from inference_proxy.disk_cache import DiskCache
    from inference_proxy.preprocess import make_rule, preprocess, payload_header

    rule = make_rule(version)
    disk = DiskCache(Path(root), version, content_hash)

    def compute():
        import time
        conn.send("started")
        time.sleep(0.8)
        return preprocess(text_payload, rule), payload_header(text_payload, rule)

    cr = disk.get_or_compute(key, compute)
    conn.send(cr.source)
    conn.close()


def test_real_cross_process_single_flight(cache_root):
    """两个独立 OS 进程竞争同一键：必须一个 compute、一个 shared-wait。"""
    import multiprocessing as mp

    rule = current_rule()
    text = "multiprocess flock contention rocket"
    key = request_key(text)
    ctx = mp.get_context("fork")

    p_conn, c_conn = ctx.Pipe()
    p1 = ctx.Process(
        target=_cross_process_writer,
        args=(c_conn, str(cache_root), rule.version,
              rule.content_hash(), key, text),
    )
    p1.start()
    c_conn.close()
    assert p_conn.recv() == "started"  # 等子进程进入计算（已持锁）

    d_parent = DiskCache(cache_root, rule.version, rule.content_hash())
    t0 = time.perf_counter()
    cr = d_parent.get_or_compute(
        key, lambda: (_ for _ in ()).throw(AssertionError("父进程不应重算"))
    )
    waited = time.perf_counter() - t0
    assert cr.source == "shared-wait"
    assert waited >= 0.7, "父进程必须真实等待子进程释放 flock"
    assert p_conn.recv() == "compute"
    p1.join()
    assert p1.exitcode == 0
    assert d_parent.artifact_count() == 1
