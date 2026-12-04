"""InMemoryCache：单飞、订阅、取消隔离、orphan completion。"""
import threading
import time

import pytest

from inference_proxy.memory_cache import CacheCancelled, InMemoryCache


def test_single_flight_computes_once():
    cache = InMemoryCache()
    started = threading.Event()
    calls = []

    def compute():
        calls.append(1)
        started.set()
        time.sleep(0.3)
        return "V"

    results = {}

    def writer():
        results["w"] = cache.get_or_compute("k", compute).source

    def subscriber(rid):
        started.wait(1.0)
        results[rid] = cache.get_or_compute("k", lambda: None).source

    tw = threading.Thread(target=writer)
    ts = [threading.Thread(target=subscriber, args=(f"s{i}",)) for i in range(3)]
    tw.start()
    for t in ts:
        t.start()
    tw.join()
    for t in ts:
        t.join()

    assert len(calls) == 1
    assert results == {"w": "compute", "s0": "shared-wait",
                       "s1": "shared-wait", "s2": "shared-wait"}
    assert cache.get_or_compute("k", lambda: None).source == "hit"


def test_cancel_does_not_destroy_shared_value():
    cache = InMemoryCache()
    started = threading.Event()

    def compute():
        started.set()
        time.sleep(0.4)
        return 42

    def writer():
        with pytest.raises(CacheCancelled):
            cache.get_or_compute("k", compute, is_cancelled=lambda: True)

    tw = threading.Thread(target=writer)
    tw.start()
    started.wait(1.0)
    tw.join()
    # 写者自身取消，结果依然保留
    assert cache.get_ready("k") == 42
    assert cache.stats.orphan_completions == 1


def test_subscriber_cancel_keeps_writer_running():
    cache = InMemoryCache()
    started = threading.Event()

    def compute():
        started.set()
        time.sleep(0.4)
        return "kept"

    def writer():
        cache.get_or_compute("k", compute)

    tw = threading.Thread(target=writer)
    tw.start()
    started.wait(1.0)

    t0 = time.perf_counter()
    with pytest.raises(CacheCancelled):
        cache.get_or_compute(
            "k", lambda: None,
            is_cancelled=lambda: time.perf_counter() - t0 > 0.1,
        )
    tw.join()
    assert cache.get_ready("k") == "kept"
    assert cache.stats.orphan_completions == 1


def test_ready_entry_survives_any_cancel():
    cache = InMemoryCache()
    cache.get_or_compute("k", lambda: "ready")
    # 已就绪条目的取消回调不应影响值
    cr = cache.get_or_compute("k", lambda: None, is_cancelled=lambda: True)
    assert cr.value == "ready"
    assert cache.get_ready("k") == "ready"
