#!/usr/bin/env python3
"""正确性场景 2：预处理规则升级后，旧结果不能交给新版。

验证需求第二条的四个层面：
  A. 键空间隔离：同输入在 v1/v2 下 request_key 不同、向量内容不同。
  B. 落盘隔离：v1 产物物理上位于版本目录，v2 缓存看不到、不会复用，
     且把 v1 产物手动塞进 v2 目录会被产物头校验拒绝（隔离到 .stale/）。
  C. 进程内隔离：升级后旧条目对新键不可见；clear 后新键全部重算。
  D. 模型门控：按 v1 训练的模型工件在 v2 规则下严格模式拒绝启动
     （防止旧规则分布的模型消费新规则向量）；非严格模式给出显式告警标记。
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference_proxy import config  # noqa: E402
from inference_proxy.data import load_dataset  # noqa: E402
from inference_proxy.disk_cache import DiskCache  # noqa: E402
from inference_proxy.memory_cache import InMemoryCache  # noqa: E402
from inference_proxy.model_core import ModelCore  # noqa: E402
from inference_proxy.preprocess import (  # noqa: E402
    current_rule, payload_header, preprocess, request_key, set_rule_version,
)


def test_key_and_vector_isolation() -> None:
    print("[A] 键空间与向量内容隔离")
    text = "the senate election policy with the new governor and tax reform"
    r1 = set_rule_version(1)
    r2 = set_rule_version(2)
    v1, v2 = preprocess(text, r1), preprocess(text, r2)
    k1, k2 = request_key(text, r1), request_key(text, r2)
    assert k1 != k2 and k1.startswith("v1-") and k2.startswith("v2-")
    assert not (v1 == v2).all(), "v1/v2 规则输出必须不同"
    # 同版本可复现
    assert (preprocess(text, r1) == v1).all()
    print(f"    OK: {k1[:22]}... != {k2[:22]}... 向量差异单元数 = {int((v1 != v2).sum())}")
    set_rule_version(1)


def test_disk_version_isolation() -> None:
    print("[B] 落盘版本目录隔离 + 旧产物头校验拒绝")
    root = Path("/tmp/infproxy_version_test")
    shutil.rmtree(root, ignore_errors=True)
    r1 = set_rule_version(1)
    text = "gpu shader rendering texture framebuffer polygon mesh"
    key1 = request_key(text, r1)
    d1 = DiskCache(root, r1.version, r1.content_hash())
    cr = d1.get_or_compute(key1, lambda: (preprocess(text, r1), payload_header(text, r1)))
    assert cr.source == "compute" and d1.artifact_count() == 1

    # 升级到 v2：新缓存实例看不到 v1 的任何产物
    r2 = set_rule_version(2)
    d2 = DiskCache(root, r2.version, r2.content_hash())
    assert d2.artifact_count() == 0
    assert d2.version_dir != d1.version_dir
    key2 = request_key(text, r2)
    cr2 = d2.get_or_compute(key2, lambda: (preprocess(text, r2), payload_header(text, r2)))
    assert cr2.source == "compute", "v2 首请求必须重算，绝不允许复用 v1"
    assert d1.artifact_count() == 1 and d2.artifact_count() == 1, "两版本各自独立留存"

    # 攻击/误操作：把 v1 产物复制进 v2 目录并伪装成 v2 的键
    import pickle
    forged = d2._artifact(key2)
    with open(d1._artifact(key1), "rb") as fh:
        v1_blob = pickle.load(fh)
    v1_blob["header"]["request_key"] = key2  # 只改键，版本/内容哈希仍是 v1
    with open(forged, "wb") as fh:
        pickle.dump(v1_blob, fh)
    before = d2.stats.rejected_stale
    cr3 = d2.get_or_compute(
        key2, lambda: (preprocess(text, r2), payload_header(text, r2))
    )
    assert d2.stats.rejected_stale == before + 1, "伪造/陈旧产物必须被头校验拦截"
    assert cr3.source == "compute", "拦截后必须用当前规则重算"
    assert not forged.exists() or d2.stale_dir.exists(), "陈旧产物应被隔离"
    # 重算结果必须等于 v2 直算
    assert (cr3.value == preprocess(text, r2)).all()
    print("    OK: v2 不复用 v1；伪装的 v1 产物被头校验拒绝并隔离，随后按 v2 重算")
    shutil.rmtree(root, ignore_errors=True)
    set_rule_version(1)


def test_memory_version_isolation() -> None:
    print("[C] 进程内缓存升级隔离")
    cache = InMemoryCache()
    texts = ["orbit lunar module docking", "benchball pitcher slider count",
             "raytrace shading normal vector"]
    r1 = set_rule_version(1)
    for t in texts:
        cache.get_or_compute(request_key(t, r1), lambda t=t: preprocess(t, r1))
    assert len(cache) == 3
    r2 = set_rule_version(2)
    # 新键在旧缓存里一个都看不到
    for t in texts:
        assert cache.get_ready(request_key(t, r2)) is None
    # 升级流程：清旧缓存（模拟代理滚动重启时的版本切换动作）
    cache.clear()
    assert len(cache) == 0
    for t in texts:
        cr = cache.get_or_compute(request_key(t, r2), lambda t=t: preprocess(t, r2))
        assert cr.source == "compute"
        assert (cr.value == preprocess(t, r2)).all()
    assert len(cache) == 3
    print("    OK: 升级后旧键不可见，clear + 全量重算，无一条旧结果泄漏给新版")
    set_rule_version(1)


def test_model_gating() -> None:
    print("[D] 模型工件规则门控（v1 模型 vs v2 规则）")
    r2 = set_rule_version(2)
    # 严格模式：拒绝启动
    try:
        ModelCore(config.MODEL_DIR, config.MODEL_A, r2, strict_rule=True)
        raise AssertionError("严格模式必须拒绝规则不匹配的模型")
    except RuntimeError as exc:
        assert "拒绝启动" in str(exc)
        print("    严格模式拒绝启动 OK:", str(exc)[:80], "...")
    # 非严格模式：允许加载但显式带 mismatch 标记（调用方负责风险）
    core = ModelCore(config.MODEL_DIR, config.MODEL_A, r2, strict_rule=False)
    assert core.rule_mismatch is True
    print("    非严格模式带 mismatch 标记 OK: rule_mismatch =", core.rule_mismatch)

    # 同版本正常加载
    r1 = set_rule_version(1)
    core_ok = ModelCore(config.MODEL_DIR, config.MODEL_A, r1, strict_rule=True)
    assert core_ok.rule_mismatch is False
    print("    同版本正常加载 OK")


def test_end_to_end_upgrade() -> None:
    print("[E] 端到端：v1 缓存 -> 升级 v2 -> 新批次全部重算且结果与直算一致")
    from inference_proxy.proxy import InProcessBackend

    dataset = load_dataset(n_train=800, n_test=120)
    texts = dataset.test_texts[:6]
    cold = {config.MODEL_A: 0.3, config.MODEL_B: 0.3}

    # v1 跑一批，缓存被 v1 向量填满
    set_rule_version(1)
    backend = InProcessBackend(config.MODEL_DIR, cold)
    backend.start()
    backend.prefetch(texts)
    backend.wait_ready()
    handles = [backend.submit(t, config.MODEL_B) for t in texts]
    backend.wait_all(handles)
    v1_rows = [h.result.as_row() for h in handles]
    assert all(r["cache"]["cache_source"] == "hit" for r in v1_rows)
    backend.close()

    # 代理滚动升级到 v2：新进程/新缓存，模型按非严格模式（仅本测试允许）标注 mismatch
    set_rule_version(2)
    backend2 = InProcessBackend(config.MODEL_DIR, cold, strict_rule=False)
    backend2.start()
    backend2.prefetch(texts)
    backend2.wait_ready()
    handles2 = [backend2.submit(t, config.MODEL_B) for t in texts]
    backend2.wait_all(handles2)
    v2_rows = [h.result.as_row() for h in handles2]
    backend2.close()
    # 预取已用 v2 规则重算，请求命中的是 v2 产物，且与 v2 直算预测一致
    rule2 = current_rule()
    core = ModelCore(config.MODEL_DIR, config.MODEL_B, rule2, strict_rule=False)
    for row, text in zip(v2_rows, texts):
        assert row["status"] == "done"
        direct = core.predict(preprocess(text, rule2))
        assert row["prediction"]["label"] == direct.label
        assert row["prediction"]["proba"] == list(direct.proba)
    # v1/v2 预测分布允许变化（规则真的变了），记录变化比例作为证据
    changed = sum(
        1 for a, b in zip(v1_rows, v2_rows)
        if a["prediction"]["label"] != b["prediction"]["label"]
    )
    print(f"    OK: 升级后 {len(v2_rows)} 条全部按 v2 重算并与直算一致；"
          f"其中 {changed} 条标签相对 v1 发生变化（证明规则差异真实生效）")
    set_rule_version(1)


def main() -> None:
    test_key_and_vector_isolation()
    test_disk_version_isolation()
    test_memory_version_isolation()
    test_model_gating()
    test_end_to_end_upgrade()
    report = {
        "scenario": "rule_upgrade_isolation",
        "result": "PASS",
        "checks": [
            "v1/v2 缓存键与向量内容隔离",
            "落盘版本目录隔离，伪装的旧产物被头校验拒绝并隔离",
            "进程内升级后旧键不可见，全量重算无泄漏",
            "v1 模型在 v2 规则下严格模式拒绝启动",
            "端到端升级后新批次按新规则重算且与直算一致",
        ],
    }
    out = config.RESULTS_DIR / "scenario_rule_upgrade.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("PASS ->", out)


if __name__ == "__main__":
    main()
