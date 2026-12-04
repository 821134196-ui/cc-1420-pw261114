"""预处理器：确定性、版本隔离、缓存键构成。"""
import numpy as np

from inference_proxy.preprocess import (
    make_rule, preprocess, request_key, set_rule_version,
)


def test_deterministic_same_version():
    rule = set_rule_version(1)
    text = "satellite orbit launch rocket mission"
    a = preprocess(text, rule)
    b = preprocess(text, rule)
    assert a.dtype == np.float32
    assert np.array_equal(a, b)


def test_l1_normalized():
    rule = set_rule_version(1)
    vec = preprocess("the rocket orbit launch shuttle galaxy", rule)
    # 全部为停用词之外的不同 token 时无碰撞，L1 归一化后总和为 1
    assert abs(float(vec.sum()) - 1.0) < 1e-6
    assert (vec >= 0).all()


def test_empty_text_zero_vector():
    rule = set_rule_version(1)
    vec = preprocess("", rule)
    assert vec.shape == (rule.n_features,)
    assert float(vec.sum()) == 0.0


def test_version_rules_differ():
    r1 = set_rule_version(1)
    r2 = set_rule_version(2)
    text = "the policy election with the senate and tax"
    assert not np.array_equal(preprocess(text, r1), preprocess(text, r2))
    assert request_key(text, r1) != request_key(text, r2)


def test_make_rule_matches_module_rule():
    r1 = set_rule_version(1)
    rebuilt = make_rule(1)
    assert rebuilt.content_hash() == r1.content_hash()
    r2 = set_rule_version(2)
    assert make_rule(2).content_hash() == r2.content_hash()


def test_content_hash_changes_with_salt():
    r1 = make_rule(1)
    from inference_proxy.preprocess import PreprocessRule
    tampered = PreprocessRule(1, "other-salt", r1.stopwords, r1.n_features)
    assert tampered.content_hash() != r1.content_hash()
