"""版本化的公共预处理器。

所有模型共享同一份预处理结果：
    原始文本 -> 归一化分词 -> 有符号哈希 trick -> float32 计数向量（L1 归一化）

关键设计：
1. ``RULE_VERSION`` 是规则身份的一部分。升级规则必须升版本号；缓存键、落盘目录、
   模型工件兼容性检查全部携带该版本号，旧结果在键层面就不可能被新版读到。
2. 纯函数、无随机性、无 I/O：同版本同输入永远得到同向量（逐字节可复现）。
3. v1 -> v2 的差异是真实的规则差异（不同 salt + 不同停用词表），不是空喊版本号。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np

from . import config

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# v1：极小停用词表
_STOPWORDS_V1 = frozenset({"the", "a", "an", "of", "to", "is", "and"})
# v2：扩大的停用词表（规则真的变了，输出随之改变）
_STOPWORDS_V2 = frozenset({
    "the", "a", "an", "of", "to", "is", "and", "in", "for", "on", "with",
    "that", "this", "it", "as", "be", "are", "was", "by", "from", "or",
})


def tokenize(text: str) -> list[str]:
    """小写 + 正则切词，确定性、无第三方 NLP 依赖。"""
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class PreprocessRule:
    """一条不可变的预处理规则。"""

    version: int
    salt: str
    stopwords: frozenset[str]
    n_features: int

    def content_hash(self) -> str:
        """对规则内容本身取哈希，便于审计"版本号没变但代码被改了"的情况。"""
        payload = (
            f"v={self.version}|salt={self.salt}|"
            f"sw={sorted(self.stopwords)}|n={self.n_features}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# 当前进程使用的规则（由 set_rule_version 切换，默认 v1）
_RULE = PreprocessRule(
    version=1,
    salt="infproxy-rule-v1",
    stopwords=_STOPWORDS_V1,
    n_features=config.N_FEATURES,
)
_RULE_V2 = PreprocessRule(
    version=2,
    salt="infproxy-rule-v2-2026",
    stopwords=_STOPWORDS_V2,
    n_features=config.N_FEATURES,
)


def set_rule_version(version: int) -> PreprocessRule:
    """切换进程内的预处理规则。基准脚本用它模拟"更新预处理规则"。"""
    global _RULE
    if version == 1:
        _RULE = _make_v1()
    elif version == 2:
        _RULE = _RULE_V2
    else:
        raise ValueError(f"未知预处理规则版本: {version}")
    return _RULE


def _make_v1() -> PreprocessRule:
    return PreprocessRule(
        version=1,
        salt="infproxy-rule-v1",
        stopwords=_STOPWORDS_V1,
        n_features=config.N_FEATURES,
    )


def make_rule(version: int, n_features: int | None = None) -> PreprocessRule:
    """按版本号构造规则（子进程只有版本号入参，用它而不是复制规则定义）。"""
    n_features = n_features or config.N_FEATURES
    if version == 1:
        base = _make_v1()
    elif version == 2:
        base = _RULE_V2
    else:
        raise ValueError(f"未知预处理规则版本: {version}")
    if n_features != base.n_features:
        return PreprocessRule(
            version=base.version, salt=base.salt,
            stopwords=base.stopwords, n_features=n_features,
        )
    return base


def current_rule() -> PreprocessRule:
    return _RULE


def _bucket_hash(token: str, salt: str, n_features: int) -> int:
    """哈希 trick 桶下标（非负词频，兼容 Naive Bayes 等要求非负输入的模型）。"""
    digest = hashlib.blake2b(
        f"{salt}::{token}".encode("utf-8"), digest_size=16
    ).digest()
    h = int.from_bytes(digest[:8], "little")
    return h % n_features


def preprocess(text: str, rule: PreprocessRule | None = None) -> np.ndarray:
    """把一条原始文本变换为所有模型共享的 float32 向量。

    返回 L1 归一化的词频向量；文档为空时返回零向量。
    """
    rule = rule or _RULE
    vec = np.zeros(rule.n_features, dtype=np.float32)
    tokens = [t for t in tokenize(text) if t not in rule.stopwords]
    for tok in tokens:
        vec[_bucket_hash(tok, rule.salt, rule.n_features)] += np.float32(1.0)
    total = float(vec.sum())
    if total > 0.0:
        vec /= np.float32(total)
    return vec


def request_key(text: str, rule: PreprocessRule | None = None) -> str:
    """缓存键：规则版本 + 规则内容哈希 + 输入哈希。

    版本号让新旧结果在键空间直接隔离；内容哈希防止"忘升版本号却改了规则"。
    """
    rule = rule or _RULE
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return f"v{rule.version}-{rule.content_hash()}-{text_hash}"


def payload_header(text: str, rule: PreprocessRule | None = None) -> dict:
    """随缓存产物一起落盘的元数据头。"""
    rule = rule or _RULE
    return {
        "rule_version": rule.version,
        "rule_content_hash": rule.content_hash(),
        "request_key": request_key(text, rule),
        "input_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "n_features": rule.n_features,
    }
