"""真实小模型：两个 sklearn 分类器消费同一份共享向量，各自做增量变换。

公共预处理产物 X（4096 维 float32 向量）之后：
- scaled_logreg：增量变换 = StandardScader（with_mean=False 适配稀疏式输入），
  再接 LogisticRegression。
- tfidf_cnb   ：增量变换 = TfidfTransformer（子线性 tf），
  再接 ComplementNB（适合文本、对词频输入天然友好）。

两个模型都在同一批共享向量上训练，保存为独立工件；工件清单记录训练时的
预处理规则版本，加载时做门控检查——规则大版本不匹配时默认拒绝启动。
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config
from .preprocess import PreprocessRule, preprocess, set_rule_version


@dataclass
class Prediction:
    model: str
    label: int
    label_name: str
    proba: list[float]

    def to_jsonable(self) -> dict:
        return {
            "model": self.model,
            "label": int(self.label),
            "label_name": self.label_name,
            "proba": [float(p) for p in self.proba],
        }


# ---------------------------------------------------------------- 训练
def build_shared_matrix(texts: list[str], rule: PreprocessRule) -> np.ndarray:
    """对一批文本跑公共预处理，得到所有模型共享的设计矩阵。"""
    return np.vstack([preprocess(t, rule) for t in texts])


def train_all(
    dataset, rule: PreprocessRule, out_dir: Path, verbose: bool = True
) -> dict:
    """训练两个模型并把工件、清单写到 out_dir。返回评估指标。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import ComplementNB
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_extraction.text import TfidfTransformer
    from sklearn.metrics import accuracy_score

    out_dir.mkdir(parents=True, exist_ok=True)
    x_train = build_shared_matrix(dataset.train_texts, rule)
    x_test = build_shared_matrix(dataset.test_texts, rule)
    y_train = np.asarray(dataset.train_labels)
    y_test = np.asarray(dataset.test_labels)

    models = {
        config.MODEL_A: Pipeline([
            ("incr_scale", StandardScaler(with_mean=False)),
            ("clf", LogisticRegression(max_iter=1000, random_state=config.SEED)),
        ]),
        config.MODEL_B: Pipeline([
            # 输入已是 L1 归一化的连续词频，不能开 sublinear_tf（1+log(<1) 会变负），
            # 这里做标准平滑 idf，保证输出非负以满足 ComplementNB 的输入约束
            ("incr_tfidf", TfidfTransformer(norm=None, sublinear_tf=False)),
            ("clf", ComplementNB()),
        ]),
    }

    metrics = {}
    for name, pipe in models.items():
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        acc = float(accuracy_score(y_test, pred))
        artifact = out_dir / f"{name}.pkl"
        with open(artifact, "wb") as fh:
            pickle.dump(pipe, fh, protocol=pickle.HIGHEST_PROTOCOL)
        manifest = {
            "model": name,
            "trained_rule_version": rule.version,
            "trained_rule_content_hash": rule.content_hash(),
            "n_features": rule.n_features,
            "classes": list(dataset.categories),
            "artifact": artifact.name,
            "accuracy": acc,
        }
        with open(out_dir / f"{name}.manifest.json", "w") as fh:
            json.dump(manifest, fh, indent=2, ensure_ascii=False)
        metrics[name] = acc
        if verbose:
            print(f"[train] {name:14s} accuracy={acc:.4f} -> {artifact}")
    return metrics


# ---------------------------------------------------------------- 推理
class ModelCore:
    """单个模型的运行时：加载工件 + 门控检查 + 增量变换 + 预测。"""

    def __init__(self, model_dir: Path, model_name: str, rule: PreprocessRule,
                 strict_rule: bool = True) -> None:
        self.model_name = model_name
        self.rule = rule
        manifest_path = Path(model_dir) / f"{model_name}.manifest.json"
        with open(manifest_path) as fh:
            self.manifest = json.load(fh)
        trained_v = self.manifest["trained_rule_version"]
        self.rule_mismatch = trained_v != rule.version
        if self.rule_mismatch and strict_rule:
            raise RuntimeError(
                f"模型 {model_name} 按规则 v{trained_v} 训练，"
                f"当前规则 v{rule.version}；严格模式下拒绝启动（避免旧规则产物喂给新规则）"
            )
        with open(Path(model_dir) / self.manifest["artifact"], "rb") as fh:
            self.pipeline = pickle.load(fh)
        self.classes: list[str] = self.manifest["classes"]

    def predict(self, shared_vec: np.ndarray) -> Prediction:
        x = np.ascontiguousarray(shared_vec, dtype=np.float32).reshape(1, -1)
        proba = self.pipeline.predict_proba(x)[0]
        label = int(np.argmax(proba))
        return Prediction(
            model=self.model_name,
            label=label,
            label_name=self.classes[label],
            proba=list(proba),
        )


def train_cli(n_train: int = 800, n_test: int = 120, rule_version: int = 1) -> None:
    """命令行入口：准备数据并训练（仅在需要时切规则版本）。"""
    from .data import load_dataset

    rule = set_rule_version(rule_version)
    dataset = load_dataset(n_train=n_train, n_test=n_test)
    print(f"[train] dataset={dataset.name} train={dataset.n_train} test={dataset.n_test} "
          f"rule=v{rule.version}({rule.content_hash()})")
    train_all(dataset, rule, config.MODEL_DIR)
