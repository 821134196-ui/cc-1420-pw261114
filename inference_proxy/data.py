"""数据集加载。

优先使用 sklearn 自带的 20newsgroups（首次运行会下载，失败则自动回退到
确定性的合成主题语料）。无论走哪条路，都输出 (train, test)，每条为 (text, label)。
数据目录与代码目录隔离，只用 sklearn 的读取 API，不执行其中任何文件。
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from . import config

CATEGORIES = [
    "sci.space",
    "rec.sport.baseball",
    "comp.graphics",
    "talk.politics.misc",
]

# 合成语料的主题词（仅在 20newsgroups 不可用时使用）
_SYNTHETIC = {
    "sci.space": (
        "orbit launch rocket satellite lunar mars astronaut telescope galaxy "
        "nebula shuttle spacecraft gravity mission cosmic radiation nasa"
    ),
    "rec.sport.baseball": (
        "pitcher batter catcher inning home run strike out base runner coach "
        "league season playoff bat glove diamond slider curveball"
    ),
    "comp.graphics": (
        "rendering polygon shader pixel texture framebuffer vector raster "
        "triangle mesh opengl gpu animation lighting raytrace color depth"
    ),
    "talk.politics.misc": (
        "senate election policy government campaign vote congress reform tax "
        "budget governor debate amendment legislation primary partisan"
    ),
}
_FILLER = (
    "the team report group people said new first last many some time year "
    "would could about which their there after before between"
).split()


@dataclass
class Dataset:
    name: str
    categories: list[str]
    train_texts: list[str]
    train_labels: list[int]
    test_texts: list[str]
    test_labels: list[int]

    @property
    def n_train(self) -> int:
        return len(self.train_texts)

    @property
    def n_test(self) -> int:
        return len(self.test_texts)


def _load_newsgroups(n_train: int, n_test: int) -> Dataset:
    from sklearn.datasets import fetch_20newsgroups

    kwargs = dict(
        subset="train",
        categories=CATEGORIES,
        remove=("headers", "footers", "quotes"),
        data_home=str(config.DATA_DIR),
        random_state=config.SEED,
        shuffle=True,
    )
    train_raw = fetch_20newsgroups(**kwargs)
    test_raw = fetch_20newsgroups(
        **{**kwargs, "subset": "test"}
    )
    rng = random.Random(config.SEED)

    def pick(raw, n):
        idx = list(range(len(raw.data)))
        rng.shuffle(idx)
        idx = idx[:n]
        texts = [raw.data[i].strip() for i in idx if raw.data[i].strip()]
        labels = [int(raw.target[i]) for i in idx if raw.data[i].strip()]
        return texts, labels

    tr_x, tr_y = pick(train_raw, n_train)
    te_x, te_y = pick(test_raw, n_test)
    return Dataset(
        name="20newsgroups-4cat",
        categories=list(train_raw.target_names),
        train_texts=tr_x,
        train_labels=tr_y,
        test_texts=te_x,
        test_labels=te_y,
    )


def _load_synthetic(n_train: int, n_test: int) -> Dataset:
    rng = random.Random(config.SEED)
    labels = list(range(len(CATEGORIES)))

    def make(n):
        texts, ys = [], []
        for _ in range(n):
            y = rng.choice(labels)
            topic_words = _SYNTHETIC[CATEGORIES[y]].split()
            length = rng.randint(18, 48)
            words = [rng.choice(topic_words) for _ in range(int(length * 0.65))]
            words += [rng.choice(_FILLER) for _ in range(length - len(words))]
            rng.shuffle(words)
            texts.append(" ".join(words))
            ys.append(y)
        return texts, ys

    tr_x, tr_y = make(n_train)
    te_x, te_y = make(n_test)
    return Dataset(
        name="synthetic-4topic-seeded",
        categories=list(CATEGORIES),
        train_texts=tr_x,
        train_labels=tr_y,
        test_texts=te_x,
        test_labels=te_y,
    )


def load_dataset(n_train: int = 800, n_test: int = 120) -> Dataset:
    try:
        return _load_newsgroups(n_train, n_test)
    except Exception as exc:  # 下载失败 / 离线 / 解析失败
        print(f"[data] 20newsgroups 不可用（{type(exc).__name__}: {exc}），回退合成语料")
        return _load_synthetic(n_train, n_test)
