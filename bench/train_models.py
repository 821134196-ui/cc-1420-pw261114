#!/usr/bin/env python3
"""训练入口：准备数据集，在 v1 共享向量上训练两个真实小模型。

用法：
  .venv/bin/python -I bench/train_models.py [--n-train 800] [--n-test 120]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference_proxy.model_core import train_cli  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-test", type=int, default=120)
    ap.add_argument("--rule-version", type=int, default=1)
    args = ap.parse_args()
    train_cli(
        n_train=args.n_train,
        n_test=args.n_test,
        rule_version=args.rule_version,
    )


if __name__ == "__main__":
    main()
