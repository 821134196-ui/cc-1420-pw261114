#!/usr/bin/env bash
# 一键复现：训练 -> 单元测试 -> 两个正确性场景 -> 主基准(fork/spawn/无预取) -> 报告
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
[ -x "$PY" ] || { echo "请先创建虚拟环境并安装 requirements.txt"; exit 1; }

echo "== 训练 =="
"$PY" -I bench/train_models.py

echo "== 单元测试 =="
"$PY" -I -m pytest tests/ -q

echo "== 正确性场景 =="
"$PY" -I bench/scenario_cancel.py
"$PY" -I bench/scenario_upgrade.py

echo "== 主基准：fork / 50% 预取 =="
"$PY" -I bench/benchmark.py --n-per-model 24 --prefetch-frac 0.5 \
    --mp-context fork --out results/benchmark_main

echo "== 对照：spawn =="
"$PY" -I bench/benchmark.py --n-per-model 24 --prefetch-frac 0.5 \
    --mp-context spawn --out results/benchmark_spawn

echo "== 压力：无预取 =="
"$PY" -I bench/benchmark.py --n-per-model 24 --prefetch-frac 0.0 \
    --mp-context fork --out results/benchmark_noprefetch

echo "== 报告 =="
"$PY" -I bench/make_report.py
