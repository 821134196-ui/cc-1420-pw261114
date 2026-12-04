"""全局配置与路径。

环境约定：
- 代码全部放在 inference_proxy/ 包内；数据/模型/缓存放在仓库根目录的独立目录，
  与代码隔离（下载的数据视为不可信输入，不参与任何 import）。
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("INFPROXY_DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.environ.get("INFPROXY_MODEL_DIR", ROOT / "models"))
# 落盘缓存默认放 /tmp（原生文件系统），避免 WSL 下 /workspace 的 9p/drvfs 拖慢文件锁
DISK_CACHE_DIR = Path(os.environ.get("INFPROXY_CACHE_DIR", "/tmp/infproxy_diskcache"))
RESULTS_DIR = Path(os.environ.get("INFPROXY_RESULTS_DIR", ROOT / "results"))

for _d in (DATA_DIR, MODEL_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# 公共预处理特征空间（哈希 trick 固定维度，v1/v2 保持同维以便同一批模型工件对照）
N_FEATURES = int(os.environ.get("INFPROXY_N_FEATURES", "4096"))

# 冷启延迟区间（秒，均匀分布）；benchmark 固定随机种子后两条路径抽到相同序列
COLD_START_LOW = float(os.environ.get("INFPROXY_COLD_LOW", "1.2"))
COLD_START_HIGH = float(os.environ.get("INFPROXY_COLD_HIGH", "2.8"))

# 两个模型的规格名
MODEL_A = "scaled_logreg"
MODEL_B = "tfidf_cnb"
MODEL_NAMES = (MODEL_A, MODEL_B)

# 固定基准随机种子
SEED = 20261205
