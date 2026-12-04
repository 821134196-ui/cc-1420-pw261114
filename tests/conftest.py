"""单元测试入口引导：把仓库根加入 sys.path（配合 python -I 使用）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
