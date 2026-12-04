"""两条后端路径的端到端 parity：同输入必须同状态、同预测、同概率。"""
import shutil

import pytest

from inference_proxy import config
from inference_proxy.data import load_dataset
from inference_proxy.preprocess import set_rule_version
from inference_proxy.proxy import InProcessBackend, SubprocessBackend


@pytest.fixture(scope="module")
def texts():
    set_rule_version(1)
    ds = load_dataset(n_train=800, n_test=120)
    return ds.test_texts[:5]


def _drive(backend, texts):
    backend.start()
    backend.prefetch(texts)
    handles = []
    for text in texts:
        for model in config.MODEL_NAMES:
            handles.append(backend.submit(text, model))
    backend.wait_ready()
    backend.wait_all(handles, timeout=60)
    rows = [h.result.as_row() for h in handles]
    backend.close()
    return rows


def test_backend_parity(texts, tmp_path):
    cold = {config.MODEL_A: 0.5, config.MODEL_B: 0.9}
    rows_mem = _drive(InProcessBackend(config.MODEL_DIR, cold), texts)

    disk_root = tmp_path / "disk"
    rows_disk = _drive(
        SubprocessBackend(config.MODEL_DIR, disk_root, cold, mp_context="fork"),
        texts,
    )

    assert len(rows_mem) == len(rows_disk)
    for a, b in zip(rows_mem, rows_disk):
        assert a["model"] == b["model"]
        assert a["status"] == b["status"] == "done"
        assert a["prediction"]["label"] == b["prediction"]["label"]
        assert a["prediction"]["proba"] == b["prediction"]["proba"]
        assert a["prediction"]["label_name"] == b["prediction"]["label_name"]
    shutil.rmtree(disk_root, ignore_errors=True)
