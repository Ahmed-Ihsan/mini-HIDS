import importlib, pytest

LIBS = ["polars", "pyarrow", "numpy", "scipy", "sklearn", "pyod", "xgboost",
        "lightgbm", "catboost", "hmmlearn", "torch", "yaml", "psutil", "hids"]

@pytest.mark.parametrize("name", LIBS)
def test_library_imports(name):
    importlib.import_module(name)

def test_python_is_312():
    import sys
    assert sys.version_info[:2] == (3, 12)

@pytest.mark.gpu
def test_cuda_matmul_on_gpu():
    import torch
    assert torch.cuda.is_available()
    x = torch.ones(256, 256, device="cuda")
    assert float((x @ x)[0, 0]) == 256.0
