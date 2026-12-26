import pytest
import torch


def pytest_collection_modifyitems(config, items):
    # 没有 CUDA 时只跳过标了 cuda 的用例，纯 PyTorch 的用例照常运行
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="CUDA is not available")
    for item in items:
        if item.get_closest_marker("cuda") is not None:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
