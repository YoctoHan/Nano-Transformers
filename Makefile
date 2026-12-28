PYTHON ?= .venv/bin/python

.PHONY: help check-case env build debug test clean

help:
	@echo "make check-case  仅用 Python 标准库校验案例并运行案例测试"
	@echo "make env    M1 专用，创建/恢复 Python 环境（首次或容器重建后执行）"
	@echo "make build  增量编译 C++/CUDA 扩展（修改 csrc/ 后执行）"
	@echo "make debug  以 -G 编译扩展，供 cuda-gdb 调试"
	@echo "make test   在 M1 环境运行完整测试套件"
	@echo "make clean  清理编译产物"

CASE ?= cases/opt-1.3b-a100-b8-s512-g128/case.json
CASE_PYTHON ?= python3

check-case:
	$(CASE_PYTHON) -m inference_delta "$(CASE)"
	$(CASE_PYTHON) -m unittest discover -s case_tests

env:
	bash scripts/setup_env.sh

build debug: export INFERENCE_DELTA_BUILD_CUDA = 1

build:
	$(PYTHON) setup.py build_ext --inplace

debug:
	DEBUG=1 $(PYTHON) setup.py build_ext --inplace

test:
	$(PYTHON) -m pytest

clean:
	rm -rf build *.egg-info cudalab/*.so
