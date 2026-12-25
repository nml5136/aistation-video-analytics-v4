SHELL := /bin/bash
PY ?= .venv/bin/python
B ?= build
DS_ROOT ?= /opt/nvidia/deepstream/deepstream-9.2
ARCH ?= 86
JOBS ?= 3
export PYTHONPATH := $(CURDIR)/control:$(abspath $(B))/py
export PYTHONDONTWRITEBYTECODE := 1
.PHONY: all deps rpc build plugins core test check gpu sanitize portable lint
all: build
deps:
	uv sync --frozen --extra test --extra builder
rpc: $(B)/py/station_pb2_grpc.py
$(B)/py/station_pb2_grpc.py: contracts/station.proto
	mkdir -p "$(B)/py"
	$(PY) -m grpc_tools.protoc -Icontracts --python_out="$(B)/py" --grpc_python_out="$(B)/py" $<
build: rpc
	cmake -S . -B "$(B)" -G Ninja -DCMAKE_BUILD_TYPE=Release -DAIS_DEEPSTREAM=ON -DDS_ROOT="$(DS_ROOT)" -DAIS_CUDA_ARCH="$(ARCH)" $(CMAKE_ARGS)
	cmake --build "$(B)" --parallel $(JOBS)
plugins:
	cmake -S plugins -B "$(B)-plugins" -G Ninja -DCMAKE_BUILD_TYPE=Release --no-warn-unused-cli $(CMAKE_ARGS)
	cmake --build "$(B)-plugins" --parallel $(JOBS)
core: rpc
	cmake -S . -B "$(B)-core" -G Ninja -DCMAKE_BUILD_TYPE=Release -DAIS_DEEPSTREAM=OFF $(CMAKE_ARGS)
	cmake --build "$(B)-core" --parallel $(JOBS)
	ctest --test-dir "$(B)-core" --output-on-failure
portable: core
	AIS_BUILD="$(abspath $(B))-core" $(PY) -m pytest -m "not gpu and not live and not model" -q
sanitize: rpc
	cmake -S . -B "$(B)-asan" -G Ninja -DCMAKE_BUILD_TYPE=Debug -DAIS_DEEPSTREAM=OFF -DAIS_SANITIZE=ON $(CMAKE_ARGS)
	cmake --build "$(B)-asan" --parallel $(JOBS)
	ctest --test-dir "$(B)-asan" --output-on-failure
	AIS_BUILD="$(abspath $(B))-asan" $(PY) -m pytest -m "not gpu and not live and not model" -q
lint:
	$(PY) -m ruff check control tests tools
	$(PY) -m ruff format --check control tests tools
test: rpc
	AIS_BUILD="$(abspath $(B))" $(PY) -m pytest -m "not gpu and not live and not model" -q
check: build test
	ctest --test-dir "$(B)" --output-on-failure
gpu: build
	AIS_BUILD="$(abspath $(B))" $(PY) -m pytest -m gpu -q

