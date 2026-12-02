CUDA_HOME ?= $(if $(CUDA129_HOME),$(CUDA129_HOME),/usr/local/cuda)
NVCC ?= $(shell command -v nvcc 2>/dev/null || echo $(CUDA_HOME)/bin/nvcc)
BUILD_DIR ?= ../build
PTXAS_FLAGS ?= -Xptxas=-v

HOST_CXX := $(shell if [ -x /usr/bin/g++-14 ]; then echo /usr/bin/g++-14; elif [ -x /usr/bin/g++-13 ]; then echo /usr/bin/g++-13; elif [ -x /usr/bin/g++-12 ]; then echo /usr/bin/g++-12; else command -v g++; fi)
ALLOW_UNSUP := $(shell $(HOST_CXX) -dumpversion 2>/dev/null | awk -F. '{if ($$1 > 14) print "-allow-unsupported-compiler"}')

COMMON_NVCC_FLAGS := -ccbin $(HOST_CXX) $(ALLOW_UNSUP) -arch=sm_70 -Wno-deprecated-gpu-targets -O3 -std=c++17 -lineinfo $(PTXAS_FLAGS)
INCLUDES := -Icommon -Iidea7_ptr_table -Iidea9_vmm_tp -Iidea10_kv_codec -Iidea12_sm70_micro
NVCC_FLAGS := $(COMMON_NVCC_FLAGS) -Xcompiler -fPIC $(INCLUDES)

SO_SRCS := \
	bindings/volta_phase2_ext.cu \
	idea7_ptr_table/expert_ptr_table_patch.cu \
	idea9_vmm_tp/vmm_fixed_va_arena.cu \
	idea10_kv_codec/gkv1_sm70_codec.cu \
	idea12_sm70_micro/last_arriver_router_nc.cu

PROBE_SRCS := \
	idea9_vmm_tp/vmm_arena_probe.cu \
	idea9_vmm_tp/vmm_fixed_va_arena.cu

HEADERS := \
	common/volta_phase2_primitives.cuh \
	common/volta_phase2_launchers.h

.PHONY: all clean

all: $(BUILD_DIR)/libvolta_phase2.so $(BUILD_DIR)/vmm_arena_probe

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/libvolta_phase2.so: $(SO_SRCS) $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) --shared $(SO_SRCS) -ldl -o $@

$(BUILD_DIR)/vmm_arena_probe: $(PROBE_SRCS) $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(COMMON_NVCC_FLAGS) $(INCLUDES) $(PROBE_SRCS) -ldl -o $@

clean:
	rm -rf $(BUILD_DIR)
