CUDA_HOME ?= $(if $(CUDA129_HOME),$(CUDA129_HOME),/usr/local/cuda)
NVCC ?= $(shell command -v nvcc 2>/dev/null || echo $(CUDA_HOME)/bin/nvcc)
BUILD_DIR ?= ../build

HOST_CXX := $(shell if [ -x /usr/bin/g++-14 ]; then echo /usr/bin/g++-14; elif [ -x /usr/bin/g++-13 ]; then echo /usr/bin/g++-13; elif [ -x /usr/bin/g++-12 ]; then echo /usr/bin/g++-12; else command -v g++; fi)
ALLOW_UNSUP := $(shell $(HOST_CXX) -dumpversion 2>/dev/null | awk -F. '{if ($$1 > 14) print "-allow-unsupported-compiler"}')

COMMON_NVCC_FLAGS := -ccbin $(HOST_CXX) $(ALLOW_UNSUP) -arch=sm_70 -Wno-deprecated-gpu-targets -O3 -std=c++17 -lineinfo
NVCC_FLAGS := $(COMMON_NVCC_FLAGS) -Xcompiler -fPIC -Icommon -Iidea1_roofline_w4a16 -Iidea2_mini_megamoe -Iidea3_shared_foreign_slots -Iidea4_topology_relay -Iidea5_decode_p2p_ar

SO_SRCS := \
	bindings/volta_moe_ext.cu \
	idea2_mini_megamoe/persistent_split_sm_megamoe.cu \
	idea5_decode_p2p_ar/p2p_custom_allreduce_sm70.cu

.PHONY: all clean

all: $(BUILD_DIR)/libvolta_moe.so $(BUILD_DIR)/volta_silicon_probe $(BUILD_DIR)/w4a16_wire_bench

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/libvolta_moe.so: $(SO_SRCS) common/volta_sys_primitives.cuh idea1_roofline_w4a16/w4a16_sm70_gemm.cuh idea2_mini_megamoe/on_gpu_llep_planner.cuh idea2_mini_megamoe/dual_stream_overlap.cuh idea3_shared_foreign_slots/shared_foreign_slot_pool.cuh idea4_topology_relay/topology_relay_p2p.cuh idea5_decode_p2p_ar/hybrid_hot_tp_cold_ep.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) --shared $(SO_SRCS) -o $@

$(BUILD_DIR)/volta_silicon_probe: common/volta_silicon_probe.cu common/volta_sys_primitives.cuh | $(BUILD_DIR)
	$(NVCC) $(COMMON_NVCC_FLAGS) -Icommon $< -o $@

$(BUILD_DIR)/w4a16_wire_bench: idea1_roofline_w4a16/w4a16_wire_bench.cu idea1_roofline_w4a16/w4a16_sm70_gemm.cuh common/volta_sys_primitives.cuh | $(BUILD_DIR)
	$(NVCC) $(COMMON_NVCC_FLAGS) -Icommon -Iidea1_roofline_w4a16 $< -o $@

clean:
	rm -rf $(BUILD_DIR)
