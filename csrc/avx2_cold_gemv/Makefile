# SPDX-License-Identifier: Apache-2.0
# Standalone host AVX2/FMA3/F16C OpenMP build for cold-expert W4A16 SwiGLU GEMV.
# Physical-core non-SMT default avoids the Dual-Xeon SMT DDR4 bandwidth cliff
# (36C = 30.81 GB/s vs 72T SMT = 22.09 GB/s).

CXX ?= g++
BUILD_DIR ?= ../../build
ENABLE_AVX2 ?= 1

BASE_CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -fopenmp -shared -fPIC
ifeq ($(ENABLE_AVX2),1)
ISA_FLAGS := -mavx2 -mfma -mf16c
else
ISA_FLAGS :=
endif

TARGET := $(BUILD_DIR)/libvolta_avx2_cold.so
SRC := w4a16_avx2_gemv.cpp

.PHONY: all scalar clean

all: $(TARGET)

scalar:
	$(MAKE) ENABLE_AVX2=0 $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TARGET): $(SRC) | $(BUILD_DIR)
	$(CXX) $(BASE_CXXFLAGS) $(ISA_FLAGS) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGET)
