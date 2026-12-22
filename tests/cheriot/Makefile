# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Optional local overrides (gitignored), e.g.:
#   LLVM_BIN := /path/to/cheriot-llvm/bin
#   SIM      := /path/to/mpact_secure_coral
-include local.mk

LLVM_BIN    ?=
TOOL_PREFIX := $(if $(LLVM_BIN),$(LLVM_BIN)/)
CXX         := $(TOOL_PREFIX)clang++
OBJCOPY     := $(TOOL_PREFIX)llvm-objcopy
OBJDUMP     := $(TOOL_PREFIX)llvm-objdump

SIM         ?= ../../bazel-bin/tests/cheriot/sim/mpact_secure_coral
VLEN_BITS   ?= 256
SIM_FLAGS   ?= --vlen_bits=$(VLEN_BITS)

BUILD_DIR  := build
KERNEL_DIR := ../cocotb/rvv/ml_ops/gemma_kernels

TARGET_ABI_FLAGS := --target=riscv32-unknown-elf \
                    -mabi=cheriot-baremetal \
                    -mstrict-align

ARCH_FLAGS := $(TARGET_ABI_FLAGS) \
              -march=rv32emfc_zve32f_zvfbfmin_zicsr_xcheriot

# Only rvv_bf16_matmul.cc requires scalar Zfbfmin and widening Zvfbfwma; keep
# start.o, trap.o, all test_*.o, and every other kernel on baseline ARCH_FLAGS.
BF16_WMA_ARCH_FLAGS := $(TARGET_ABI_FLAGS) \
                       -march=rv32emfc_zve32f_zfbfmin_zvfbfmin_zvfbfwma_zicsr_xcheriot

# Only ZVT helper/kernel TUs enable Zvt extensions so existing ELFs and
# test_*.o keep baseline .riscv.attributes.
ZVT_BASE_ARCH_FLAGS := $(TARGET_ABI_FLAGS) \
                       -march=rv32emfc_zve32f_zvfbfmin_zicsr_xcheriot_zvtbase
ZVT_INT8_ARCH_FLAGS := $(TARGET_ABI_FLAGS) \
                       -march=rv32emfc_zve32f_zvfbfmin_zicsr_xcheriot_zvtbase_zvti8i32mm
ZVT_FP32_ARCH_FLAGS := $(TARGET_ABI_FLAGS) \
                       -march=rv32emfc_zve32f_zvfbfmin_zicsr_xcheriot_zvtbase_zvtf32f32mm

COMMON_FLAGS := -O2 -ffreestanding -fno-math-errno \
                -ffunction-sections -fdata-sections \
                -Wall -Wextra -Werror

CXXFLAGS := $(COMMON_FLAGS) -std=c++17 -nostdinc++ \
            -fno-exceptions -fno-rtti \
            -Iinclude -I. -I$(KERNEL_DIR)

# Keep on-target scalar reference loops genuinely scalar (also avoids an
# upstream CHERIoT-LLVM assert in RISCVTTIImpl::isLegalMaskedGatherScatter).
TEST_CXXFLAGS := $(CXXFLAGS) -fno-vectorize -fno-slp-vectorize

ASFLAGS  := -I.

LDFLAGS_BASE := -fuse-ld=lld -nostdlib -T link.ld \
                -Wl,--gc-sections

SHIM_HDRS := include/cstddef include/cmath include/cstdint include/algorithm

KERNELS := residual_add matmul rms_norm tanh_gelu_mul flashattention int8_matmul \
           bf16_residual_add bf16_matmul bf16_rms_norm bf16_tanh_gelu_mul \
           bf16_flashattention zvt_gemm_int8 zvt_gemm_fp32

KERNEL_SRC_residual_add        := rvv_residual_add.cc
KERNEL_SRC_matmul              := rvv_matmul.cc
KERNEL_SRC_rms_norm            := rvv_rms_norm.cc
KERNEL_SRC_tanh_gelu_mul       := rvv_tanh_gelu_mul.cc
KERNEL_SRC_flashattention      := rvv_flashattention_kernel.cc
KERNEL_SRC_int8_matmul         := rvv_int8_matmul.cc
KERNEL_SRC_bf16_residual_add   := rvv_residual_add.cc
KERNEL_SRC_bf16_matmul         := rvv_bf16_matmul.cc
KERNEL_SRC_bf16_rms_norm       := rvv_rms_norm.cc
KERNEL_SRC_bf16_tanh_gelu_mul  := rvv_tanh_gelu_mul.cc
KERNEL_SRC_bf16_flashattention := rvv_flashattention_kernel.cc
KERNEL_SRC_zvt_gemm_int8       := zvt_gemm_int8.cc
KERNEL_SRC_zvt_gemm_fp32       := zvt_gemm_fp32.cc

KERNEL_ARCH_FLAGS_rvv_bf16_matmul := $(BF16_WMA_ARCH_FLAGS)
ARCH_FLAGS_bf16_matmul            := $(BF16_WMA_ARCH_FLAGS)
ARCH_FLAGS_zvt_gemm_int8          := $(ZVT_INT8_ARCH_FLAGS)
ARCH_FLAGS_zvt_gemm_fp32          := $(ZVT_FP32_ARCH_FLAGS)
EXTRA_OBJS_zvt_gemm_int8          := $(BUILD_DIR)/zvt_base_helpers.o
EXTRA_OBJS_zvt_gemm_fp32          := $(BUILD_DIR)/zvt_base_helpers.o
EXTRA_DEPS_zvt_gemm_int8          := zvt_common.h
EXTRA_DEPS_zvt_gemm_fp32          := zvt_common.h

ELFS := $(addprefix $(BUILD_DIR)/test_,$(addsuffix .elf,$(KERNELS)))
BINS := $(addprefix $(BUILD_DIR)/test_,$(addsuffix .bin,$(KERNELS)))

.DELETE_ON_ERROR:
.SECONDARY:

.PHONY: all build-sim check-sim test test-all clean \
        $(addprefix test-,$(KERNELS)) \
        $(addprefix disasm-,$(KERNELS))

all: $(ELFS) $(BINS)

build-sim:
	cd ../.. && bazel build //tests/cheriot/sim:mpact_secure_coral

check-sim:
	@command -v "$(SIM)" >/dev/null 2>&1 || { \
	  echo "ERROR: simulator '$(SIM)' not found." >&2; \
	  echo "Run 'make build-sim' or pass SIM=/path/to/mpact_secure_coral (or set it in local.mk / PATH)." >&2; \
	  exit 1; \
	}

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/start.o: start.S | $(BUILD_DIR)
	$(CXX) $(ARCH_FLAGS) $(ASFLAGS) -c $< -o $@

$(BUILD_DIR)/trap.o: trap.S | $(BUILD_DIR)
	$(CXX) $(ARCH_FLAGS) $(ASFLAGS) -c $< -o $@

# Local CHERIoT ZVT helper and kernel TUs (compiled with Zvt sub-extensions).
$(BUILD_DIR)/zvt_base_helpers.o: zvt_base_helpers.cc zvt_common.h harness.h $(SHIM_HDRS) | $(BUILD_DIR)
	$(CXX) $(ZVT_BASE_ARCH_FLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/kernel_zvt_gemm_int8.o: zvt_gemm_int8.cc zvt_common.h harness.h $(SHIM_HDRS) | $(BUILD_DIR)
	$(CXX) $(ZVT_INT8_ARCH_FLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/kernel_zvt_gemm_fp32.o: zvt_gemm_fp32.cc zvt_common.h harness.h $(SHIM_HDRS) | $(BUILD_DIR)
	$(CXX) $(ZVT_FP32_ARCH_FLAGS) $(CXXFLAGS) -c $< -o $@

# Source-keyed rule so dual-precision kernels compile once under baseline
# ARCH_FLAGS; per-source overrides apply only to the named kernel TU.
$(BUILD_DIR)/kernel_%.o: $(KERNEL_DIR)/%.cc $(KERNEL_DIR)/rvv_common_vec.h $(SHIM_HDRS) | $(BUILD_DIR)
	$(CXX) $(or $(KERNEL_ARCH_FLAGS_$*),$(ARCH_FLAGS)) $(CXXFLAGS) -c $< -o $@

define KERNEL_RULES
$(BUILD_DIR)/test_$(1).o: test_$(1).cc harness.h $(EXTRA_DEPS_$(1)) $(SHIM_HDRS) | $(BUILD_DIR)
	$(CXX) $(ARCH_FLAGS) $(TEST_CXXFLAGS) -c $$< -o $$@

$(BUILD_DIR)/test_$(1).elf: $(BUILD_DIR)/start.o $(BUILD_DIR)/trap.o $(BUILD_DIR)/kernel_$(basename $(KERNEL_SRC_$(1))).o $(EXTRA_OBJS_$(1)) $(BUILD_DIR)/test_$(1).o link.ld
	$(CXX) $(or $(ARCH_FLAGS_$(1)),$(ARCH_FLAGS)) $(LDFLAGS_BASE) -Wl,-Map=$(BUILD_DIR)/test_$(1).map $$(filter %.o,$$^) -o $$@

$(BUILD_DIR)/test_$(1).bin: $(BUILD_DIR)/test_$(1).elf
	$(OBJCOPY) -O binary $$< $$@
	@size=$$$$(stat -c%s $$@); echo "$(1): flat binary size = $$$$size bytes"; \
	  if [ "$$$$size" -ge 65536 ]; then rm -f $$@; echo "ERROR: $(1) flat binary >= 64 KiB" >&2; exit 1; fi

test-$(1): $(BUILD_DIR)/test_$(1).elf $(BUILD_DIR)/test_$(1).bin check-sim
	$(SIM) $(SIM_FLAGS) $(BUILD_DIR)/test_$(1).elf

disasm-$(1): $(BUILD_DIR)/test_$(1).elf
	$(OBJDUMP) -d -h $$<
endef

$(foreach k,$(KERNELS),$(eval $(call KERNEL_RULES,$(k))))

test: $(addprefix test-,$(KERNELS))

test-all: all check-sim
	@set -e; \
	for vlen in 256 128; do \
	  for k in $(KERNELS); do \
	    echo "=== Running test_$$k (VLEN=$$vlen) ==="; \
	    $(SIM) --vlen_bits=$$vlen --log_traps $(BUILD_DIR)/test_$$k.elf; \
	  done; \
	done

clean:
	rm -rf $(BUILD_DIR)
