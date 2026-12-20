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

BUILD_DIR := build
KERNEL_DIR := ../cocotb/rvv/ml_ops/gemma_kernels

ARCH_FLAGS := --target=riscv32-unknown-elf \
              -march=rv32emfc_zve32f_zvfbfmin_zicsr_xcheriot \
              -mabi=cheriot-baremetal

COMMON_FLAGS := $(ARCH_FLAGS) -O2 -ffreestanding -fno-math-errno \
                -ffunction-sections -fdata-sections \
                -Wall -Wextra -Werror

CXXFLAGS := $(COMMON_FLAGS) -std=c++17 -nostdinc++ \
            -fno-exceptions -fno-rtti \
            -Iinclude -I. -I$(KERNEL_DIR)

ASFLAGS  := $(ARCH_FLAGS) -I.

LDFLAGS  := $(ARCH_FLAGS) -fuse-ld=lld -nostdlib -T link.ld \
            -Wl,--gc-sections -Wl,-Map=$(BUILD_DIR)/test_residual_add.map

ELF := $(BUILD_DIR)/test_residual_add.elf
BIN := $(BUILD_DIR)/test_residual_add.bin

OBJS := $(BUILD_DIR)/start.o \
        $(BUILD_DIR)/trap.o \
        $(BUILD_DIR)/rvv_residual_add.o \
        $(BUILD_DIR)/test_residual_add.o

.PHONY: all build-sim check-sim test test-all disasm clean

all: $(ELF) $(BIN)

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
	$(CXX) $(ASFLAGS) -c $< -o $@

$(BUILD_DIR)/trap.o: trap.S | $(BUILD_DIR)
	$(CXX) $(ASFLAGS) -c $< -o $@

$(BUILD_DIR)/rvv_residual_add.o: $(KERNEL_DIR)/rvv_residual_add.cc $(KERNEL_DIR)/rvv_common_vec.h include/cstddef | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/test_residual_add.o: test_residual_add.cc harness.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(ELF): $(OBJS) link.ld
	$(CXX) $(LDFLAGS) $(OBJS) -o $@

$(BIN): $(ELF)
	$(OBJCOPY) -O binary $< $@
	@size=$$(stat -c%s $@); echo "Flat binary size: $$size bytes"; \
	  if [ "$$size" -ge 65536 ]; then echo "ERROR: flat binary >= 64 KiB" >&2; exit 1; fi

test: $(ELF) $(BIN) check-sim
	$(SIM) $(SIM_FLAGS) $(ELF)

test-all: $(ELF) $(BIN) check-sim
	$(SIM) --vlen_bits=256 --log_traps $(ELF)
	$(SIM) --vlen_bits=128 --log_traps $(ELF)

disasm: $(ELF)
	$(OBJDUMP) -d -h $(ELF)

clean:
	rm -rf $(BUILD_DIR)
