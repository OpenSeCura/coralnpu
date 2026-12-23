# Secure Coral (CHERIoT + CoralNPU) Bare-Metal Kernels & Simulator

This directory contains bare-metal CHERIoT capability-bounded test harnesses
for CoralNPU's Gemma RVV kernels (`../cocotb/rvv/ml_ops/gemma_kernels/`) and
ZVT (VME v0.4) matrix kernels, together with the Bazel-built
`mpact_secure_coral` simulator under [sim/](sim/).

Every test compiles under pure-capability CHERIoT (`-mabi=cheriot-baremetal`)
with narrowed data capabilities, verifies numerical accuracy against scalar
reference implementations, and triggers and catches hardware CHERI capability
traps (out-of-bounds loads/stores, read-only stores, write-only loads, and
untagged capabilities) via `mtcc`.

## Prerequisites and Workspace Layout

The build runs on Linux with standard LLVM build tools, Bazel (via Bazelisk),
and GitHub SSH access:

* **Host packages:** `clang`, `clang++`, `lld`, `cmake`, `ninja`, `ccache`
  (optional), `git`, `make`, `bazelisk` (or `bazel`), and `python3` (for
  `llvm-lit`).
* **Recommended environment variables:** Export these once in your shell
  (adjust `SECURE_CORAL_DIR` to match your local layout); the commands below
  reuse them.

```bash
# Adjust this path to match your local layout:
export SECURE_CORAL_DIR="$HOME/secure-coral"

# Derived paths (normally leave unchanged):
export LLVM_SRC="$SECURE_CORAL_DIR/llvm-project"
export LLVM_BUILD="$SECURE_CORAL_DIR/build-llvm-project"
export LLVM_BIN="$LLVM_BUILD/bin"
export CORALNPU_DIR="$SECURE_CORAL_DIR/coralnpu"
export SIM="$CORALNPU_DIR/bazel-bin/tests/cheriot/sim/mpact_secure_coral"
```

## 1. Build CHERIoT + RVV / BF16 / ZVT LLVM

Clone [OpenSeCura/cheriot-llvm](https://github.com/OpenSeCura/cheriot-llvm) on
the `cheriot` branch (includes pure-capability RVV, 16-bit FP / BF16, and ZVT
v0.4 assembler support):

```bash
mkdir -p "$SECURE_CORAL_DIR"
git clone --depth=1 --branch cheriot \
  git@github.com:OpenSeCura/cheriot-llvm.git \
  "$LLVM_SRC"
```

Configure a RISC-V-only Release build with assertions enabled and build the
toolchain binaries (`llvm-config` is required so `llvm-lit` can run):

```bash
cmake -G Ninja -S "$LLVM_SRC/llvm" \
  -B "$LLVM_BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_TARGETS_TO_BUILD=RISCV \
  -DLLVM_ENABLE_PROJECTS="clang;lld" \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DLLVM_USE_LINKER=lld -DLLVM_CCACHE_BUILD=ON

ninja -C "$LLVM_BUILD" \
  clang lld llvm-mc llvm-objdump llvm-objcopy llvm-readelf \
  llc opt FileCheck not count llvm-config
```

Verify the CHERI and RVV compiler tests pass (expected: 1,492 passed, 0
failed):

```bash
LIT="$LLVM_BIN/llvm-lit"
TESTS="$LLVM_SRC/llvm/test"
"$LIT" \
  "$TESTS/MC/RISCV/cheri" \
  "$TESTS/MC/RISCV/rvv" \
  "$TESTS/CodeGen/RISCV/cheri" \
  "$TESTS/CodeGen/RISCV/rvv"
```

## 2. Build and Test the Simulator (`mpact_secure_coral`)

The simulator runner lives in [sim/mpact_secure_coral.cc](sim/mpact_secure_coral.cc).
Bazel fetches upstream `google/mpact-cheriot` and `google/mpact-sim`
automatically and applies the local patches documented in
[third_party/mpact_cheriot/README.md](../../third_party/mpact_cheriot/README.md)
and `third_party/patches/mpact_sim_fp_helpers.patch`.

If you have not cloned this repository yet:

```bash
git clone --depth=1 --branch secure-coral-demo \
  git@github.com:OpenSeCura/coralnpu.git \
  "$CORALNPU_DIR"
```

Build `mpact_secure_coral` and run the patched simulator unit tests (expected:
30/30 passed):

```bash
cd "$CORALNPU_DIR"
bazel build //tests/cheriot/sim:mpact_secure_coral
bazel test --test_tag_filters=-manual,-notap \
  @mpact-sim//mpact/sim/generic/test:fp_helpers_test \
  @mpact-cheriot//cheriot/test/...
```

## 3. Build and Run All Bare-Metal Kernels

Build all 13 FP32, INT8, BF16, and ZVT kernel ELFs and flat `.bin` images, then
run the full simulator suite at both `VLEN = 256` and `VLEN = 128` (26 runs
total, 79 CHERI capability traps per VLEN):

```bash
cd "$CORALNPU_DIR/tests/cheriot"
make all
make test-all
```

Every test binary prints `ALL CHERIOT TESTS PASSED` after checking numerical
accuracy and hardware CHERI traps. Useful `Makefile` targets and overrides:

```bash
# Rebuild the Bazel simulator from tests/cheriot/:
make build-sim

# Run a single kernel at a specific VLEN:
make test-matmul VLEN_BITS=128

# Pass explicit tool/simulator overrides (or set them in local.mk):
make test-matmul VLEN_BITS=128 LLVM_BIN="$LLVM_BIN" SIM="$SIM"

# Disassemble a built kernel ELF:
make disasm-matmul
```

## Target Summary and Memory Map

All 13 binaries link into a contiguous 256 KiB RAM window at `0x8000_0000`
(`link.ld`, 9.3–15.3 KiB flat `.bin`s, 32 KiB stack at top of RAM, zero
`.got`/`.chericap`), log via a 16550-compatible UART at `0x1000_0000`, and
signal pass/fail through the `tohost` watchpoint.

| Category   | Targets                                                                                                    | Extensions (on `rv32emfc_zve32f_zvfbfmin_zicsr_xcheriot`) |
| :--------- | :--------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------- |
| FP32 / I8  | `residual_add`, `matmul`, `rms_norm`, `tanh_gelu_mul`, `flashattention`, `int8_matmul`                     | Base (`+zve32f`)                                          |
| BF16       | `bf16_residual_add`, `bf16_matmul`, `bf16_rms_norm`, `bf16_tanh_gelu_mul`, `bf16_flashattention`           | `+zfbfmin_zvfbfwma` (`bf16_matmul`); base for others      |
| ZVT (v0.4) | `zvt_gemm_int8`, `zvt_gemm_fp32`                                                                           | `+zvtbase_zvti8i32mm` / `+zvtbase_zvtf32f32mm` (asm-only) |
