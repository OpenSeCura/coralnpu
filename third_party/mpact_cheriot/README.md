# MPACT-CHERIoT Patches

This directory holds local patches applied to upstream
`google/mpact-cheriot` (`bfd53d8763fac116228af37eee12f83eff49b97a`) in
`rules/repo_defs.bzl` to support the Secure Coral (CHERIoT + CoralNPU)
bare-metal RVV, BF16, and ZVT kernel test suites under `tests/cheriot/`.

## Patch Stack

1. `0000-trap-missing-csr.patch`: Backport of upstream
   `google/mpact-cheriot#15` (`Raise an illegal instruction for a CSR access
   that fails`) so accesses to unimplemented or unregistered CSRs trap with
   `kIllegalInstruction`.
2. `0001-check-kpermitstore.patch`: Enforce `kPermitStore` (raising
   `kCapExPermitStoreViolation`) on CHERIoT vector store instructions.
3. `0002-fix-nan-box-writecapint.patch`: Remove stray `WriteCapIntResult` call
   in `RVCheriotUnaryNaNBoxOp` that corrupted `RVFpRegister` heap state.
4. `0003-fix-vsetvl-nanbox-cs1.patch`: Preserve `vl` on `vsetvl(0,0)` when
   `VLMAX` is unchanged, fix 16-bit FP NaN-box shift width, and bind
   `flw`/`fsw` base registers to `cs1`.
5. `0004-add-bf16-instructions.patch`: Add native `Zfbfmin`, `Zvfbfmin`, and
   `Zvfbfwma` BF16 instructions backed by `@mpact-sim//mpact/sim/generic:fp_helpers`.
6. `0005-add-mstatus-vs-ms-csr.patch`: Add `mstatus.VS`/`MS` tracking,
   read-only/ZVT CSR permission checks, and RVV decode/config fixes.
7. `0006-add-zvt-v04-support.patch`: Add self-contained ZVT v0.4 matrix state,
   instructions, and `CheriotRVVFPZvtDecoder`.

## Removal Plan

As upstream `google/mpact-cheriot` and `google/mpact-sim` incorporate these
fixes and extensions, bump the pinned commits in `rules/repo_defs.bzl` and
remove the corresponding patch files.
