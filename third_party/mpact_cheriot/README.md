# MPACT-CHERIoT Patches

This directory holds local patches applied to upstream
`google/mpact-cheriot` (`bfd53d8763fac116228af37eee12f83eff49b97a`) in
`rules/repo_defs.bzl` to support the Secure Coral (CHERIoT + CoralNPU)
bare-metal RVV, BF16, and ZVT kernel test suites under `tests/cheriot/`.

## Patch Stack

1. `0000-upstream-sync.patch`: Backport of upstream `google/mpact-cheriot`
   fixes accepted ahead of the pinned GitHub commit `bfd53d8763` (PRs #3–#6,
   #8–#11, #13, #15, #17, #19, and `CheriotTop` leak fixes: `CAndPerm ~GL` on
   sealed capabilities, 4-bit `CSeal` otypes, `CUnseal` bounds, `CSetBounds`
   rounding, `CGetTop`/`CGetLen` saturation, `CSetEqualExact` address checks,
   `CopyFrom` preservation, `mstatus.MIE` interrupt gating, missing-CSR
   illegal-instruction traps, `Zcb`, and `CSpecialRW` `mtval` reporting).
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
   read-only CSR permission checks, and RVV decode/config fixes.
7. `0006-add-zvt-state-and-mtype-csr.patch`: Add self-contained ZVT v0.4 tile
   state (`CheriotZvtMatrixState`) and `mtype` CSR (`0xC23`) support.
8. `0007-add-zvt-v04-instructions-and-decoder.patch`: Add ZVT v0.4 instruction
   semantics, `CheriotRVVFPZvtDecoder`, and unit tests.

## Removal Plan

As upstream `google/mpact-cheriot` and `google/mpact-sim` incorporate these
fixes and extensions, bump the pinned commits in `rules/repo_defs.bzl` and
remove the corresponding patch files.
