# triton-cpu RISC-V target features

## Current setting

Kernel code, from the TargetMachine in `third_party/cpu/llvm.cc:62-88, 149-161`:

| | Value |
|---|---|
| Triple | `riscv64-unknown-linux-gnu` |
| CPU | `generic-rv64`. In your LLVM tree this already uses `SpacemitX60Model` for scheduling, with the generic tune flags. |
| Features | `+m,+f,+d,+v,+zvfhmin`. No `+a`/`+c`, no Zba/Zbb/Zbs, no Zicond, no `zvfh`. |
| VLEN | Not a feature. It comes from the global LLVM option `-riscv-v-vector-bits-min=256`, which acts like `zvl256b` for fixed-length vectors. |
| LMUL | `-riscv-v-register-bit-width-lmul` and `-riscv-v-fixed-length-vector-lmul-max`, set from `TRITON_RISCV_LMUL` |

So you're right: it is `-march=rv64gcv` minus `a`/`c`, plus `zvfhmin`.

C code (launcher and ELF runners):
- `backend/build.py:92` uses `-march=rv64gcv_zvfhmin`.
- `backend/riscv.py` uses `TRITON_RISCV_MARCH`, which defaults to `rv64gcv`.
- As DocStall says, these don't affect the kernel's generated code.

Two small inconsistencies:
- **`getCPUFeatures()` in `llvm.cc:244`** reports `+zvfbfmin: true` to the Python side, while the TargetMachine leaves it out. `compiler.py:282` handles bf16 separately anyway, but the dict is wrong.
- **DocStall cites `llvm.cc:23-44` and features `+m,+f,+d,+v`.** That's out of date: it is now lines 75-88, and the features include `+zvfhmin`.

## Recommended for the tail-mask work

**1. Keep the A/B on the current flags.** Every board number so far (the kernel-source, vLLM and Liger figures) used them, and changing the target would invalidate those comparisons.

The tail-mask optimization is about `vsetvli` and mask codegen, and none of the scalar extensions change that. Don't switch to a plain `-mcpu=spacemit-x60` for the A/B. It turns on about 40 features at once (Zba, Zicond, `zvfh`, `xsmtvdot`, …), so you couldn't tell which gain came from the tail-mask work.

**2. If you want a "realistic X60" configuration** (for example, a final paper number), keep the CPU as `generic-rv64` and add only real X60 features that help this code:

```
+m,+a,+f,+d,+c,+v,+zvfhmin,+zvl256b,+zba,+zbb,+zbs,+zicond
```

- **`+zvl256b`:** put VLEN in the target features instead of relying only on the global option. It then travels with each function and can't be lost when LLVM options are reset (the ScopedLLVMOptions problem from before).
- **`+zbb`:** gives `minu`/`maxu`. Chunked tails compute `vl = min(remaining, VLMAX)`, so the scalar setup gets shorter.
- **`+zba`:** gives `sh1add`/`sh2add`/`sh3add` for chunk pointer arithmetic. This is the only change DocStall measured on s279.
- **`+zicond`:** branchless scalar selects.
- **`+a,+c`:** harmless; `c` makes the code smaller.
- **The C side must match:** `-march=rv64gcv_zba_zbb_zbs_zicond_zvfhmin_zvl256b`.

**3. Leave these out:**

- **`zvfh`:** it would let fp16 kernels compute natively instead of widening to f32. That changes the baseline itself, so it's a separate experiment.
- **`xsmtvdot`:** a vendor extension.
- **The privileged `ss*`/`sv*` features:** they don't affect user code.
- **`-mtune=spacemit-x60`** (`dlen-factor-2` and the others): it gave byte-identical code on s279. It's a low-priority test.

If you want, I can do a static check first: compile some of the captured kernels with the recommended features and diff the vsetvli, spill and instruction counts against the current flags, without using the board. That shows whether a board rerun is worth it.
