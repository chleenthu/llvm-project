# TorchInductor RoPE/transpose kernels: LMUL picks and spills

Most of them use LMUL 8: of the 21 RoPE/transpose kernels, 15 are at LMUL 8 and 6 at LMUL 4. Each one already uses the LMUL with the fewest spills + reloads, picked from a static sweep of 1/2/4/8 on its baseline with the old features. All the comparisons above used these same LMULs.

| Kernel | Spills + reloads at LMUL 1 / 2 / 4 / 8 | Picked |
|---|---|---|
| Gemma `bmm_cat` | 17,371 / 11,808 / 8,143 / **6,516** | 8 |
| Llama `neg_slice_transpose_view_2` | 7,861 / 7,548 / 5,697 / **4,413** | 8 |
| `clone_transpose_view_8` (Gemma / Qwen) | about 4,900 / 4,850 / 4,260 / **3,830–3,940** | 8 |
| Llama `clone_transpose_view_8` | 2,111 / 2,051 / 2,101 / **1,904** | 8 |
| Llama `neg_slice_transpose_view_1` | 6,287 / 6,624 / **1,103** / 2,903 | 4 |
| Qwen `neg_slice_transpose_view_1` and `_3` | about 1,224 / 1,310 / **262–270** / about 655 | 4 |
| Gemma `cat_mean_mul_neg` (×2) | about 4,300 / 4,150 / **2,100–2,150** / 2,650 | 4 |

So I need to correct my last reply: a different LMUL won't fix RoPE. These kernels already run at their best LMUL, and they spill heavily at every LMUL. For example, Gemma `bmm_cat` still has 6.5 k spills + reloads at its best LMUL.

Two caveats:
- The picks were made with the old features. A sweep with 24 + 5 might change a pick here and there, but since best − `zba` leaves these kernels' code almost unchanged, the picks would most likely stay the same.
- Reducing these spills needs a change in how the compiler handles the transpose: it is what keeps so many values live at once.

I found the cause, in this kernel (Llama `clone_transpose_view_8`, LMUL 8):

```python
tmp0 = tl.load(in_ptr0 + (x0 + 64*x2 + 8192*x1), None).to(tl.float32)   # x0 = xindex % 64, ...
tl.store(out_ptr0 + (x3), tmp0, None)                                   # XBLOCK = 512, bf16
```

**What the compiler does now**
1. The load address isn't contiguous, so triton-cpu lowers it as a gather. In the LLVM IR it becomes `llvm.masked.gather.v512bf16.v512p0`: one load of 512 bf16 values from a vector of 512 pointers.
2. That vector of 512 64-bit pointers is 4 KB. The whole vector register file at VLEN 256 is 32 × 32 B = 1 KB. So the addresses alone are four times the register file and can't stay in registers: they get spilled (`vs8r.v`) and reloaded (123 `vl8r.v`, 1,492 `ld`).
3. The gather is bf16, and the X60 has no bf16 vector support (`zvfbfmin`). So LLVM treats the gather as illegal and scalarizes it: there are 512 scalar `lhu` loads, one per element, each address pulled out of the vector with `vslidedown` + `vmv.x.s`. The values are then written to the stack with `sh` and read back as a vector to be stored. There is not a single indexed vector load (`vluxei`) in the output.

So the spills don't come from the transpose's data. They come from building a full 512-wide pointer vector and then taking it apart lane by lane.

**This also explains a result from earlier:** CHUNK and the lowering change nothing in these kernels (identical counts in both builds). They have no tail masks (`xmask` is all true), and their cost sits entirely in this gather.

**How to fix it, best fix first**
1. **Use the contiguity the compiler already knows.** `x0 = xindex % 64` makes the address contiguous in runs of 64 elements. Triton's axis analysis should report a contiguity of 64 for this pointer, since `x1` and `x2` are constant within each run of 64.
   - **The change:** instead of a gather, `ConvertMemoryOps.cpp` could emit 512 / 64 = 8 ordinary contiguous vector loads of 64 elements, each from one scalar start address (`64*x2 + 8192*x1`).
   - **Why it fixes this:** that needs 8 scalar addresses instead of 512 pointers, so neither the address vector nor the scalar loads exist any more.
   - **Today's gap:** `lowerToContiguousRowMajor` only handles the case where the contiguity equals the tensor's last dimension. The change would extend it to "contiguity divides the block size".
   - **Reach:** this should cover all the RoPE/transpose kernels with `% 64`-style indexing.
2. **Make the gather legal.** Gather the bf16 values as `i16` (same bits), which the X60 can load with an indexed vector load (`vluxei`). Triton-cpu already does this for contiguous bf16 loads (`promote_bf16_to_fp32`), but not for gathers. This removes the 512 scalar loads, but the 4 KB pointer vector, and so many of the spills, would remain. Using 32-bit offsets from one base pointer instead of 64-bit pointers would halve that.
3. **A smaller `XBLOCK`.** With a smaller block, for example 64, the pointer vector shrinks to 512 B. But `XBLOCK` is chosen by Inductor's autotuning, not by the compiler, so this is tuning, not a fix.

Fix 1 is the real one, and it matches your paper's topic: register pressure caused by how Triton memory accesses are lowered.

I haven't changed anything. If you want, I can implement fix 1 in `ConvertMemoryOps.cpp` and measure the static spills and instructions on the 21 RoPE/transpose kernels, then the board time.
