# CPU features search plan

- **You listed five options, not four:**
  1. 24 + 2
  2. 24 + 2 + `unaligned-scalar-mem`
  3. 24 + `unaligned-scalar-mem` + 39
  4. 24 + 39
  5. 24 + `unaligned-scalar-mem` + 39 + 6 tune flags, which is exactly `-mcpu=spacemit-x60`

- **A practical plan:**
  1. Run your five options first.
  2. Test each of the ~9 choices alone on top of 24 + 2.
  3. Do greedy forward selection, with a check of known pairs like Zba+Zbb.
  4. Choose one objective in advance: spills + reloads first, then instructions.

The plan is complete. Your flags reduce spills and instructions under both feature sets, and slightly more under the best set. All 84 kernels compiled in all six builds (three builds × two feature sets), with no errors.

The two sets:
- **base:** 24 + 2, the current default.
- **best:** 24 + 2 + `zba` + `zbb` + `zbs` + `zvfh`, the search winner, which matches the full X60 result.

Each build is compared with its own set's baseline:

| Set | Build | Spills + reloads (total) | Spills per kernel (geomean) | Instructions (total / geomean) | `vsetvli` |
|---|---|---|---|---|---|
| base | baseline | 5,040,952 | 1 | 1 / 1 | 59,603 |
| base | CHUNK(+REDUCE) | 0.9996 | **0.875** | 0.984 / **0.866** | 43,856 |
| base | CHUNK(+REDUCE) + RVV dot/exp lowering | 0.9998 | 0.887 | 0.981 / **0.828** | 41,741 |
| best | baseline | 5,003,867 | 1 | 1 / 1 | 58,434 |
| best | CHUNK(+REDUCE) | 0.9989 | **0.849** | 0.966 / **0.845** | 44,062 |
| best | CHUNK(+REDUCE) + RVV dot/exp lowering | 0.9992 | 0.861 | 0.963 / **0.813** | 41,952 |

- **Your flags still help with the stronger baseline, slightly more than before.**
  - CHUNK cuts spills per kernel by 15.1% instead of 12.5%.
  - It cuts instructions per kernel by 15.5% instead of 13.4%.
  - With the lowering added, instructions drop by 18.7% instead of 17.2%.

  So the better feature set doesn't take away your gain. It mostly comes from `zbb`'s `minu`/`maxu` making the chunk setup cheaper.
- **`vsetvli` drops by about a quarter with either set:** −26% under base, −25% under best.
- **Per-kernel geomeans describe the gain better than totals.** A few huge vLLM-flow kernels have about 820 k spills + reloads each and dominate the totals, so the totals hardly move. The geomean weights every kernel equally.
- **Some kernels still get more spills with your flags:**
  - 19 under base and 17 under best with CHUNK.
  - 24 and 22 with the lowering.

  Most kernels get fewer, about 41–44 of the 84.

Caveats:
- These are static counts, with no board runs.
- The LMUL picks still come from the old features.
- `zvfh` changes how fp16 is computed, so the best set's outputs would need checking on the board.

I changed nothing in the docs or triton-cpu; the default is still 24 + 2.

Yes, the search covered both: they are two of the 32 combinations in step 2. The answer depends on which measure you use:

| Set (each on top of 24 + 2) | Total spills + reloads | Spills per kernel (geomean) | Instructions per kernel (geomean) | Kernels with more / fewer spills | Spills in the 21 RoPE/transpose kernels |
|---|---|---|---|---|---|
| **best** (`zba`+`zbb`+`zbs`+`zvfh`) | **5,003,867** | 0.991 | **0.971** | 22 / 30 | 47,172 |
| **best − `zba`** (`zbb`+`zbs`+`zvfh`) | 5,038,627 | **0.983** | 0.983 | **5 / 21** | **42,634** |
| best − `zbb` (`zba`+`zbs`+`zvfh`) | 5,040,434 | 1.012 | 0.975 | 13 / 23 | 44,489 |
| base (24 + 2) | 5,040,952 | 1 | 1 | – | 42,655 |

- **By total spills, which was the objective we chose in advance, the best set wins.** But that total is dominated by a few huge vLLM-flow kernels with about 820 k spills + reloads each. The best set's large drop (−37 k) comes almost entirely from `zba`+`zbb` in those few kernels.
- **Per kernel, best − `zba` is better.**
  - It has the lowest spill geomean (0.983 vs 0.991).
  - Only 5 kernels get more spills, against 22 for the best set.
  - The RoPE/transpose kernels stay at the base level (42.6 k), while the best set adds about 4.5 k spills there through the Zba+Zbb store merging.
  - It loses only on instructions: geomean 0.983 vs 0.971.
- **Best − `zbb` is worst.** Its spill geomean is above 1, so it adds spills per kernel on average. `zba` without `zbb` doesn't help.

**My recommendation for your paper:** use best − `zba` (24 + 2 + `zbb` + `zbs` + `zvfh`). Your metric is register pressure. This set lowers spills in most kernels and hurts few, while the best set's advantage rests on a handful of giant kernels and costs spills in RoPE. I suggested the per-kernel geomean as the fairer measure when we did step 3, and it should have been the objective here as well.

Caveats:
- All of this is from the baseline build only, as static counts.
- I haven't run CHUNK and the lowering with best − `zba`. That's one more compile pass (about 15 minutes) if you want it.
- The `X60` branch and main are unchanged.
