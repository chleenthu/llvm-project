# CPU features ablation: old list vs X60 scalar extensions

I found the cause. This transpose kernel writes its results with scalar 2-byte stores (`sh`). With Zba and Zbb both on, LLVM merges groups of those into 8-byte stores (`sd`), building each 8-byte value from shifts and ORs (`slli`, `srli`, `or`, `andn`). That gives more instructions and more register pressure, so more spills. It's a scalar store-merging choice, unrelated to the vector or tail-mask code.

The static comparison is finished: all 84 flow kernels (Qwen2.5-0.5B, Llama-3.2-1B and Gemma-3-1B; vLLM and TorchInductor flows), each at its chosen LMUL, compiled with the old and new features. All of them compiled.

| | Baseline | CHUNK(+REDUCE) |
|---|---|---|
| Instructions, new ÷ old (geomean) | 0.987 (range 0.70–1.26) | 0.958 (range 0.63–1.26) |
| Kernels with more / fewer spills + reloads | 26 / 22 | 19 / 51 |
| Total spills + reloads, old → new | 5.04 M → 5.01 M | 5.04 M → 5.00 M |
| `vsetvli`, old → new | 59,603 → 59,576 | 43,856 → 44,124 |
| New instructions used | `sh*add` 10.7 k, Zbb 5.3 k | `sh*add` 11.5 k, `minu`/`maxu` 1.6 k, Zbb 5.3 k, `czero` 12 |

- **The new features help CHUNK more than the baseline.** CHUNK's instruction count relative to the baseline improves from 0.866 to 0.840, and the `minu`/`maxu` instructions appear only in the CHUNK build. That matches the reason for adding Zbb: chunked tails compute `vl = min(remaining, VLMAX)`.
- **`vsetvli` counts barely change**, as expected: no scalar extension touches the vector configuration.
- **The regressions are the TorchInductor transpose/RoPE kernels at LMUL 8**, up to 1.26× more instructions:

  | Kernel | Instructions | Spills + reloads |
  |---|---|---|
  | `clone_transpose_view_8` (Qwen and Gemma) | about 18 k → 23 k | about 3.8 k → 4.6 k |
  | Llama `neg_slice_transpose` | 25 k → 28.6 k | 4.4 k → 4.9 k |
  | Gemma `bmm_cat` | 44 k → 48 k | 6.5 k → 7.5 k |

**Testing features one at a time** on one of the worst kernels (Llama `clone_transpose_view_8`): each feature alone is neutral or slightly better, and Zba alone saves 2%. The regression appears only with Zba and Zbb together, and `zvl256b`, `+a`, `+c` and `zicond` change nothing in this kernel.

These are static counts only, nothing was run on the board, and the LMUL picks still come from the old features. Whether the merged stores are actually slower on the X60 needs a board run.
