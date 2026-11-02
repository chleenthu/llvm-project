# CPU features: `-mcpu=spacemit-x60` vs `-march=rv64gcv`

## s279 with `-mcpu=spacemit-x60` applied
Re-measured in one session (`stall/s279out/x60real.txt`). "llc x60" removes the `target-cpu`
attribute from the IR (`m$L.nocpu.llir`) and runs `llc -mcpu=spacemit-x60`. "clang x60" passes
`-mcpu=spacemit-x60` to clang, with the other clang flags as in `s279.sh` (`m$L.clangx60.s`; its
`.addrsig` line is also stripped before assembling on the board).

| LMUL | default | llc x60 (attribute removed) | clang `-mcpu=spacemit-x60` | spills (all three) |
|---|---|---|---|---|
| m1 | 10548 | 10538 (identical code) | 10515 | 7 |
| m2 | 7753 | 7724 (identical code) | 7695 | 7 |
| m4 | 6824 | 6827 (identical code) | 6752 (-1%) | 7 |
| m8 | 16457 | 16433 (identical code) | 15595 (-5%) | 17 |

- **llc x60:** the code is identical to `default`, since both already use the X60 scheduling model.
- **clang x60:** the loop does change (24 vector lines differ at m1-m4, 46 at m8), and m4/m8 are a
  little faster. The scheduling model is the same, and `-mtune=spacemit-x60` (X60 tune flags only)
  gives byte-identical code to default, so the change comes only from the X60's extensions (Zba).
- The best LLVM s279 is still m4 `topdown` (6479 above), ahead of clang x60 at m4 (6752).

`-mcpu=spacemit-x60` and `-mcpu=spacemit-x60 -march=rv64gcv` have the same scheduling model
(`SpacemitX60Model`) and the same tune flags; `-march` replaces only the CPU's ISA. These are the
features that `-mcpu=spacemit-x60` turns on and `-mcpu=spacemit-x60 -march=rv64gcv` doesn't:

```
+b +zba +zbb +zbs +zbc +zbkc      bit-manip (sh2add, andn, ...)
+zfh +zfhmin +zvfh +zvfhmin       half-precision scalar / vector
+zicond +zicbom +zicbop +zicboz   czero, cache-block ops
+zvl256b                          VLEN >= 256 known at compile time
+xsmtvdot +zvkt +zkt ...          vendor dot-product, constant-time
+ss*/sv*/zic*/za64rs ...          privileged / profile features
```

On s279, `-mcpu=spacemit-x60 -march=rv64gcv` gives byte-identical code to plain `-march=rv64gcv`;
only `-mcpu=spacemit-x60` alone changes the loop (Zba: `slli` + `add` becomes `sh2add`).

## `target-cpu=generic-rv64` vs `spacemit-x60`
How clang's flags reach the IR (and llc):

| clang flag | IR attribute | llc flag | Controls |
|---|---|---|---|
| `-march=rv64gcv` | `"target-features"` | `-mattr=+m,+v,...` | ISA extensions |
| `-mcpu=spacemit-x60` | `"target-cpu"` (+ that CPU's features) | `-mcpu=` | CPU: default features and default tuning |
| `-mtune=generic-ooo` | `"tune-cpu"` | `-mtune=` | scheduling model and tune flags only |

With only `-march`, clang still writes `"target-cpu"="generic-rv64"` (the default CPU). `-march`
replaces only the CPU's extension list; it does not touch `target-cpu` or `tune-cpu`
(`clang -mcpu=spacemit-x60 -march=rv64gcv -mtune=generic-ooo` keeps `target-cpu=spacemit-x60` and
`tune-cpu=generic-ooo`). The scheduling model comes from the tune CPU, which is the CPU when
`-mtune` is not given (`RISCVSubtarget.cpp:97`).

The two CPUs share only the scheduling model (`RISCVProcessors.td:105`, `:888`):

| | `generic-rv64` | `spacemit-x60` |
|---|---|---|
| Scheduling model | `SpacemitX60Model` | `SpacemitX60Model` (same) |
| Default ISA | `+64bit,+i` only (the rest from `-march`) | RVA22S64 + V + X60 extensions (list below) |
| CPU property | - | `+unaligned-scalar-mem` (kept even with `-march`) |
| Tune flags | `optimized-nf2-segment-load-store`, `enable-select-optimize` | those two, plus `dlen-factor-2` (data path is half of VLEN), `optimized-nf3/nf4-segment-load-store`, `vxrm-pipeline-flush`, `prefer-ascending-load-store`, `no-default-unroll` |

On s279 the extra tune flags change nothing (`-mtune=spacemit-x60` is byte-identical to default).

Complete `target-features` (`+` entries only) from this clang:

`-march=rv64gcv` (24):
```
+64bit,+a,+c,+d,+f,+i,+m,+relax,+v,+zaamo,+zalrsc,+zca,+zcd,+zicsr,+zifencei,+zmmul,
+zve32f,+zve32x,+zve64d,+zve64f,+zve64x,+zvl128b,+zvl32b,+zvl64b
```

`-mcpu=spacemit-x60 -march=rv64gcv` (25): the same plus `+unaligned-scalar-mem`.

`-mcpu=spacemit-x60` (63):
```
+64bit,+a,+b,+c,+d,+f,+i,+m,+relax,+ssccptr,+sscofpmf,+sscounterenw,+sstc,+sstvala,+sstvecd,
+svade,+svbare,+svinval,+svnapot,+svpbmt,+unaligned-scalar-mem,+v,+xsmtvdot,+za64rs,+zaamo,
+zalrsc,+zba,+zbb,+zbc,+zbkc,+zbs,+zca,+zcd,+zfh,+zfhmin,+zic64b,+zicbom,+zicbop,+zicboz,
+ziccamoa,+ziccif,+zicclsm,+ziccrse,+zicntr,+zicond,+zicsr,+zifencei,+zihintpause,+zihpm,
+zkt,+zmmul,+zve32f,+zve32x,+zve64d,+zve64f,+zve64x,+zvfh,+zvfhmin,+zvkt,+zvl128b,+zvl256b,
+zvl32b,+zvl64b
```

A `+m,+a,...` list is the `llc -mattr=` / `"target-features"` form; clang's `-march` takes an ISA
string instead, e.g. `-march=rv64gcv_zba_zbb_zbs_zicond_zfh_zvfh_zvl256b`.

triton-cpu kernels (`~/triton-cpu/third_party/cpu/llvm.cc:23-44`) use CPU `generic-rv64` and features
`+m,+f,+d,+v`: X60 scheduling, but no `+a`/`+c` and no Zba/Zbb. `TRITON_RISCV_MARCH` only affects the
C code compiled by clang (ELF runners, launcher), not kernel code generation.
