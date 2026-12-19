# CPU features detail: `-march=rv64gcv` vs the old triton-cpu list

LLVM turns on the extensions each listed feature implies, so the short list `+m,+f,+d,+v,+zvfhmin` grows when compiled. I checked the ISA string LLVM writes into the object file (`.attribute 5`) for each setting:

| Extension | `-march=rv64gcv` | Old triton-cpu list | Where it comes from |
|---|---|---|---|
| `i`, `m`, `f`, `d`, `v` | yes | yes | listed (`i` and 64-bit come from the triple) |
| `zicsr` | yes | yes | implied by `+f` |
| `zmmul` | yes | yes | implied by `+m` |
| `zve32x`, `zve32f`, `zve64x`, `zve64f`, `zve64d` | yes | yes | implied by `+v` |
| `zvl32b`, `zvl64b`, `zvl128b` | yes | yes | implied by `+v` |
| `a`, `zaamo`, `zalrsc` | yes | **no** | `zaamo`/`zalrsc` are the two halves of `a` |
| `c`, `zca`, `zcd` | yes | **no** | `zca`/`zcd` are the two halves of `c` (with `d`) |
| `zifencei` | yes | **no** | the `g` in `rv64gcv` includes it; `+m,+f,+d` doesn't |
| `relax` | yes | **no** | a linker-relaxation option for clang, not an ISA extension |
| `zvfhmin` | no | **yes** | listed |

So the accurate statement: the old list is `-march=rv64gcv` minus `a` (with `zaamo`, `zalrsc`), `c` (with `zca`, `zcd`), `zifencei` and `relax`, plus `zvfhmin`. The `zve*`, `zicsr` and `zmmul` you listed are not missing, because `+v`, `+f` and `+m` imply them.

For kernel code, only `c` changes anything (2-byte instructions, so smaller code). `a` matters only for atomics, `zifencei` only for self-modifying code, and `relax` only for linking.

The new list also leaves out `zifencei` and `relax`. Everything else from `rv64gcv` is in it, plus `zvfhmin`, `zvl256b`, `zba`, `zbb`, `zbs` and `zicond`; `zba`+`zbb`+`zbs` also turn on `b`.
