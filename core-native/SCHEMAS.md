# SCHEMAS.md — JNI payload schemas

All payloads carry `"v": 1`. In Route B only `loadModel`, `generate`, `cancel` and
`eject` cross JNI (BUILD_SPEC §7); `parseGgufPrefix`, `inspectLocal`,
`profileDevice`, `plan` and `telemetry` are Kotlin and are documented with the
Kotlin code in M2/M3.

Nothing below is aspirational: only implemented functions are listed.

---

## `version(): String` — implemented (M1)

Diagnostic only, no inputs. Never throws across JNI.

```json
{
  "v": 1,
  "llama": "1.1.1",
  "system": "AVX = 0 | ... | NEON = 1 | ARM_FMA = 1 | ... | DOTPROD = 1 ..."
}
```

`system` is llama.cpp's `llama_print_system_info()`, escaped for JSON. It is used
as build evidence: on the test device it must report `NEON = 1` and `DOTPROD = 1`
and must not report `i8mm`/`SVE` support.

---

## Planned (not yet implemented)

`loadModel`, `generate`, `cancel`, `eject` — schemas will be added in M2 together
with the code. Do not code against guesses; this file is the contract.
