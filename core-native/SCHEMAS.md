# SCHEMAS.md — JNI payload schemas

All payloads carry `"v": 1`. In Route B only `version`, `loadModel`, `generate`,
`cancel`, `eject` and `dropFileCache` cross JNI (BUILD_SPEC §7);
`parseGgufPrefix`, `inspectLocal`, `profileDevice`, `plan` and `telemetry` are
Kotlin and are documented with the Kotlin code.

Nothing below is aspirational: only implemented functions are listed.

**Failure convention.** Every function that returns JSON returns
`{"v":1,"ok":false,"error":"<message>"}` on failure, and never throws or aborts
across JNI. `ok` is only omitted from `version()`, which has no failure path.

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

## `loadModel(path: String, configJson: String): String` — implemented (M2)

Loads a GGUF with `mmap` (never a copy, never a hard `mlock`), then creates one
context sized for this model. Any previously loaded model is freed first, so
loading is not additive. Serialised with `generate`/`eject` by a single mutex.

### Request

`configJson` — all keys optional; unknown keys are ignored:

```json
{
  "v": 1,
  "nCtx": 4096,          // clamped to [256, 131072]; default 4096
  "nBatch": 512,         // clamped to [32, 4096]; default 512
  "nThreads": 4,         // clamped to [1, 16]; default 4
  "nThreadsBatch": 4,    // clamped to [1, 16]; default = nThreads
  "mlock": false,        // true => LLAMA_LOAD_MODE_MMAP_MLOCK; default false
  "kvType": "q8_0"       // "q8_0" | "f16" | "q4_0"; default "q8_0"
}
```

`n_ubatch` is `min(nBatch, 512)`. `n_seq_max` is 1: the engine is single-turn.

### Kernel/backend choices

* `type_k` = `type_v` = `kvType`.
* `flash_attn_type` = `LLAMA_FLASH_ATTN_TYPE_AUTO` (required for a quantised
  V-cache). If context creation fails with the quantised cache, the engine
  retries once with `f16`/`f16` and flash attention disabled, and reports
  `kvFallback: true`. It never fails the load because of the KV type alone.
* `check_tensors = false`, `n_gpu_layers = 0` (CPU backend only).

### Reply

```json
{
  "v": 1,
  "ok": true,
  "loadMs": 785.2,          // wall time for free+backend init+load+context
  "ctx": 4096,              // effective llama_n_ctx()
  "nBatch": 512,
  "nThreads": 4,
  "nThreadsBatch": 4,
  "kvFallback": false,
  "mmap": true
}
```

`ctx` is the value llama.cpp actually allocated, which may differ from the
request (e.g. rounded or capped by the model).

---

## `generate(messagesJson: String, paramsJson: String, sink: NativeTokenSink): String` — implemented (M2)

One chat completion, blocking. Serialised with `loadModel`/`eject` by the same
mutex. Must be called off the main thread.

### Request — `messagesJson`

```json
{
  "v": 1,
  "messages": [
    {"role": "system",    "content": "…"},
    {"role": "user",      "content": "…"},
    {"role": "assistant", "content": "…"}
  ]
}
```

`messages` must be a non-empty array; each entry needs `role` and `content`.
The prompt is built with the model's own chat template
(`llama_model_chat_template(model, nullptr)`); if that is missing or
llama.cpp rejects it, the built-in ChatML template is used
(`llama_chat_apply_template(nullptr, …)`). The reply does not currently report
which template was used — the engine logs nothing and callers cannot tell; this
is intentional, both paths produce a valid prompt.

### Request — `paramsJson`

All keys optional:

```json
{
  "v": 1,
  "maxTokens": 128,        // clamped to [1, 8192] and to nCtx - promptTokens
  "temperature": 0.7,      // <= 0 selects greedy sampling
  "topK": 40,
  "topP": 0.95,
  "minP": 0.05,
  "repeatPenalty": 1.1,
  "repeatLastN": 64,
  "seed": 4294967295,      // 0xFFFFFFFF = random
  "ignoreEos": false       // benchmark only: keep going past EOG
}
```

### Context handling

1. The prompt is tokenised with BOS added.
2. If `promptTokens + maxTokens > nCtx`, the oldest non-system message (and a
   following assistant message, to keep roles alternating) is dropped and the
   prompt is re-tokenised. `maxTokens` is then clamped to the remaining room.
3. KV prefix reuse: the longest common prefix with the previous generation's
   token list is kept and the rest of sequence 0 is removed with
   `llama_memory_seq_rm(memory, 0, common, -1)`. If the memory cannot remove a
   suffix (recurrent/M-RoPE model), the whole memory is cleared and the prefix
   is re-decoded.
4. The prompt is decoded in `nBatch`-sized chunks; logits are requested only for
   the final token.

### Streaming

Token pieces are not decoded to text in native code. Each piece's raw UTF-8
bytes are delivered to `NativeTokenSink.onTokenBytes(byte[])` on the generate
thread; Kotlin assembles complete characters with `Utf8Accumulator` before
calling the public `TokenSink.onToken(String)`.

This is a deliberate deviation from a native `char*` callback: a token can end
mid-UTF-8-sequence (very common for CJK and emoji), and the accumulator is unit
tested, whereas native string handling is not. A partial character at
end-of-stream is emitted as U+FFFD by `flush()` rather than dropped.

The sink must not call `eject()`/`loadModel()`/`generate()` — they would deadlock
on the engine mutex.

### Reply

```json
{
  "v": 1,
  "ok": true,
  "cancelled": false,
  "sinkError": false,       // sink threw; treated as a cancel
  "promptTokens": 41,
  "generatedTokens": 128,
  "prefillMs": 210.4,
  "decodeMs": 4980.1,
  "tokPerSec": 25.7,        // generatedTokens / decodeMs
  "kvReused": 0,            // tokens of KV prefix that were reused
  "turnsDropped": 0,        // messages dropped to fit the context
  "windowTokPerSec": [26.1, 25.4, 25.9]
}
```

`windowTokPerSec` is throughput over consecutive ~5 s windows of the decode
loop, plus a final partial window. Empty when the generation is shorter than
one window. It is the sustained figure required by §12 M2 — `tokPerSec` is a
burst mean.

If cancelled during prefill, `generatedTokens` is 0 and the usual timing fields
are 0. The reply is still `ok: true` with `cancelled: true`.

---

## `cancel(): void` — implemented (M2)

Sets an atomic flag and returns immediately. Safe from any thread, including
while `generate` holds the mutex. The flag is observed by the decode loop and by
llama.cpp's abort callback (`llama_set_abort_callback`), so a long prefill is
interruptible too. `loadModel` and `generate` reset the flag when they start.

---

## `eject(): String` — implemented (M2)

Frees context → model → `llama_backend_free()`, drops the cached token list and
calls `mallopt(M_PURGE, 0)` to return allocator arenas to the OS. Idempotent;
calling it with nothing loaded succeeds with `wasLoaded: false`.

```json
{"v":1,"ok":true,"wasLoaded":true,"ms":77.6}
```

`llama_backend_init()` is re-run on the next `loadModel`. This is what makes
eject/reload cycles flat instead of growing RSS.

---

## `dropFileCache(path: String): Boolean` — implemented (M2)

`open(path, O_RDONLY)` → `posix_fadvise(fd, 0, size, POSIX_FADV_DONTNEED)` →
`close`. Returns `false` on any failure and never throws.

Purpose: after `eject()` the weights are unmapped, but the kernel can still hold
hundreds of MB of clean page cache from them. On a memory-constrained phone this
lets the engine return that memory immediately instead of waiting for pressure.
It is also the mechanism the benchmark harness uses to get reproducible **cold**
model loads without root (the phone cannot `drop_caches`).

---

## Not yet implemented

`parseGgufPrefix`, `inspectLocal`, `profileDevice`, `plan`, `telemetry` are
Kotlin (§7) and are documented next to their code. `download`/`cancelDownload`
are Kotlin/OkHttp (M4).
