# SCHEMAS.md — JNI payload schemas

All payloads carry `"v": 1`. In Route B only `version`, `loadModel`, `generate`,
`cancel`, `eject`, `dropFileCache`, `countPromptTokens` cross JNI (BUILD_SPEC §7);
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

## `countPromptTokens(messagesJson: String): Int` - implemented (context compression)

Applies the model's chat template to `[{"role":"...","content":"..."}, ...]`, tokenizes the
rendered prompt, returns total token count. Same `messagesJson` shape as `generate`. Returns
**-1** on malformed input, no model loaded, template/tokenizer failure or native exception.
**No output is generated.** No output-token reservation included; callers reserve
`maxTokens`. `RealEngine` checks `count + outputReserve`; no JNI throw / abort. 

---

## `generate(messagesJson: String, paramsJson: String, sink: NativeTokenSink): String` - implemented (M2)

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
  "maxTokens": 2048,       // default 2048; clamped to [1, 8192] and to nCtx - promptTokens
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
   is re-decoded. The cached token list is a decoded watermark (v2 Step 0 #1): it
   only ever contains tokens verified to be in the KV. It advances chunk by chunk
   after each successful decode, and a cancel truncates it to the watermark (or
   clears it together with the memory when the suffix cannot be removed), so a
   cancelled prefill can never make the next turn reuse missing positions.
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
  "hitOutputLimit": false,  // true when decode stopped because generatedTokens == maxTokens
  "windowTokPerSec": [26.1, 25.4, 25.9]
}
```

`hitOutputLimit` is set only when the token cap itself ended the decode; `EOS`,
`cancel`, and a sink error leave it `false`. It is a signal to the UI, not an
error: the text produced so far is valid and is still delivered. Kotlin surfaces
it as `GenerationStats.hitOutputLimit` and `RealEngine`/`ChatViewModel` show a
status telling the user to raise **Max output tokens**.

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

`download`/`cancelDownload` are Kotlin/OkHttp (M4).

The §7 Kotlin-side calls (`parseGgufPrefix`, `inspectLocal`, `profileDevice`, `plan`,
`telemetry`) never cross JNI. Their schemas are below so the UI and the debug harness share one
contract.

---

## `inspectLocal(path): String` — implemented (M2)

GGUF header plus `modelClass`, `bytesByClass`, and the derived planner inputs. See
`GgufInspector.toJson`. `GgufInspector.fromJson` is its inverse: the planner is handed this JSON,
not a live object, so `toJson` → `fromJson` → `plan` is the real path.

```json
{"v":1,"ok":true,"arch":"qwen2","blockCount":24,"embeddingLength":896,
 "headCount":14,"headCountKv":[2,2,...],"keyLength":64,"valueLength":64,
 "contextLength":32768,"expertCount":null,"expertUsedCount":null,"slidingWindow":null,
 "tensorBytes":485452288,"tensors":[{"name":"token_embd.weight","dims":[896,151936],...}]}
```

---

## `profileDevice(modelsDir, force): String` — implemented (M3)

Two kinds of field, and the difference matters:

* **live** — memory, free storage and topology are re-read on every call (another app can take
  500 MB between two generations, and cores hotplug);
* **cached** — flash and RAM bandwidth are properties of the device, measured once and cached for
  a week in `<modelsDir>/.ullm-bench.json`. `force = true` re-measures.

Every measurement degrades to a conservative default and sets `…Measured: false`, so the planner
can say "assumed" rather than silently lying.

```json
{"v":1,"ok":true,
 "memTotalBytes":7773442048,"memAvailableBytes":2441846784,
 "swapTotalBytes":5905575936,"swapFreeBytes":2761371648,
 "freeStorageBytes":16780713984,"totalStorageBytes":109730394112,
 "modelsDir":"/storage/emulated/0/Android/data/com.universalllm.app/files/models",
 "flashSeqMBps":991.185,"flashRandMBps":1021.44,"flashDirect":true,"flashMeasured":true,
 "ramMBps":13046.3,"ramMeasured":true,
 "performanceCores":4,"onlineCores":8,"maxFreqKHz":2400000,"topologyMeasured":true,
 "abi":"arm64-v8a","socModel":"SM7435","sdkInt":36,"pageSizeBytes":4096,
 "measuredAtEpochMs":1796958435000}
```

`flashSeqMBps` / `ramMBps` are **MB/s (×10⁶ bytes/s)**, not MiB/s and not bytes/s. The native
`benchRamBandwidth` must read the destination after each `memcpy` or `-O3` deletes the copy and
the benchmark reports the cost of two clock calls (measured at 1.03e10 "MB/s" before the fix; see
HANDOFF §M3).

---

## `plan(infoJson, deviceJson, guardJson): String` — implemented (M3)

`infoJson` is `inspectLocal` output, `deviceJson` is `profileDevice` output, `guardJson` is
`{"preset":"Balanced"}` (or `{"customBytes":N}`). Empty/`{}` means Balanced.

The planner is pure Kotlin and host-tested against synthetic GGUFs, a 24 GB phone and a 1 GB
phone. Formula provenance is in `Planner`; the empirical checks are in HANDOFF §M3.

```json
{"v":1,"ok":true,"modelClass":"Dense","badge":"FullRamFit",
 "userLabel":"Fully offloadable on RAM","splitText":"0.5 GB model — all in RAM",
 "explanation":"0.5 GB model, 1.4 GB budget (59% of 2.3 GB available); …",
 "warnings":[],"canLoad":true,"fitsFully":true,"isExperiment":false,
 "guardrail":"Balanced","budgetBytes":1465108070,"memAvailableBytes":2441846784,
 "fileBytes":491400032,"weightsBytes":485452288,"fixedBytes":269315584,
 "layerBytes":216136704,"hotBytes":288450560,
 "kvType":"q8_0","kvPerTokenBytes":6528.0,"kvBytes":213909504,
 "overheadBytes":532676608,"overheadProvenance":"Estimated",
 "computeBufferBytes":322961408,"appOverheadBytes":209715200,
 "autoFitCtx":32768,"minCtx":512,"ctxTrain":32768,"slidingWindow":null,
 "minWorkingBytes":824469504,"streamedBytesPerToken":0.0,
 "activeBytesPerToken":4.85452288E8,"estTokPerSec":26.87,
 "estTokPerSecProvenance":"Estimated","flashMBps":991.185,"ramMBps":13046.3,
 "residentFraction":0.2012}
```

### Decisions that the schema encodes

* **`overheadBytes` excludes KV.** §6.4 says overhead is "compute buffer + KV + app", but AutoFit
  then divides `(budget − hot − overhead)` by `kv_per_token`, which would subtract KV twice. So
  `overheadBytes = computeBufferBytes + appOverheadBytes` and KV is added explicitly everywhere
  (`minWorkingBytes`, AutoFit, badges). Both numbers are in the payload, so the choice is visible.
* **`kvBytes` is the figure to trust**, `kvPerTokenBytes × ctx`; they differ only if a future
  sliding-window implementation caps windowed layers.
* **The resident cliff outranks "it fits".** A file above 60 % of `MemAvailable` is
  `LoadsButStreams` even if the Off guardrail would make it resident, because one background app
  is enough to get it killed.
* **Sliding windows do not shrink the estimate yet.** llama.cpp allocates per-layer caches for
  SWA models, but the GGUF's per-layer pattern is not parsed, so KV is budgeted at full size (the
  safe direction: over-reserving blocks a model, under-reserving OOMs). The window is reported in
  `slidingWindow` and a warning explains the over-reservation.
* **`estTokPerSecProvenance` is always `Estimated`.** Even with measured bandwidth it is a
  projection, not a measurement.

---

## `telemetry(): String` — implemented (M3)

A 500 ms loop (`TelemetrySampler.SAMPLE_INTERVAL_MS`) over `/proc`, non-blocking, no JNI. Callers
pass the engine's cumulative `tokensGenerated`; the sampler computes the deltas.

```json
{"v":1,"ok":true,"tsMs":1796958435870,"uptimeMs":1037,
 "memTotalBytes":7773442048,"memAvailableBytes":2190209024,"modelFileBytes":491400032,
 "rssBytes":846204928,"rssAnonBytes":384446464,"rssFileBytes":445534208,
 "minflt":235330,"majflt":48,"minfltDelta":1166,"majfltDelta":21,
 "readBytes":610865152,"readBytesDelta":0,"readMBps":0.0,
 "cpuPercent":364.5,"decodeTokPerSec":21.2,"tokensDelta":22,
 "majfltPerToken":0.9545,"streamingFromFlash":false}
```

* `RssAnon`/`RssFile` are split because `RssFile` is mmap'd page cache and reclaimable; a total
  RSS number would make an mmap'd model look expensive when it is not (and vice versa).
* `streamingFromFlash` is the §6.7 alert: `majfltDelta > 1000 × tokensDelta`. On a fully-resident
  0.5B it is `false` with under 1 fault/token; a streamed 7B is expected to trip it.
* Pressure instrumentation (v2): `memAvailableDeltaBytes` (MemAvailable change over the window)
  and the `psiMemory*` fields. On Android 16 `/proc/pressure/memory` **and** `/proc/vmstat` are
  permission-denied for the app UID (verified on RMX3990 via `run-as`), so PSI reports
  `psiMemoryReadable: false` with zeroes that must not be read as "no pressure"; the
  MemAvailable delta is the app-accessible pressure signal.
* `/proc/self/io` is readable in-app on the test phone (verified), so `readBytes` is real and not
  a fallback.
* CPU % uses `USER_HZ = 100` (Linux `USER_HZ` is 100 regardless of `CONFIG_HZ`) and is capped at
  100 % × online processors.
* Counter resets (process restart) are clamped to zero deltas instead of plotting a negative
  spike.

---

## Explore / downloads / library: Kotlin contracts - implemented (M4)

These are Kotlin types, not JNI JSON. They are the engine side of §12B and the only shapes the
UI track should code against (`FakeEngine` uses the same names).

```kotlin
typealias Badge = FitBadge        // FullRamFit, PartialOffload, HeavyOffload, LoadsButStreams, TooLarge

data class ModelSummary(repoId, name, description, downloads: Long, stars: Int,
                        updatedAgo: String, staffPick: Boolean)

data class GgufFile(name, quant, sizeBytes: Long,
                    badge: Badge?,          // null = header not inspected yet
                    recommended: Boolean,
                    ramPinnedBytes: Long,   // planner hot_bytes
                    flashStreamedBytes: Long, // weightsBytes - hotBytes
                    sha256: String?,        // lfs.oid, null for non-LFS files (unverified)
                    shardCount: Int)

data class ModelDetail(summary, files: List<GgufFile>, parameters, architecture,
                       formats: List<String>, capabilities: List<String>, readme: String)

data class LocalModel(name, path, sizeBytes: Long, quant, format, lastUsedAgo)

data class DownloadProgress(repoId, file, bytesDownloaded: Long, totalBytes: Long,
                            bytesPerSecond: Double, filesDone: Int, filesTotal: Int,
                            state: DownloadState, sha256: String?, error: String?)
// percent and verified are derived properties.
```

### `searchModels(query): List<ModelSummary>`- equivalent

`GET /api/models?search=<q>&filter=gguf&sort=downloads&direction=-1&limit=<n>&full=true`.

* The search endpoint returns **no `cardData`** (verified live, even with `full=true`), so
  `description` falls back to a capability subtitle derived from tags, e.g.
  `"Text generation · Chat"`, or `"GGUF model"` when there is nothing to say.
* `updatedAgo` is `"2 years ago"` / `"unknown"` from `lastModified`; clock skew clamps to
  `"just now"`.

### `modelDetail(repoId): ModelDetail`- equivalent

1. `/api/models/{id}` for card metadata, `/api/models/{id}/tree/main?recursive=true` for files
   and `lfs.oid`, `/raw/main/README.md` for the README.
2. GGUF files are grouped so `-0000N-of-0000M` shards appear as one row (first shard as `name`,
   sum of shard sizes as `sizeBytes`).
3. Fit badges are computed **before** download by range-peeking each GGUF header and running
   `Planner.plan` against the current device profile.

**Peek budget (deliberate deviation).** At most `maxPeekGroups = 6` model options and
`maxPeekRequests = 16` HTTP calls per detail call; the recommended quant is planned first,
then the smallest files. Requests run 3 at a time. Any file not inspected keeps
`badge = null`, `ramPinnedBytes = 0`, `flashStreamedBytes = 0` - the UI should render "not
checked", not a verdict. A split set is peeked shard by shard and merged, because each shard's
header lists only its own tensors.

Headers are cached by `lfs.oid` (content hash), so reopening a detail panel makes no network
calls. The first window is 1 MiB; a header that needs more (a 135M model's is ~1.79 MB)
fetches only the missing suffix, never byte 0 again.

### `downloadModel(repoId, file): Flow<DownloadProgress>`

* Chooses the whole shard set from the tree, downloads shards **sequentially** into
  `<name>.gguf.part`, `Range`-resumes from the part's length, and verifies SHA-256 against
  `lfs.oid` **before** an atomic rename.
* If the server ignores `Range` (200) the part restarts; a `416` means the part is already
  complete and only verification runs. A hash or size mismatch deletes the part.
* Events: `Queued -> Downloading (throttled to 4/s, overall bytes across all shards) ->
  Verifying is folded into the end of the transfer -> Done | Failed | Cancelled`.
  `bytesDownloaded` is overall; on `Failed`/`Cancelled` it includes the current `.part` bytes.
* A failure deliberately leaves finished shards and the `.part` in place; calling again
  resumes instead of restarting.

### `listLocalModels()` / `deleteModel(path)`

`LocalModelStore` scans one directory for `*.gguf`, hides continuation shards, sizes a split
set as the sum of its shards, and keeps only `lastUsed` in `.ullm-models.json` (atomic write,
corrupt file ignored). Deleting the first shard deletes every shard and any `.part` sibling.
Everything else is derived from the files on disk, so a model copied in by `adb` appears
without a database.

### Errors

Networking failures surface as `HfClient.HfException` (an `IOException`):

* `401`/`403`: `"This repository is gated: add a Hugging Face token in Settings (...)"`
* `404`: `"Not found: ..."` (and `repoInfo` returns `null` instead)
* other statuses: `"HTTP <code> for ..."`

A gated repo is never retried automatically. The token, when supplied, is sent as
`Authorization: Bearer ...`; it is not persisted by the engine.
---

## Engine contract `com.universalllm.app.engine.contract.Engine` - implemented (M5)

The shared contract from BUILD_SPEC §12B; `FakeEngine` (UI track) and `RealEngine` implement
it. Integration is one line. Flows are cold; collecting runs the work; `Flow` emission order
is preserved; failures are emitted, not thrown; terminal events then completion.

### Methods and event shapes

```kotlin
fun searchModels(query: String): Flow<List<ModelSummary>>
fun modelDetail(repoId: String): Flow<ModelDetail>
fun downloadModel(repoId: String, file: String): Flow<DownloadProgress>
fun listLocalModels(): Flow<List<LocalModel>>
fun deleteModel(path: String)
fun loadModel(path: String, config: LoadConfig): Flow<LoadState>
fun eject(): Flow<EjectResult>
fun generate(messages: List<ChatMessage>, params: SamplerParams): Flow<TokenEvent>
fun cancelGeneration()
fun telemetry(): Flow<TelemetrySnapshot>
fun getDefaults(): Flow<ModelDefaults>
fun setDefaults(defaults: ModelDefaults)
```

```kotlin
// LocalModel/ModelSummary/ModelDetail/GgufFile/DownloadProgress/Badge shapes: §M4 above.
data class ChatMessage(role, content)              // system | user | assistant
data class SamplerParams(temperature=0.7, topP=0.95, topK=40, minP=0.05,
                         repeatPenalty=1.1, maxTokens=512, seed=-1)
// seed=-1 => random; temperature=0 => greedy; clamps as in VERSIONS §9.
data class LoadConfig(nCtx=null, nThreads=null, guardrail="Balanced", kvType="q8_0")
// nCtx=null=>AutoFit; reject requested > autoFitCtx; nThreads=null=>default; clamp 1..16.
// kvType: q8_0 (default) | q4_0 | f16 (native kvFallback falls back and reports).

sealed interface LoadState {
  data class Loading(path)
  data class Loaded(path, ctx, nBatch, nThreads, loadMs, kvFallback, badge: Badge?,
                    explanation)
  data class Failed(error, explanation? = null)
}

data class EjectResult(wasLoaded, ms)
data class GenerationStats(promptTokens, generatedTokens, prefillMs, decodeMs, tokPerSec,
                           cancelled)
sealed interface TokenEvent {
  data class Token(text); data class Done(stats); data class Error(message)
}
// generate emits N Token events then exactly one Done or Error. Token.text is valid UTF-8;
// chunk boundaries are *not* word boundaries; concatenated Token.text == full answer.
// Done.tokPerSec is generatedTokens / decodeMs * 1000 for this call.

data class TelemetrySnapshot(                    // every field §12B, MiB units
  cpuName, cpuTempC, thermalStatus, memTotalMb, memUsedByOsMb, memUsedByModelMb, memFreeMb,
  modelResidentMb, modelMappedMb, flashReadMBps, majorFaultsPerSec, processCpuPct,
  batteryTempC, tokPerSec)
// emitted every 500 ms while collected; first emission primes deltas. Unavailable OEM data
// reads 0 / "Unknown", never throws. memUsedByModelMb=memResident when loaded; memFreeMb is
// MemAvailable; modelMappedMb is mmap page cache (RssFile); modelResidentMb is RssAnon;
// tokPerSec is current decode rate, 0 when idle; flashReadMBps is d(flash read bytes)/dt.

data class ModelDefaults(                        // persisted (SharedPreferences, JSON v1)
  minAutoFitCtx=2048, guardrail="Balanced", kvType="q8_0", threads=0,
  temperature=0.7, topP=0.95, topK=40, maxTokens=512, prefetch=false, hfToken="")
```

### `RealEngine` mapping

* `loadModel`: `GgufInspector` + shard scan → `Profiler` → `Planner.plan`. `plan.canLoad`
  gates; `explanation` is the planner's plain-language reason; `badge` = `plan.badge`;
  `ctx`/`nBatch`/`nThreads` from native echo; `nBatch=256`; `nCtx=plan.autoFitCtx`;
  `nThreads` = defaults.threads || performanceCores; `kvType` wire name `q8_0`/`q4_0`/`f16`;
  `guardrail` `Off|Relaxed|Balanced|Strict`. Rejects unreadable path, planner refusal,
  `requested > autoFitCtx`. Only one loaded model; a new `loadModel` replaces the old.
  `LoadedModel.clear()` then native `freeEngineLocked()` happens inside native
  `loadModel`; on failure nothing remains loaded. `InferenceService.start`. `recordUse`.
* `eject`: native `eject` (free ctx -> model -> `llama_backend_free`, `mallopt(M_PURGE)`;
  `dropFileCache` for mmap on eject per M2); `LoadedModel.clear`; `InferenceService.stop`.
  `wasLoaded`. Safe when nothing loaded.
* `generate`: `NativeEngine` chat template + sampler; `cancelled` from native;
  `tokensGenerated` counts session; no model / no user message / empty list -> `Error`.
* `telemetry` internal source `TelemetrySampler`; sample `tokensGenerated`,
  `LoadedModel.bytes`; output mapping documented above.
* `modelsDir = filesDir/models`. Defaults `SharedPreferences("ullm-engine")`.
  `DefaultsCodec.encode/decode` - `v=1`, sanitize clamps, unknown enum -> default, corrupt
  JSON -> defaults, `hfToken` trim. `setDefaults` persists sanitized; token change rebuilds
  `HfClient`. `hfToken` is passed per request as `Authorization: Bearer`, never written by
  `HfClient`, never logged. `prefetch` stored only. `staffPick` always `false` unless a list
  is provided (empty pending `UI_BRIEF.md`).
* Errors from `GgufInspector`, `Planner`, native `EngineException`, `IOException`, OOM-ish
  `Throwable` are converted to `Failed`/`Error`/`DownloadState.Failed`; `CancellationException`
  from coroutine cancellation is rethrown, not misreported as an inference error. Inside
  native, every JNI returns `{"v":1,"ok":false,"error":...}`; no `abort`, no exception
  escapes.

### `InferenceService`

`specialUse` FGS; `ACTION_START`, `ACTION_EJECT`; `ejectIntent(context)`. Ongoing
notification channel `ullm_inference`, title "Model ready", one **Eject** action
`PendingIntent.getService(... FLAG_UPDATE_CURRENT | FLAG_IMMUTABLE)`, reopen intent; alert
channel `ullm_alerts`. No wake lock. Watchdog 2 s `getMemoryInfo`: eject when `lowMemory`
or `availMem < 320 MiB`; clear `LoadedModel`; `postAlert`. `onLowMemory`, `onTrimMemory`,
`stopSelf`. `POST_NOTIFICATIONS` declared (UI requests). `start` catches
background-start restrictions. Same process as engine; service `EJECT` / auto-eject shares
native engine + `LoadedModel` with `RealEngine`.