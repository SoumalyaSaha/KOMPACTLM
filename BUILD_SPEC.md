# BUILD_SPEC.md — Universal Offline LLM Engine (Android)
## Final build specification for the coding agent

**Status:** This is the authoritative build document. It is `AGENT_SPEC.md` with every correction from the feasibility research applied. Where this file and `AGENT_SPEC.md` disagree, **this file wins**. The feasibility report (`REPORT.md`, same folder) is background evidence only — do not build from it directly.

**Project:** Android app (arm64-v8a only, sideloaded APK) that runs GGUF models fully offline. Weights are memory-mapped from the GGUF file so models larger than RAM can load; the kernel pages weights from flash. Includes Hugging Face search and download, a pre-download "will it fit" analyzer, memory guardrails, an AutoFit context slider, one-tap eject, and a live task-manager HUD.

**Offline means:** inference never needs network. Network is used only for Hugging Face browse and download.

**Speed is not a goal.** Target models are mostly sub-2B quantized (1.5B Q4_K_M runs ~7–10 tok/s burst on the test phone class; 0.5B ~15–22 tok/s). Larger models must load and run correctly, however slowly.

**Non-goals for v1:** Vulkan/OpenCL, a custom expert LRU cache, Play Store release, multimodal models, tool calling, iOS.

---

## 1. Route decision (read first — this is the biggest scope call)

**Route B (this build): Kotlin + JNI straight to llama.cpp.** The app is Kotlin/Jetpack Compose. The native layer is llama.cpp's own C API, called through a thin JNI wrapper, starting from upstream's own `llama.android` example. All planner, profiler, GGUF-inspector and guardrail logic lives in Kotlin. No Rust core in v1.

**Why:** the feasibility research found this is the path every comparable solo project actually took. It roughly halves the project (~150–250 h vs ~300–510 h for the Rust-core route) and avoids the highest abandonment risk for a solo developer with no Rust/JNI/NDK experience: the native-debug wall (first SIGSEGV/tombstone with no readable error). The differentiators (planner + AutoFit + guardrails + HUD) live in the app layer either way and are unaffected by this choice.

**Route A (deferred, not this build):** the Rust core from `AGENT_SPEC.md` (gguf/planner/profiler/engine crates via `llama-cpp-2`) becomes a later refactor, not the first milestone. Do not start it now. If the developer specifically wants the Rust learning outcome, stop and ask before switching — it roughly doubles the project.

**Record the decision and its reasons in `VERSIONS.md` before M1.**

---

## 2. Final architecture

```
┌──────────────────────────── Android app (Kotlin) ────────────────────────────┐
│ Compose UI: Chat | Explore HF | Loaded & Guardrails | Task Manager            │
│ InferenceService (ForegroundService, SPECIAL_USE, memory watchdog)            │
│ Net layer (OkHttp): HF search/tree API, Range peek, resumable download, SHA256│
│ Platform probes: ActivityManager, PowerManager thermal headroom, BatteryMgr   │
│ Planner (Kotlin): budget, KV-size solver (AutoFit), offload split, badges    │
│ Profiler (Kotlin): /proc/meminfo, statvfs, flash MB/s, RAM MB/s, CPU topo    │
│ GGUF inspector (Kotlin): incremental header parser (bytes in → NeedMore)     │
│ Classifier (Kotlin): Dense | SparseMoE | PLE/Lookup, tensor hot/cold tags    │
│ Telemetry (Kotlin): 500 ms snapshot from /proc/self/* + tok/s                │
└───────────────┬──────────────────────────────────────────────────────────────┘
                │ JNI (thin: load, generate, cancel, eject, telemetry)
┌───────────────▼────────────── llama.cpp (C++, CPU: NEON, dotprod, fp16) ─────┐
│ Weights mmap'd read-only from the GGUF file (never copied into RAM)           │
│ Vulkan OFF. Flash attention ON for quantized KV (see §6).                     │
└───────────────────────────────────────────────────────────────────────────────┘
```

**Memory model.** Weights are mmap'd read-only from the GGUF file. The kernel page cache keeps recently used pages resident and faults the rest from flash. Influence this with `madvise`/`posix_fadvise` hints and by never copying weights. Hot/cold tagging drives the planner's estimates and the optional prefetcher; it does not move memory by itself. **Anonymous memory (KV cache, compute buffers, weight repacking) is what gets the app killed — budget it strictly (§5).**

## 3. Repo layout

```
universal-llm/
├─ BUILD_SPEC.md          (this file — the authority)
├─ AGENT_SPEC.md          (original spec, superseded where it conflicts)
├─ REPORT.md              (feasibility evidence, background only)
├─ HANDOFF.md  VERSIONS.md
├─ core-native/           (llama.cpp as a pinned submodule/commit + JNI wrapper)
│  ├─ llama.cpp/          (pinned git commit — record it in VERSIONS.md)
│  ├─ jni/                (thin JNI: load, generate, cancel, eject, telemetry)
│  └─ CMakeLists.txt
└─ android-app/
   ├─ settings.gradle.kts  build.gradle.kts
   └─ app/
      ├─ build.gradle.kts   (native build task, see §10)
      └─ src/
         ├─ main/  (manifest, Kotlin, Compose)
         └─ debug/ (SmokeTestReceiver, exported only in debug)
```

## 4. Toolchain (pin everything on day one, record in VERSIONS.md)

- Android Studio (SDK, platform-tools), Android NDK **27.2.12479018 or 29.0.14206865** (pin one; do not let the build auto-pick the newest), JDK 17.
- `cmake` and `ninja` on PATH (llama.cpp builds through CMake).
- App: `minSdk 28`, `targetSdk 36`, `abiFilters = ["arm64-v8a"]`, Kotlin + Jetpack Compose.
- Link the C++ runtime statically (`c++_static`) so no extra `libc++_shared.so` is needed. If a runtime crash mentions a missing `libc++_shared.so`, switch deliberately and package it.
- **Native build must be Release (`-O3`) even in debug Gradle builds.** Debug `-O0` native code was measured 37× slower (0.5 vs 18.5 tok/s). Verify with `build.ninja` optimisation flags and the `.so` size.
- **Enable fp16 in the native build flags** (the first Android build fails without it: `instruction requires: fullfp16`).
- **16 KB page size:** NDK r28+ aligns by default, but verify the `.so` LOAD segments with `llvm-readelf` and run `zipalign -c -P 16` on the APK (M1 and M5 acceptance).
- **Test phone (record on day one in VERSIONS.md):** Samsung Galaxy M35 5G. Record `MemTotal` from `/proc/meminfo` in the S0 spike (§8) — the 6 GB vs 8 GB variant is unknown and it changes every planner budget.
- **Test-device CPU fact (do not assume otherwise):** the Exynos 1380 is Cortex-A78/A55, ARMv8.2. It has **no i8mm, no SME/SME2**; KleidiAI falls back to DotProd. The backend is NEON, dotprod, fp16 — not i8mm.
- Do not bump pinned versions mid-project.

## 5. Hard rules for the agent

1. **Never invent support.** A model runs only if the pinned llama.cpp implements its `general.architecture`. Unknown architecture means show "Unsupported architecture"; do not guess.
2. **Pin everything** (§4). Record versions in `VERSIONS.md`. Do not bump mid-project.
3. **No hard `mlock`.** Android limits it (64 KiB `RLIMIT_MEMLOCK`; llama.cpp logs a warning and carries on). Try it, tolerate failure, never crash on it.
4. **Weights are mmap'd, not copied.** Anonymous memory (KV cache, compute buffers, repacking) is what gets the app killed, so budget it strictly (§6).
5. **No panics/aborts across JNI.** Every exported function validates its inputs and returns an error JSON on failure. A C++ abort cannot be caught — avoid passing bad pointers and validate shapes before calling into llama.cpp.
6. **Verify, don't assume.** After each milestone, run the listed acceptance tests and paste the evidence (test output, `logcat` lines) in `HANDOFF.md`. A milestone isn't done until its acceptance tests pass.
7. **Host-first where possible.** Pure logic (planner math, GGUF parser, classifier) must unit-test on the host (JVM tests) before device testing. Android-only code sits behind platform checks.
8. **Commit after every green step.** Keep `HANDOFF.md` current (what's done, what's next, known issues).
9. **Human review of every native/JNI change.** Never accept an AI fix that removes a guardrail, adds an unchecked unwrap, or clones data to "fix" a borrow/lifetime error without understanding it.
10. **Record the test phone's `MemTotal` and RAM variant in `VERSIONS.md` on day one.**

## 6. Kotlin modules

### 6.1 GGUF inspector (incremental parser)
- API: `parsePrefix(bytes: ByteArray) -> ParseResult`, where `ParseResult.NeedMore(atLeast: Long)` tells the caller how many bytes to fetch next.
- Format: magic `GGUF`, version (accept 2 and 3), `tensor_count`, `kv_count`, then KV entries, then tensor infos (`name`, `n_dims`, `dims[]`, `type`, `offset`), then padding to `general.alignment` (default 32). The tensor data section starts after that.
- Must handle every metadata value type including nested arrays and arrays of strings (tokenizer vocab can be very large).
- `GgufInfo`: `arch`, `name`, `file_type`, `alignment`, `data_start`, `tensors[{name, offset, size}]`, plus architecture keys: `block_count`, `embedding_length`, `attention.head_count`, `attention.head_count_kv` (may be a per-layer array), `attention.key_length`/`value_length` (else derive), `context_length`, `expert_count`, `expert_used_count`, `attention.sliding_window` (if present), `tokenizer.chat_template` presence.
- **Tensor sizes come from offsets, not from a quant-type table:** sort by `offset`; size = next offset − offset; the last tensor ends at `file_size − data_start`. `file_size` is known from HTTP `Content-Length` or `stat`.
- Split models (`*-00001-of-0000N.gguf`): parse shard 1 for metadata; the total size is the sum of shard sizes (from the HF tree API or local siblings).

### 6.2 Classifier
- `Class::SparseMoE` if `expert_count > 1`; `Class::Lookup` if any tensor name contains `per_layer_token_embd` (or another large embedding-lookup tensor); otherwise `Class::Dense`.
- Tag each tensor `Hot`, `LayerStream`, `ExpertCold` or `LookupCold`:
  - `Hot`: `token_embd`, `output`, `output_norm`, all norms, attention tensors (`attn_*`), router (`ffn_gate_inp`), shared experts (`*_shexp`).
  - `LayerStream`: dense `blk.N.ffn_*`.
  - `ExpertCold`: `*_exps` routed expert tensors.
  - `LookupCold`: `per_layer_token_embd` and similar.
- Unknown tensor names default to `LayerStream`. Never fail on unknown names.

### 6.3 Profiler
- `mem_total`, `mem_available` from `/proc/meminfo`; free storage via `statvfs` on the models dir.
- **Flash bandwidth:** read ~128 MB sequentially in 1 MB blocks from a model file (or a generated file) bypassing the page cache: try `O_DIRECT` with aligned buffers, and if the filesystem rejects it, `posix_fadvise(DONTNEED)` then read. **Also measure a random-access pattern**, not only sequential. **Evict the file from cache first** (`posix_fadvise(DONTNEED)`) — calibrating on a cached file reports fantasy numbers. Store MB/s. Until measured, assume a conservative default (800 MB/s) and mark it "estimated".
- **RAM bandwidth:** time a 256 MB `memcpy`.
- **CPU topology:** read `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq`; "performance cores" = max freq ≥ 80% of the highest. **The fallback to "all cores" is required, not optional** — these files vanish when cores hotplug offline and sysfs policy is OEM-dependent.
- Cache results; re-measure on demand from a settings button.

### 6.4 Planner math, guardrails, badges (CORRECTED — read carefully)

**Guardrail presets** (percent of `MemAvailable` the model may claim): Strict 50, Balanced 60 (default), Relaxed 75, Custom (user GB). Thermal policy is handled in Kotlin with `PowerManager` thermal status: at `THERMAL_STATUS_MODERATE` or worse, reduce threads or pause; do not use fixed °C thresholds.

**Definitions**
- `budget` = preset % × `mem_available` at load time (or custom GB).
- `overhead` = **compute buffer (from the llama.cpp load log) + KV + app ~200 MB, measured per model. The old 400 MB constant is WRONG and too low** (one compute buffer alone is 317 MiB for a 0.6B model at ubatch 512; weight repacking adds ~1.13 GB anon). M3 must validate the **total** anonymous figure (KV + compute buffer), not just KV.
- `kv_per_token` = `2 × Σ_layers (n_head_kv × head_dim) × bytes_per_elem(kv_type)`, using per-layer `head_count_kv` when it is an array. If a sliding window applies to some layers, cap those layers at `window` tokens. **KV quant factors are 0.53125 (Q8_0) and 0.28125 (Q4_0) — not 0.5 / 0.25.** Validate against the real KV allocation in llama.cpp's load log (accept ±15%); fix the formula if it is off.
- **Sliding window: read it from GGUF metadata, never assume it.** (Gemma 3 1B window is 512, not 1024; 1024 applies to 4B/12B/27B.)
- `hot_bytes` by class:
  - Dense: embeddings + output + norms + the 2 largest `blk.N` groups.
  - SparseMoE: all `Hot` tensors + one layer's active experts.
  - Lookup/PLE: all tensors except `LookupCold`.
- `min_working` = `hot_bytes + kv_per_token × min_ctx + overhead`.

**AutoFit context:** `max_ctx = floor((budget − hot_bytes − overhead) / kv_per_token)`, rounded down to a multiple of 256, clamped to `[min_ctx, min(32768, ctx_train)]`. Slider range 512 to 32768. **Block loading** if `max_ctx < min_ctx`, and say why.

**Streamed bytes per token** (`S`) and active bytes (`A`):
- Dense: `W_layers` = bytes in `blk.*`. `S = max(0, W_layers − max(0, budget − fixed − kv(ctx)))`. `A = W_layers`.
- SparseMoE: `E` = total `ExpertCold` bytes; `f = expert_used/expert_count`; expert cache = whatever budget remains after hot tensors and KV; `h = min(1, cache/E)`; `S = (1 − h) × f × E` plus any non-expert overflow as in Dense. `A = nonexpert + f×E`.
- Lookup: `S ≈ n_layer × row_bytes` (negligible); `A` = non-lookup weights.
- `est_tok_s = 1 / (S / flash_bw + A / ram_bw)`. Show as an estimate, with "measured" or "assumed" next to the bandwidth source.

**Resident-fraction cliff (ADD — the most important planner correction).** Measured: a dense model runs at 32–34 tok/s at 95–100% resident, 3.4 tok/s at 79% resident, 0.8 tok/s at 63%. A 7B dense model on a 6 GB phone runs at ~0.3 tok/s and is one background app away from being killed. **Cap the recommended tier at file size ≤ ~60% of MemAvailable.** Above that, the model is an explicit experiment, not a supported tier.

**Badges (thresholds are configurable constants):**

| Badge | Condition |
|---|---|
| Full RAM fit | `file_size + kv(min_ctx) + overhead ≤ budget` |
| Partial storage offload | `min_working ≤ budget` and `est_tok_s ≥ 2.0` |
| Heavy storage offload (slow) | `min_working ≤ budget` and `0.2 ≤ est_tok_s < 2.0` |
| Loads but streams (experiment) | `min_working ≤ budget` but file > ~60% of MemAvailable — loads and generates, but streams from flash and will be slow; say so plainly |
| Likely too large | `min_working > budget`, or `file_size > free_storage − 3 GB` (when downloading), or `est_tok_s < 0.2`, or unsupported architecture |

(The 0.2 tok/s floor is kept, but it is a floor, not a usability gate — a 7B dense load at ~0.3 tok/s passes the floor while being practically unusable for chat. The resident-fraction rule above is the real gate.)

**User-facing labels (AirLLM-style, what the Explore tab actually shows).** The badge above is the internal state; the user sees one of these plain labels, computed live from the phone's actual `MemAvailable` at that moment (never hardcoded — the same model is fully offloadable on a 12 GB phone and partial on a 6 GB one):
- Full RAM fit → **"Fully offloadable on RAM"**
- Partial storage offload / Heavy storage offload → **"Partially offloadable (RAM + storage)"** (heavy also adds "slow")
- Loads but streams → **"Loads but streams from storage"**
- Likely too large → **"Likely too large for this phone"**
Each row also shows the split: e.g. "2.5 GB model — ~1.9 GB in RAM, ~0.6 GB streamed". The Explore detail panel shows this split per GGUF file, so the user sees it *before* downloading.

**Reference table — 8 GB phone, MemAvailable ~4–4.5 GB typical (estimates, the phone computes the real numbers live).** Weights are Q4_K_M; KV is Q8_0 at 2048 ctx; overhead = compute buffer + ~200 MB app.

| Model | Weights | KV (2k ctx) | Total anon + weights | Verdict on 8 GB |
|---|---|---|---|---|
| Qwen3-0.6B | ~0.4 GB | ~244 MB | ~1.1 GB | Fully offloadable on RAM |
| Qwen3-1.7B | ~1.1 GB | ~250 MB | ~1.9 GB | Fully offloadable on RAM |
| Qwen3-4B | ~2.5 GB | ~313 MB | ~3.4 GB | Partially offloadable (RAM + storage) — fits when the phone is quiet, tips into streaming with other apps open or a bigger context |
| Qwen3-7B / 8B | ~4.1–4.7 GB | ~300 MB | ~4.6–5.2 GB | Loads but streams from storage (~0.3–1 tok/s) |

On a 6 GB phone (MemAvailable ~2.5–3 GB) the same 4B model is already "Loads but streams". This is why the M35's RAM variant must be recorded on day one (§4) — it moves the whole table.

**KV cache and sliding window — the developer's question, answered.** Capping context *does* bound the KV cache, but it does not make KV free, and it is two separate mechanisms:
- **Sliding window attention** is a *model architecture* feature, not something the app does. Only models built with it get the benefit (Gemma 3 1B: 512 tokens). Qwen3 and most other models use full attention, so their KV grows with the full context.
- **Context shift** is what the app does: when the context fills up, drop the oldest turns (keep the system prompt) and re-decode. This caps KV for *every* model at `kv_per_token × n_ctx` — and AutoFit picks `n_ctx` from the budget, so the cap is real.
- The cap still costs real RAM: at Q8_0 and 2048 ctx, KV is ~244 MB for a 0.6B model and ~313 MB for a 4B model. At 8192 ctx the 4B model's KV alone is ~1.25 GB; at 32768 it is ~5 GB. The planner must budget it per model — it cannot be skipped.
- And KV is usually **not** the biggest item: the weights are. A 4B model's 2.5 GB of weights dwarfs its 313 MB of KV. The planner's job is the sum, not KV alone.

**Quant sorter (Explore tab):** for each repo, list `.gguf` files with sizes; group split shards; rank by (fits badge, then largest quant that stays "Full RAM" or "Partial"); mark the top one "Recommended". Parse names for the quant tag (`Q4_K_M`, `IQ3_XXS`, …) but trust the GGUF `file_type` once peeked. **Rank models by KV/token as well as file size; de-prioritise Phi-3-mini and SmolLM2-1.7B for long context** (their full-MHA KV caches are 3–7× larger per parameter than GQA models).

### 6.5 Engine (JNI to llama.cpp)
- `load(path, LoadConfig)`: `use_mmap=true`, `use_mlock=false` (optional "try mlock" flag that tolerates failure), `n_ctx` from AutoFit, `n_batch=512` (tunable), `n_threads` = performance-core count **capped at 4** (not 6 — on the 4-perf-core test device more threads can make decode slower; derive from topology, don't hardcode), KV types from config. Quantized V-cache needs flash attention in llama.cpp; enable `flash_attn` when KV type isn't f16 (llama.cpp hard-errors at load otherwise; `-fa auto` enables it automatically). Verify the pinned build supports it on CPU, and fall back to f16 KV with a warning if not.
- **Chat:** use the model's embedded chat template (`llama_chat_apply_template`), with a ChatML fallback if absent. Keep the token history and reuse the KV cache for the common prefix, decoding only new tokens. On context overflow, drop the oldest turns (keep the system prompt) and re-decode. **Check the `kv_cache_seq_rm` return bool; on `false` (M-RoPE/recurrent models) fall back to whole-sequence clear + full re-prefill.**
- **Sampling:** llama.cpp sampler chain: temperature, top-k, top-p, min-p, repeat penalty, seed; defaults in settings.
- **Streaming:** emit token pieces through the callback. Tokens can split a multi-byte UTF-8 character: buffer bytes and only emit valid UTF-8.
- **Cancel:** an atomic flag checked between tokens; `generate` returns promptly. (There is no built-in cancel in the bindings — implement it in the generate loop.)
- **Eject:** idempotent. Cancel generation, join threads, drop sampler → context → model, **plus an explicit allocator purge** (~1.2 GB of allocator memory is retained otherwise — dropping the file pages alone does not reclaim it). Optionally `posix_fadvise(DONTNEED)` on the file. Target: memory reclaimed and API returns quickly — **measure the eject time and log it; do not claim "well under a second" until measured.**
- Stats per generation: prompt tokens, generated tokens, prefill ms, decode tok/s.

### 6.6 Prefetch (optional, behind a flag, DEFAULT OFF)
- The v1 sequential pre-warm duplicates llama.cpp's own `MADV_WILLNEED` at load and has no evidence for dense models. Keep the flag and the A/B-or-delete rule; the only proven prefetch is MoE expert lookahead (stretch goal, needs the eval callback). Do not build prefetch before M3.
- If built: separate thread maps the same model file read-only and calls `madvise(MADV_WILLNEED)` (or `readahead`) on byte ranges. Do not rely on `MADV_DONTNEED` to evict llama's pages unless you have llama's own mapping addresses. Default is to let the kernel evict.

### 6.7 Telemetry
- 500 ms loop producing a snapshot: `mem_total/available`, process RSS and its split (`RssAnon`, `RssFile` from `/proc/self/status`), model file size, `majflt`/`minflt` deltas from `/proc/self/stat`, `read_bytes` delta from `/proc/self/io` (the flash MB/s gauge), process CPU % (utime+stime deltas), current decode tok/s. **Verify `/proc/self/io` readability on the device in M3 (unverified).**
- **Alert threshold: sustained >~1,000 major faults per token = "streaming from flash" — surface it in the HUD, not just raw numbers.**
- Do not read global `/proc/stat` or `/sys/class/thermal` (often blocked). Temperature and thermal headroom come from Kotlin (`BatteryManager`, `PowerManager`) and are merged in the UI layer.

### 6.8 Performance defaults — set at build time, not later

These are cheap settings and flags, not rework. Apply them in M1/M2; do not defer them to M5.
- **Threads:** `n_threads` = performance-core count from topology (§6.3), capped at 4 on the 4-perf-core test device. Never hardcode 6. Re-derive if topology changes (cores hotplug offline).
- **KV cache:** default KV type Q8_0 (halves KV vs fp16; factor 0.53125). `flash_attn` ON whenever KV is quantized (llama.cpp hard-errors at load otherwise).
- **Native build:** Release `-O3` even in debug Gradle builds (§4), fp16 enabled, NEON + dotprod. Debug `-O0` native code was measured 37× slower.
- **Prefetch:** default OFF (§6.6). Do not pre-warm dense models.
- **What NOT to chase:** rewriting the engine in C instead of C++ gives no speed (same compiler, same machine code for the same operations; llama.cpp is already near-optimal with hand-written NEON kernels). The speed levers are the five items above plus keeping weights resident — not the language.

## 7. JNI surface (JSON in and out)

Class `com.universalllm.app.Native`, loaded with `System.loadLibrary("universal_llm")`. All calls except `telemetry()` and `cancel()` are blocking, so call them from `Dispatchers.Default`.

```
parseGgufPrefix(bytes: ByteArray, fileSize: Long): String   // {ok, info} | {needMore, atLeast} | {error}
inspectLocal(path: String): String                           // GgufInfo JSON
profileDevice(modelsDir: String, force: Boolean): String     // DeviceProfile JSON
plan(infoJson: String, deviceJson: String, guardJson: String): String   // Plan JSON
loadModel(path: String, configJson: String): String          // {ok, loadMs, ctx} | {error}
generate(messagesJson: String, paramsJson: String, sink: TokenSink): String  // stats JSON
cancel()
eject(): String                                              // {ok, ms}
telemetry(): String                                          // Snapshot JSON (cheap, non-blocking)
interface TokenSink { fun onToken(piece: String); fun onDone(statsJson: String); fun onError(msg: String) }
```

Version the JSON with a `"v": 1` field. Document every schema in `core-native/SCHEMAS.md`. (In route B, `parseGgufPrefix`, `inspectLocal`, `profileDevice`, `plan` and `telemetry` are implemented in Kotlin; only `loadModel`, `generate`, `cancel` and `eject` cross JNI.)

## 8. Android app

**Manifest/permissions:** `INTERNET`, `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_SPECIAL_USE` (Android 14+, with the required `<property android:name="android.app.PROPERTY_SPECIAL_USE_FGS_SUBTYPE" ...>` explaining on-device inference), `POST_NOTIFICATIONS`. No `MANAGE_EXTERNAL_STORAGE` by default.

**InferenceService:** a foreground service owning the engine lifetime (model stays loaded while the service lives).

**Memory watchdog (CORRECTED — the spec's trigger is dead).** Do NOT use `ComponentCallbacks2.onTrimMemory` with `TRIM_MEMORY_RUNNING_CRITICAL`: **no `TRIM_MEMORY_RUNNING_*` levels have been delivered to apps since Android 14, and the level is deprecated in API 35.** Instead: poll `ActivityManager.getMemoryInfo()` on a timer (e.g. every 2 s while a model is loaded) and auto-eject when available memory falls below the guardrail threshold; also implement `onLowMemory()` and handle `TRIM_MEMORY_COMPLETE`. Notify the user on auto-eject. Notification has an Eject action.

**Tabs (Compose, Material 3) — LM Studio layout, adapted to phone.** Reference: the LM Studio screenshots Ayaan shared (Explore / Library / Loaded Instances / Local Model Defaults). On a phone the left sidebar becomes a bottom navigation bar; on tablets/landscape use a left NavigationRail like LM Studio. Bottom nav holds the 5 main tabs; Local Model Defaults is reached from the top-bar gear icon on any screen.
1. **Chat:** streaming messages, live tok/s, stop button, model picker showing the loaded instance, conversation list persisted as JSON files, system prompt and sampling settings sheet.
2. **Explore:** Hugging Face search **inside the app only** (search box, "Search Hugging Face and staff picks"), Staff picks list + Recommended sort, model rows (name, one-line description, downloads, stars, Staff Pick badge, updated date), detail panel for the selected model: Download Options (GGUF file, quant tag, size, Recommended badge, fit badge), Details (parameters, architecture, formats, capabilities), README, Download button (resumable, SHA-256 verified). Optional HF token field in settings for gated repos.
3. **Library:** "My Models" — every model downloaded earlier, with models directory path, filter box, and rows (name, size, quant tag, format, last used). Tap to load, long-press/delete to remove.
4. **Loaded Instances:** loaded model card (name, "This device", size, format, quant, context length, status Loaded), **Eject button**, and a REQUEST / STATUS / TOKENS table ("No active predictions" when idle).
5. **Local Model Defaults** (gear icon): Minimum AutoFit context length slider (512–32768), Model loading guardrails radio (Off (Not Recommended) / Relaxed / Balanced (default) / Strict / Custom with user GB limit), KV type selector, thread count, sampling defaults, HF token field.
6. **Task Manager:** CPU name + CPU temperature + thermal status, system RAM bar (OS+apps / model / free), model resident vs mapped memory, flash I/O gauge (MB/s, page faults/s), process CPU %, battery temperature, decode tok/s. Updates every 500 ms.

**Networking (Kotlin/OkHttp):**
- Search: `GET https://huggingface.co/api/models?search={q}&filter=gguf&sort=downloads&direction=-1&limit=20`
- Files with sizes and hashes: `GET https://huggingface.co/api/models/{id}/tree/main` (LFS entries include `size` and `lfs.oid` = SHA-256).
- File URL: `https://huggingface.co/{id}/resolve/main/{path}`; the server supports `Range`.
- **Header peek:** request `Range: bytes=0-1048575`; feed bytes to the GGUF parser; if `needMore`, request up to `atLeast` (cap at 64 MB, then fail with "header too large"). Cache results by repo+file+etag.
- **Download:** to `<models dir>/<name>.gguf.part` with `Range` resume, then verify SHA-256 against the LFS oid, then atomically rename. Use a coroutine in the foreground service with a progress notification. Handle shard sets sequentially.

## 9. Storage layout and model import

- **Internal (default for downloads):** `context.filesDir/models/`. Normally the fastest for mmap.
- **External app-specific (dev convenience):** `getExternalFilesDir("models")`, so `adb push` works.
- **CORRECTION:** the claim "external app-specific dir is typically slower under mmap (FUSE)" is **wrong for `getExternalFilesDir()`** — AOSP bypasses FUSE for `Android/data`. The M2 benchmark must be three-way (internal vs external-app-dir vs microSD/shared) and should expect parity between the first two. The real slow paths are shared storage and microSD (~100 MB/s).
- **Planner rule:** refuse or warn loudly for models on removable storage (microSD ~100 MB/s).
- **Import from anywhere:** a Storage Access Framework picker copies the chosen `.gguf` into internal storage (with progress). Zero-copy mapping from SAF or the shared Downloads folder is not required.

## 10. Debug smoke-test hook (lets the agent verify without UI)

A debug-only exported `BroadcastReceiver` handles:

```
adb shell am broadcast -a com.universalllm.app.SMOKE \
  --es model "/path/to/model.gguf" --es prompt "Say hello in five words."
```

It runs inspect → plan → load → generate (32 tokens) → telemetry → eject, logging every step with tag `ULLM`. Verify with `adb logcat -s ULLM`.

## 11. Spike S0 — DO THIS FIRST, before M1 (2–4 hours, $0, no code)

This is the cheapest possible test of the riskiest claim on the actual test phone. **M1 does not start until S0 passes or fails with a recorded reason.**

1. Install Termux from F-Droid on the M35; `pkg install llama-cpp`. **Record `MemTotal` from `/proc/meminfo` first** (6 GB vs 8 GB variant — unknown, and it changes every planner budget).
2. Control run: Qwen2.5-0.5B Q4_K_M, `-c 512 -n 32`. Record tok/s and RSS.
3. The real test: Qwen2.5-7B Q4_K_M (~4.1 GB — larger than the M35's free RAM), `llama-cli -hf … -c 512 -n 32`. Record tok/s, RSS vs file size, and major faults. **Pass = loads, generates ≥32 tokens, RSS ≪ file size.** Also run a `--no-mmap` negative control (expect a kill — it proves the mmap is doing the work).
4. **If it passes:** next try llama.cpp's own `llama.android` example before committing to any core route. **If it fails** (won't generate, RSS explodes, killed): re-scope to sub-2B-only and still proceed — the sub-2B product is proven feasible regardless.
5. Record everything in `HANDOFF.md` (MemTotal, tok/s, RSS, faults, pass/fail).

## 12. Milestones (give to the agent one at a time)

### M1: Workspace and build chain
**Prompt:** Create the repo layout in §3. Pin the llama.cpp commit, NDK, AGP, Gradle and Kotlin versions in `VERSIONS.md`. Build llama.cpp for arm64-v8a via CMake, wire the thin JNI wrapper (`version()` first), and produce a minimal app that loads the library and calls it. Record the first clean native wall time and `MemTotal`.
**Accept:** host JVM unit tests pass; the native library builds for arm64-v8a in Release; `./gradlew assembleDebug` yields an APK; installed app logs the engine version via `logcat`; the `.so` is 16 KB-page aligned (`llvm-readelf` + `zipalign -c -P 16`); the release-native check passes (native tok/s on device, `.so` size, `build.ninja` optimisation flags show `-O3`).

### M2: GGUF inspector, engine, eject
**Prompt:** Implement §6.1, §6.2 and §6.5 (load, chat, sampling, streaming, cancel, eject) and the SMOKE receiver (§10). Implement the header parser and `inspectLocal`.
**Accept:** parser unit tests on truncated fixtures return `NeedMore` with a growing `at_least` and then `Ok`; tensor sizes sum to the file size minus `data_start`; the SMOKE run generates text on the phone; load → eject × 10 shows no RSS growth **with the allocator purge**; eject time is measured and logged; storage-location benchmark recorded (three-way: internal vs external-app-dir vs microSD/shared); sustained tok/s (not burst) recorded — thermal throttling cuts sustained tok/s 15–40% within 1–2 min.

### M3: Profiler, planner, guardrails, telemetry
**Prompt:** Implement §6.3, §6.4, §6.7 and §7, plus `profileDevice`, `plan`, `telemetry`.
**Accept:** planner unit tests cover Dense, MoE and Lookup fixtures and each badge outcome (including the new "Loads but streams" badge); **the KV formula within ±15% test is extended to the total anonymous figure (KV + compute buffer from the load log)**; flash calibration repeats within ~25% across three runs; telemetry shows nonzero major-fault and read-byte deltas while a model larger than free RAM generates (if such a model is available; otherwise force a low guardrail and use the biggest local model); AutoFit blocks a load when `min_ctx` can't be met; `/proc/self/io` readability verified on device.

### M4: Android app
**Prompt:** Implement §8 and §9: the foreground service, the **polled `getMemoryInfo()` memory watchdog** (§8), the four Compose tabs, HF search, header peek, resumable download with SHA-256, and import via SAF.
**Accept:** on the phone: search a small GGUF repo, see badges, download, hash passes, load, chat with streaming, eject from the notification and from the UI; killing the network mid-download and resuming works; Task Manager updates every 500 ms; **low-memory behaviour is verified by driving available memory down (e.g. loading large apps) and confirming the watchdog ejects the model — do NOT test with `am send-trim-memory … RUNNING_CRITICAL`, which cannot trigger anything on Android 14+.**

### M5: Hardening
**Prompt:** Fix issues from `HANDOFF.md`, add a settings screen (HF token, sampling defaults, thread count, prefetch flag, calibration button), handle rotation and process death, and produce a signed release APK (§13).
**Accept:** 30-minute chat soak without crash; airplane-mode chat works after loading; release APK installs on a clean device; `zipalign -c -P 16` check passes on the release APK.

## 12B. Work split — UI track (friend) vs engine track (coding agent)

Ayaan is passing the UI task to a friend; the coding agent builds the engine. The two tracks run in parallel and meet at the contract in §7 plus the ViewModel interface below. Neither track waits for the other to start.

**Track U — UI (friend).** Owns: all 6 tabs in §8, navigation, dark theme, and the screens in `UI_BRIEF.md` (same folder). Builds against a `FakeEngine` / mock ViewModel first, using the mock data in `UI_BRIEF.md` — no engine dependency, so this track starts immediately. Must not write engine, JNI, native, networking, or file-I/O code; the UI only calls the interface below. Deliverable: a UI module that compiles and runs standalone with mock data.
**Track E — Engine (coding agent).** Owns: S0 spike (§11), native build + JNI, planner, profiler, GGUF inspector, HF networking, downloads, persistence, `InferenceService`, and the real ViewModel implementing the interface below. Deliverable: the engine + a `RealEngine` that satisfies the same interface, so integration is a one-line swap in the app's DI module.
**Integration point:** when Track E's ViewModel is ready, swap `FakeEngine` → `RealEngine` in one place. No screen rewrites.

**Shared contract (the only thing both tracks must agree on).** The UI consumes exactly this interface (Kotlin, in the app module):

```kotlin
interface Engine {
  fun searchModels(query: String): Flow<List<ModelSummary>>   // Explore tab
  fun modelDetail(repoId: String): Flow<ModelDetail>           // badges, quant options, README
  fun downloadModel(repoId: String, file: String): Flow<DownloadProgress> // resumable, SHA-256
  fun listLocalModels(): Flow<List<LocalModel>>                // Library tab
  fun deleteModel(path: String)
  fun loadModel(path: String, config: LoadConfig): Flow<LoadState> // Loaded Instances tab
  fun eject(): Flow<EjectResult>                               // Eject button
  fun generate(messages: List<ChatMessage>, params: SamplerParams): Flow<TokenEvent> // Chat tab
  fun cancelGeneration()
  fun telemetry(): Flow<TelemetrySnapshot>                     // Task Manager tab, 500 ms
  fun getDefaults(): Flow<ModelDefaults>                       // Local Model Defaults tab
  fun setDefaults(defaults: ModelDefaults)
}
data class ModelSummary(val repoId: String, val name: String, val description: String,
  val downloads: Long, val stars: Int, val updatedAgo: String, val staffPick: Boolean)
data class ModelDetail(val summary: ModelSummary, val files: List<GgufFile>,
  val parameters: String, val architecture: String, val formats: List<String>,
  val capabilities: List<String>, val readme: String)
data class GgufFile(val name: String, val quant: String, val sizeBytes: Long,
  val badge: Badge, val recommended: Boolean, val ramPinnedBytes: Long, val flashStreamedBytes: Long)
data class LocalModel(val name: String, val path: String, val sizeBytes: Long,
  val quant: String, val format: String, val lastUsedAgo: String)
data class TelemetrySnapshot(val cpuName: String, val cpuTempC: Float, val thermalStatus: String,
  val memTotalMb: Long, val memUsedByOsMb: Long, val memUsedByModelMb: Long, val memFreeMb: Long,
  val modelResidentMb: Long, val modelMappedMb: Long, val flashReadMBps: Float,
  val majorFaultsPerSec: Float, val processCpuPct: Float, val batteryTempC: Float, val tokPerSec: Float)
```

**Order of work.** Friend starts UI now (mock data). Coding agent starts with S0 (§11, 2–4 h), then M1. Neither track blocks the other. The full app (APK, §13) is assembled when both tracks land; M4 acceptance (§12) is the integration test.

## 13. Build, APK and install (yes — an APK file is made for transfer to the phone)

**Debug APK (development):**
```
cd android-app
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

**Release APK (the one you transfer to the phone):**
```
keytool -genkeypair -v -keystore release.jks -alias ullm -keyalg RSA -keysize 2048 -validity 10000
# add signingConfigs.release to app/build.gradle.kts (read passwords from local.properties, never commit them)
./gradlew assembleRelease
# output: app/build/outputs/apk/release/app-release.apk
```
Keep the keystore safe: updates over an installed copy must use the same key.

**Transfer without ADB:** copy `app-release.apk` to the phone (USB, or any file transfer), open it in a file manager, and allow "Install unknown apps" for that app. Play Protect may warn about a sideloaded app; that's expected. **Yes — the deliverable for the phone is this APK file.**

**Transfer with ADB:** `adb install -r app/build/outputs/apk/release/app-release.apk`.

**Getting models onto the phone:**
- In-app: Explore HF download, or the import button (SAF copy).
- ADB to the external app directory: `adb push model.gguf /sdcard/Android/data/com.universalllm.app/files/models/`
- ADB to internal storage on a debuggable build: `adb push model.gguf /data/local/tmp/ && adb shell run-as com.universalllm.app cp /data/local/tmp/model.gguf files/models/`

## 14. Test plan summary

- **Host unit tests:** GGUF parser (truncated, split, array-valued `head_count_kv`, huge vocab), classifier, planner math (including the corrected KV factors and the resident-fraction badge), badge table.
- **Device tests (via SMOKE):** load/generate/eject loop, memory-pressure behaviour (watchdog), flash calibration, storage-location benchmark (three-way).
- **Manual:** airplane-mode chat, download resume, rotation, background/foreground, low-battery thermal behaviour.

## 15. Known pitfalls (updated)

- Calibrating flash speed on a cached file reports fantasy numbers — evict from cache first.
- Multi-byte UTF-8 split across tokens garbles output if emitted raw — buffer bytes, emit only valid UTF-8.
- Declaring quantized V-cache without flash attention fails at context creation.
- Foreground service type is mandatory on Android 14+, or the service start throws.
- A C++ abort cannot be caught across JNI — validate shapes before calling into llama.cpp.
- Fixed temperature thresholds will permanently throttle inference; use thermal status.
- Gated HF repos return 401/403 without a token: show a clear message, not a generic error.
- Don't advertise a model family until a real GGUF of it has loaded on the phone.
- **Debug `-O0` native builds are 37× slower** — force Release native in debug Gradle builds.
- **Missing `+fp16` flag** — first Android build fails without it.
- **cargo-ndk auto-picking the newest NDK** (route A only) — pin the NDK version.
- **Weight repacking adds ~1.13 GB anonymous memory** — it must be in the planner's overhead, not ignored.
- **Allocator retention after unload (~1.2 GB)** — eject must purge the allocator, not just drop the model.
- **R8 stripping the JNI surface** — keep the JNI entry points.
- **Local-ref table overflow in streaming** (512 entries) — manage local refs in the token callback.
- **Log-callback panic risk in llama-cpp-2** (issue #1213, route A only) — watch it if the Rust core is ever built.

## 16. Effort estimate (for planning, not a promise)

Route B (this spec): ~150–250 h for the same user-visible app. Route A (Rust core): 300–510 h. These are estimates calibrated against comparable projects, not measurements. At 10–15 h/week, route B is roughly 3–5 months.

## 17. References

- `AGENT_SPEC.md` — original spec (superseded where it conflicts with this file).
- `REPORT.md` — feasibility evidence: claim-by-claim verification table (§8), prior-art comparison (§9), risk register (§10), spec changes (§11), research audit (§14). Read it before disputing any correction in this file.
- Upstream `llama.android` example (llama.cpp repo) — the starting point for the native layer.
- Android docs: foreground service types, `ActivityManager.getMemoryInfo()`, 16 KB page size, `FOREGROUND_SERVICE_SPECIAL_USE`.
