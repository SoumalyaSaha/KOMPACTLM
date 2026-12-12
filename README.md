# KOMPACTLM — universal offline LLM engine for Android

Runs GGUF models fully offline on an arm64 Android phone. Weights are `mmap`'d
read-only from the GGUF file and paged in by the kernel, so models larger than
RAM still load — they just stream from flash and run slowly. Models that don't
fit at all are refused **before** loading, with a planner explanation, rather
than crashing.

This repository contains my **engine track** (BUILD_SPEC §12B) plus Friend's
**six-screen Jetpack Compose UI**, merged against my actual `Engine` contract.
The original `FakeEngine` is **not** packaged; `RealEngine` is connected in
`MainActivity`. Construction is one `FriendUiOwner` + `FriendUi`, not a one-line
constructor swap replacing the rest. Remaining optional work: loaded-state
`Flow`, runtime permissions beyond `POST_NOTIFICATIONS`, `prefetch`, custom
guardrail, calibration buttons, staff picks, rotation/device verification.

## Status

| Milestone | State |
|---|---|
| S0 spike (device feasibility) | **PASS** |
| M1 workspace + native build + JNI | **DONE** — APK installs, llama 1.1.1, 16 KB aligned, `-O3`, NEON/DotProd/FP16 |
| M2 GGUF inspector, engine, eject, cancel | **DONE** — token-exact streaming, KV packing, `dropFileCache`, `mallopt`, RSS recovery |
| M3 planner + profiler + telemetry + smoke | **DONE** — Dense/SparseMoE/Lookup classifier, AutoFit, KV solver, badges, streaming detector; accuracy checks passed |
| M4 HF Explore + resumable downloads + library + persistence | **DONE** — search, repo detail, pre-download fit badges, header peek cache, shard sets, `.part` resume, SHA-256 vs `lfs.oid`, split-aware store, `HfClient` + token, `SMOKE_HF`; multi-shard tests |
| M5 public `Engine`, `RealEngine`, `InferenceService`, hardening, signed release | **DONE** — 30-min soak, airplane mode, notification EJECT, telemetry 500 ms, defaults persistence + sanitization, process-death safe, signed `app-release.apk`, `zipalign -c -P 16`, clean install |
| Friend Compose UI merged + RealEngine | **DONE** — Chat, Explore, Library, Loaded, Task Manager, Local Model Defaults; 8 UI contract tests; merged scratch + real app + release checks passed; `POST_NOTIFICATIONS` requested at appropriate time; on-device launch + rendered-tab check passed |

**186/186** host tests. Full evidence: [HANDOFF.md](HANDOFF.md); pins:
[VERSIONS.md](VERSIONS.md); shapes: `core-native/SCHEMAS.md`. Committed `M1`…`M5`
commits pushed to `origin/main`. Known limits are listed honestly in HANDOFF §9/§10
and VERSIONS §9; `BUILD_SPEC.md` remains authoritative; `AGENT_SPEC.md`,
`UI_BRIEF.md`, `REPORT.md` are not in this repo.

### Latest hardening (2026-12-12)

* **Library context window survives navigation.** The selection lives in the
  Activity-scoped `LibraryViewModel`, not in composable `rememberSaveable`.
  Dragging the slider selects **Custom** and follows the finger; the track is
  continuous and rounds to a **64-token** grid. Presets: 2k, 4k, 8k, 16k, 32k,
  plus AutoFit. The planner still caps Custom at the measured `autoFitCtx`.
* **Answers no longer stop at 512 tokens by default.** `maxTokens` now defaults
  to **2048** in `ModelDefaults`/`SamplerParams`, and the chat sampling sheet has
  an explicit **Max output tokens** control.
* **Output-limit stops are visible.** Native `generate` returns
  `hitOutputLimit` when decode ends because the cap was reached; it flows through
  JNI, `NativeEngine.GenStats`, `GenerationStats`, and `ChatViewModel`, which
  shows `Stopped at the N-token output limit. Raise Max output tokens in the
  chat settings.` EOS/cancel are not misreported as a cap.
* Verified with 186 host tests (`testDebugUnitTest`), `assembleDebug`,
  `assembleRelease`, `zipalign -c -P 16`, `apksigner`, and release `SMOKE_*` = 0.

**Not supported:** image generation (SD1.5/SDXL) and GPU offload on `main`.
The pinned llama.cpp text engine cannot run diffusion GGUFs, and `main` is built
with `GGML_VULKAN=OFF`, `n_gpu_layers=0`. A separate diffusion runtime or the
unmerged `experiment/vulkan-gpu` branch would be required; neither is claimed to
work. See HANDOFF 12 and 14.

## The contract (§12B)

```kotlin
interface Engine {
  fun searchModels(query: String): Flow<List<ModelSummary>>
  fun modelDetail(repoId: String): Flow<ModelDetail>
  fun downloadModel(repoId: String, file: String): Flow<DownloadProgress>
  fun listLocalModels(): Flow<List<LocalModel>>
  fun deleteModel(path: String)
  fun loadModel(path: String, config: LoadConfig): Flow<LoadState>
  fun eject(): Flow<EjectResult>
  fun generate(messages: List<ChatMessage>, params: SamplerParams): Flow<TokenEvent>
  fun cancelGeneration()
  fun telemetry(): Flow<TelemetrySnapshot>   // 500 ms
  fun getDefaults(): Flow<ModelDefaults>
  fun setDefaults(defaults: ModelDefaults)
}
```

```kotlin
val engine: Engine = RealEngine(context)
```

* Nothing throws at the UI; failures are `LoadState.Failed`, `TokenEvent.Error`,
  `DownloadProgress(Failed)`. Terminal events then completion.
* `loadModel` picks AutoFit ctx when `nCtx == null`, kv `q8_0`, Balanced,
  perf-core threads; refuses when `plan.canLoad == false` or
  `nCtx > autoFitCtx`, with `explanation`. One model at a time; `eject` frees
  ctx → model → backend; `mlock` is not used; mmap, not copies.
* `generate` renders the model's chat template; emits `Token`s (valid UTF-8;
  chunk boundaries aren't word boundaries) then exactly one `Done`/`Error`;
  `cancelled` flag; `cancelGeneration` safe any time.
* `GgufFile.badge` is `null` until the header is peeked; recommended quant
  order Q4_K_M → IQ4_XS → Q4_K_S → Q5_K_M → Q3_K_M → Q8_0 → Q6_K → F16.
* `ModelDefaults` persists sanitized; `hfToken` sent as `Authorization: Bearer`
  only; never logged.
* `TelemetrySnapshot` fields per §12B; unavailable OEM data reads 0/"Unknown".

### `InferenceService`

`specialUse` foreground service started on load, stopped on eject; ongoing
notification with **Eject**; no wake-lock; polled `getMemoryInfo()` watchdog
ejects below 320 MiB available or `lowMemory`; `onLowMemory` / `onTrimMemory`;
optional `POST_NOTIFICATIONS`. Model, defaults and partial downloads are
persisted; process death leaves nothing loaded but reloads cleanly; resumable
`.part` downloads + rebuildable library; no in-flight checkpoint.

## Layout

```
core-native/            llama.cpp (pinned submodule v1.1.1) + thin JNI
  jni/                  universal_llm.cpp — load/generate/cancel/eject + probes
  SCHEMAS.md            JSON payload contracts + §12B contract docs
android-app/
  app/src/main/java/com/universalllm/app/
    FriendUi.kt       FriendUiOwner + six-tab Compose shell + app top bar
    AppSession.kt     UI-only session; loaded model + last request
    AppViewModelFactory.kt
    UiContractMapping.kt  Sampler / LoadConfig / system-prompt mapping
    ui/               Chat, Explore, Library, Loaded, Defaults, Task Manager + CompanyLogo
    viewmodel/        six ViewModels
    theme/            UniversalLlmTheme
    engine/
      contract/         Engine + §12B shapes
      RealEngine.kt
      ContextCompressor.kt   Automatic lossy hierarchical context compaction
      LoadedModel.kt
      NativeEngine.kt   JNI wrapper
      Utf8Accumulator.kt
      Engine.kt         `EngineFacade` JSON facade + JsonValue (object renamed at M4)
      gguf/             incremental GGUF parser + classifier + shards
      planner/          Planner, KV solver, Guardrail, FitBadge
      profiler/         /proc + statvfs + flash/RAM bench + cache + CPU topology
      telemetry/        /proc/self snapshot + streaming detector
      hf/               HfClient, RemoteModels, parsing, peek cache
      download/         ModelDownloader (sequential shards, Range resume, SHA-256)
      store/            LocalModelStore (split-aware + lastUsed)
      util/             Text + DefaultsCodec
    service/            InferenceService
    MainActivity.kt
  app/src/debug/        SmokeTestReceiver harness (debug-only; not in release)
docs/                   evidence (m5-soak-logcat.txt)
```

### Engine JSON schemas

Native schemas `version`, `loadModel`, `generate`, `cancel`, `eject`,
`dropFileCache`, `benchFileRead`, `benchRamBandwidth`; Kotlin `parseGgufPrefix`,
`inspectLocal`, `profileDevice`, `plan`, `telemetry`. Every JSON return carries
`"v":1`; errors are `{"v":1,"ok":false,"error":...}`; nothing throws or aborts
across JNI.

## Build

```powershell
$env:JAVA_HOME = 'D:\Android\jdk17'
$env:ANDROID_HOME = 'D:\Android\sdk'
cd android-app
.\gradlew.bat testDebugUnitTest
.\gradlew.bat assembleDebug
adb install -r app\build\outputs\apk\debug\app-debug.apk
adb logcat -s ULLM ULLM-native
```

```powershell
# Debug smoke harness (no UI needed). Always `adb shell am start -n com.universalllm.app/.MainActivity`
# first; prefer explicit `-n com.universalllm.app/.SmokeTestReceiver`.
adb shell "am broadcast -n com.universalllm.app/.SmokeTestReceiver -a com.universalllm.app.SMOKE_ENGINE --es model /data/user/0/com.universalllm.app/files/models/x.gguf --es prompt 'Say hi' --ei maxTokens 32 --ei soakSeconds 0"
# SMOKE, SMOKE_CYCLE, SMOKE_SUSTAIN, SMOKE_LOAD, SMOKE_CANCEL, SMOKE_PROFILE,
# SMOKE_PLAN, SMOKE_HF, SMOKE_ENGINE, SMOKE_EJECT, SMOKE_TELEMETRY
```

### Release

```powershell
.\gradlew.bat assembleRelease
& "$env:ANDROID_HOME\build-tools\36.0.0\zipalign.exe" -c -P 16 4 app\build\outputs\apk\release\app-release.apk
& "$env:ANDROID_HOME\build-tools\36.0.0\apksigner.bat" verify app\build\outputs\apk\release\app-release.apk
```

Optional `android-app/keystore.properties` (gitignored):

```properties
storeFile=../release.keystore      # relative to android-app/; absolute ok
storePassword=...
keyAlias=...
keyPassword=...
```

Without it `assembleRelease` still builds, unsigned. `*.keystore`, `*.jks`,
`keystore.properties` are gitignored; verification keystores are machine-local,
not app-store keys. Release has no smoke receivers, no SMOKE actions; no 16 KB
alignment violations; NDK 29; `useLegacyPackaging=false`.

Pinned: AGP 8.13.2, Gradle 8.14.3, Kotlin 2.2.20, JDK 17, NDK 29.0.14206865,
CMake 3.22.1, llama.cpp v1.1.1 `1579b02545274244eb159d204218d8dfab37baf0`,
OkHttp 4.12.0, kotlinx-coroutines 1.10.2, buildTools 36.0.0, compileSdk 36,
minSdk 28, targetSdk 36, arm64-v8a only. `.so` uses static `c++_static`;
`mmap`, no hard `mlock`, no JNI `abort`; `-O3`, symbol-stripped.

## Models

Downloads go to `filesDir/models`, verified SHA-256, `.part` + `Range` resume,
split GGUF shards downloaded sequentially; HF `lfs.oid` is the content hash;
gated repos need `hfToken`. Local GGUF can also be `adb push`ed (debug
`run-as`) or imported; `LocalModelStore` discovers any `*.gguf`. Nothing is
bundled; no model support is invented. Recommended quant Q4_K_M when a repo
offers it. External app dir remains for dev/import. The app sets
`android:allowBackup="false"`, so **uninstalling KOMPACTLM deletes downloaded
models** (internal `filesDir/models` and app-specific external storage); there is
no cloud copy and no model export. Re-download after reinstall.

## Test device baseline

realme 14 Pro Lite 5G (RMX3990) · Snapdragon 7s Gen 2 (SM7435) · 8 GB
(`MemTotal` 7,591,252 kB) · Android 16 · 4 KB pages · NEON + DotProd + fp16,
no i8mm. One-line deviation from spec's Galaxy M35. SmolLM2-135M Q2_K used for
smoke + soak. M5 checks passed 2026-12-11.
