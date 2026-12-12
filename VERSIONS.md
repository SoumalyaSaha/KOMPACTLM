# VERSIONS.md — pinned toolchain, device baseline, route decision

Created: 2026-12-11. **Do not bump any pin mid-project** (BUILD_SPEC §4).

---

## 1. Route decision (recorded before M1, per BUILD_SPEC §1)

**Route B: Kotlin + JNI straight to llama.cpp.** Chosen. Reasons recorded:

- The feasibility research found Route B is the path every comparable solo project took; it
  roughly halves the project (~150–250 h vs 300–510 h).
- It avoids the "native-debug wall" (first SIGSEGV/tombstone with no readable error), the
  highest abandonment risk for a solo developer without prior Rust/JNI/NDK experience.
- All differentiators (planner, AutoFit, guardrails, HUD) live in Kotlin either way, so the
  route choice does not touch them.
- Route A (Rust core via `llama-cpp-2`) is explicitly **deferred** and not started.

Consequences accepted: the native layer is llama.cpp's own C API behind a thin JNI wrapper,
starting from upstream's `llama.android` example. `parseGgufPrefix`, `inspectLocal`,
`profileDevice`, `plan`, `telemetry` are implemented in Kotlin; only `version`, `loadModel`,
`generate`, `cancel`, `eject`, `dropFileCache` (M2) and `benchFileRead`/`benchRamBandwidth`
(M3) cross JNI (§7).

---

## 2. Test device baseline (recorded from the device, not from marketing copy)

Per §5 rule 10 and §11 step 1.

| Field | Value | How obtained |
|---|---|---|
| Model | realme 14 Pro Lite 5G (`RMX3990`, build `RMX3990IN`) | `getprop ro.product.model` |
| Android | **16** (`ro.build.version.sdk = 36`) | `getprop` |
| ABI | `arm64-v8a` | `getprop ro.product.cpu.abi` |
| SoC | Qualcomm **SM7435** → Snapdragon 7s Gen 2, platform `parrot` | `ro.soc.model`, `ro.board.platform` |
| Cores | 8 online (`0-7`), 2 cpufreq policies: `policy0` = cpu0-3, `policy4` = cpu4-7 | `/sys/devices/system/cpu` |
| Max freq | policy0 **1,958,400 kHz**, policy4 **2,400,000 kHz**; min 691,200 kHz; governor `walt` | `scaling_max_freq` / `scaling_min_freq` |
| CPU ISA | `fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp` | `/proc/cpuinfo` |
| **SIMD verdict** | **NEON + DotProd (`asimddp`) + fp16 (`fphp`/`asimdhp`). No i8mm, no bf16, no SME.** Backend is NEON/dotprod/fp16, exactly as §4 assumes. | |
| **MemTotal** | **7,591,252 kB = 7.24 GiB** → the **8 GB** variant, confirmed | `/proc/meminfo` |
| MemAvailable (idle-ish, realme UI with apps open) | **2.67–2.97 GB** | `/proc/meminfo` |
| SwapTotal | **5,767,164 kB (5.5 GiB)**, ZRAM in use (757 MB physical for 2.28 GB swapped) | `/proc/meminfo`, `dumpsys meminfo` |
| Storage | `/data` 102 GB total, **21 GB free** (80 % used) | `df -h` |
| Page size | **4096 (4 KB)**, kernel `5.10.246-android12-9` | `getconf PAGE_SIZE`, `uname -a` |

### Device facts that change the spec's assumptions

1. **Test phone is not the Samsung Galaxy M35 5G** named in §4/§11. This realme 14 Pro Lite
   (8 GB) is the device. Recorded as a deliberate deviation; all §6.4 reference-table numbers
   shift to the "8 GB phone" column, and MemAvailable here (2.7–3.0 GB) is at the *low* end of
   that column because realme UI keeps more resident.
2. **The §4 "Exynos 1380 / Cortex-A78-A55" CPU note is device-specific and is superseded.** The
   *conclusion* still holds here: no i8mm/SME, DotProd fallback, NEON+fp16 backend.
3. **`cpuinfo_max_freq` does not exist on this device** (only `scaling_max_freq`). §6.3's
   "read `cpuinfo_max_freq`" must therefore have a fallback; without it the perf-core detector
   silently returns zero cores. This is the spec's own warning made concrete.
4. **`nproc` (shell) = 6 while sysfs shows 8 online cores** → the shell runs under a restricted
   cpuset/affinity mask. Thread derivation must use `sched_getaffinity` for the *app* process,
   not `nproc` of a shell, and must re-derive if it changes.
5. **5.5 GB of ZRAM/swap is present.** This does not change mmap page-cache behaviour, but it
   *does* weaken the `--no-mmap` negative control: anon allocation may be compressed instead of
   OOM-killed. Interpret that control accordingly (recorded in HANDOFF.md).

---

## 3. Toolchain pins

| Component | Pin | Status |
|---|---|---|
| JDK | **17** (Temurin) — Gradle/AGP run on it; system also has JDK 21 for other work | to install |
| Android SDK platform | `platforms;android-36` (compileSdk 36) | **installed** (`D:\Android\sdk`) |
| Build tools | `build-tools;36.0.0` | **installed** |
| **NDK** | **29.0.14206865** (§4 allows 27.2.12479018 or 29.0.14206865; 29 chosen because it aligns 16 KB LOAD segments by default) | **installed** |
| CMake (SDK) | `cmake;3.22.1` | **installed** |
| Ninja | bundled with the SDK CMake package | **installed** |
| platform-tools | 37.0.3 | **installed** |
| AGP | **8.13.2** (last stable 8.x; deliberately not 9.x) | pinned in `android-app/build.gradle.kts` |
| Gradle | **8.14.3** (wrapper) | pinned in `gradle/wrapper/gradle-wrapper.properties` |
| Kotlin | **2.2.20** | pinned in `android-app/build.gradle.kts` |
| JDK | **17.0.21.1** (Temurin, `D:\Android\jdk17`) | pinned via `JAVA_HOME` |
| **llama.cpp commit** | **`1579b02545274244eb159d204218d8dfab37baf0` (tag `v1.1.1`)** | git submodule at `core-native/llama.cpp` |
| CMake used by Gradle | 3.22.1 (`externalNativeBuild.cmake.version`) | pinned in `app/build.gradle.kts` |
| `abiFilters` | `arm64-v8a` only | M1 |
| min/target SDK | `minSdk 28`, `targetSdk 36` | M1 |
| C++ runtime | `c++_static` (§4) | M1 |
| Native release flags | `-O3` even in debug Gradle builds, `+fp16` enabled (§4) | M1 |

---

## 4. S0 spike environment (throwaway, not the app)

| Component | Version | Notes |
|---|---|---|
| Termux | 0.118.3 (F-Droid, versionCode 1002) | installed via `adb install`; Play Store build not used |
| `llama-cpp` package | **1.1.1-2** (aarch64, Termux repo) | `pkg upgrade` was required first: the bootstrap's libc++ was too old and `llama-cli` failed with `cannot locate symbol _ZNSt6__ndk113__hash_memoryEPKvm` |
| Control model | Qwen2.5-0.5B-Instruct Q4_K_M, 491,400,032 B | sha256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| Large model | Qwen2.5-7B-Instruct Q4_K_M, 2 shards, 4,683,073,632 B total | sha256 shard1 `dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db`, shard2 `539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a` |

HF `lfs.oid` from the tree API matches those sha256 values; the HTTP `ETag` header does **not**
(e.g. shard 1 ETag `3f05ffd1…`). See HANDOFF §1.8 — the download verifier must use `lfs.oid`.

> The Termux `llama-cpp` build is **not** the pinned upstream commit that M1 will use. S0 only
> needs a working llama.cpp on the phone; the M1 pin is recorded separately in §3.

**Known quirk:** in this Termux package, `llama-cli` produces **no stdout/stderr output** when
run non-interactively (with or without `stdbuf`), although `--version`/`-h` and `llama-bench`
and `llama-server` all print normally. S0 therefore measures generation through `llama-server`
+ `POST /completion`, which also gives a stable PID for RSS/fault sampling.

---

## 5. M1 build facts (recorded, not aspirational)

| Item | Value |
|---|---|
| llama.cpp submodule | `core-native/llama.cpp` @ `1579b02545274244eb159d204218d8dfab37baf0` (tag `v1.1.1`) |
| Native flags (debug build) | `-O3 -g -DNDEBUG`, `-march=armv8.2-a+dotprod+fp16`, `-Wl,-z,max-page-size=16384` |
| C++ runtime | static — `NEEDED` = `libm.so`, `libdl.so`, `libc.so` only |
| `.so` size | 56.14 MiB unstripped · **6,930,016 B** packaged |
| `.so` LOAD alignment | `0x4000` on all three segments |
| Debug APK | 9,406,485 B |
| First cold build | 2 m 35 s |
| Clean build, cache warm | 49.5 s |
| Runtime version string | `{"v":1,"llama":"1.1.1","system":"CPU : NEON = 1 | ARM_FMA = 1 | FP16_VA = 1 | DOTPROD = 1 | LLAMAFILE = 1 | REPACK = 1 | "}` |

`REPACK = 1` matches the S0 binary's behaviour (weight repacking compiled in), so the S0 anon-memory
figures remain representative of the app build. `LLAMA_BUILD_IS_DEV=OFF` keeps the version string
equal to the pinned tag.

**Toolchain trap found:** AGP 8.13.2's default build-tools is **35.0.0**, and it silently installed
and used that during the first build even though 36.0.0 was already present. `buildToolsVersion`
is now pinned to `36.0.0` explicitly. This is the §4 "don't let the build auto-pick" rule applied
to build-tools, not just NDK.

---

## 6. M2 engine facts and deviations

Measured on the test device with Qwen2.5-0.5B-Instruct Q4_K_M (491,400,032 B). Full evidence in
HANDOFF §5.

| Item | Value |
|---|---|
| llama.cpp API used | non-deprecated v1.1.1 path: `llama_batch_ext_init` / `llama_batch_ext_add_token` / `llama_batch_ext_set_pos` / `llama_batch_ext_set_output_logits` / `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)` |
| KV cache | `GGML_TYPE_Q8_0` K and V, `LLAMA_FLASH_ATTN_TYPE_AUTO`; automatic f16/f16 fallback if context creation fails |
| Load mode | `LLAMA_LOAD_MODE_MMAP`, `mlock` off by default (§6.5) |
| Context hygiene | `n_ubatch = min(n_batch, 512)`, `n_seq_max = 1` |
| Streaming unit | raw UTF-8 **bytes** across JNI, assembled in Kotlin (`Utf8Accumulator`) |
| Host tests | **30** (parser 12, classifier 10, UTF-8 accumulator 8), all green |
| Load (warm page cache) | 657–735 ms (nCtx 256) · 599 ms (nCtx 512) |
| Load (cold, after `POSIX_FADV_DONTNEED`) | 983–1199 ms |
| Load (first ever, all pages cold) | 3170 ms |
| Eject | **73–81 ms**, idempotent, RSS back to ~184.9 MB |
| 10× load/eject | RSS growth **168 kB** over 10 cycles, non-monotonic |
| Burst tok/s | 36.0 (15-token prompt, nCtx 512) |
| **Sustained tok/s** | **19.5 mean over 2.5 min**; 5 s windows 14.7–24.1, no collapse |
| Cancel | observed within one token; prefill interruptible via `llama_set_abort_callback` |

### M2 deviations (deliberate, documented in HANDOFF §5.8)

1. **Token bytes cross JNI, not strings.** Public `TokenSink.onToken(String)` is fed by
   `Utf8Accumulator` in Kotlin so mid-character splits are covered by unit tests.
2. **`dropFileCache(path)` added to the JNI surface.** `posix_fadvise(POSIX_FADV_DONTNEED)`,
   best-effort, never throws. Needed because the phone cannot `drop_caches` (no root) and
   because `android.system.Os.posix_fadvise` is hidden SDK API.
3. **`ignoreEos` + `windowTokPerSec`.** Benchmark-only request/response fields for sustained
   throughput; not used by the UI path.
4. **`nCtx` default is 4096** in the native contract and the Kotlin wrapper (the earlier draft
   used 2048). Callers still pass an explicit value from the planner in M3.
5. **Android freezes cached apps**, so device benchmarks must run with the app foreground or
   `use_freezer=false`; recorded because it will affect service-only testing in M5.

---

## 7. M3 planner / profiler / telemetry facts and deviations

Measured on the test device (Qwen2.5-0.5B-Instruct Q4_K_M, 491,400,032 B). Full run logs in
HANDOFF §6.

### 7.1 Calibration against llama.cpp's own load log

| Quantity | Planner | llama.cpp (`ULLM-native`) | Error |
|---|---|---|---|
| KV @ 4096, Q8_0 | 26,738,688 B (25.50 MiB) | `llama_kv_cache: size = 25.50 MiB` (K 12.75 + V 12.75) | 0.00 % |
| Compute buffer @ ubatch 256 | 161,480,704 B (154.01 MiB) | `CPU compute buffer size is 154.7598 MiB` | −0.48 % |
| Compute buffer @ ubatch 512 | 322,961,408 B (308.0 MiB) | — (§6.4 anchor 317 MiB) | −2.8 % |
| Decode tok/s | 26.87 (estimated) | 24.85 measured | −8 % |

`ACTIVATION_UBATCH_FACTOR` was corrected **2.0 → 1.14**, back-solved from the measurement
above. The f32 logits term (`vocab × ubatch × 4`) dominates; the old factor doubled the whole
buffer and would have refused models that fit. A host test now asserts ≤5 % error against
154.7598 MiB.

### 7.2 Device profiler

| Item | Value |
|---|---|
| Flash sequential / random | **991–1,032 / 1,021 MB/s** (`O_DIRECT`, equal-volume random) |
| RAM copy | **13,046 MB/s** (the first, dead-code-eliminated version reported 1.03e10) |
| Perf cores | 4 of 8 online (2.4 GHz policy) |
| Page size | 4096 B from `/proc/self/auxv` `AT_PAGESZ` |
| Profile cost | 541 ms (both benchmarks), ~15 ms cached |
| Bench cache | `<modelsDir>/.ullm-bench.json`, atomic, corrupt-safe, 7-day TTL |

New JNI entries in M3: `benchFileRead` (`O_DIRECT` with buffered + `fadvise` fallback) and
`benchRamBandwidth`. Both return `{"v":1,"ok":…}` and never throw. The RAM benchmark returns a
`checksum` so a compiler that removes the `memcpy` makes the regression visible; it must be
native because a 256 MB `ByteArray` pair exceeds ART's 384 MB heap.

### 7.3 Deviations (deliberate)

1. **`overheadBytes` excludes KV.** §6.4's "overhead includes KV" and its AutoFit division by
   `kv_per_token` cannot both hold; subtracting KV twice would refuse loadable models. Overhead
   is compute buffer + 200 MB app, KV is explicit everywhere. Both are in the plan JSON.
2. **Resident cliff before full fit.** A file >60 % of `MemAvailable` is `LoadsButStreams` even
   under the Off guardrail — the S0 62 %-resident → 0.2 tok/s result turned into a rule.
3. **Sliding-window KV budgeted at full context** (per-layer window pattern not parsed yet);
   over-reserving is the safe direction, and a warning reports it.
4. **`head_count_kv` absent → `head_count`** (llama.cpp MHA default); otherwise KV collapses
   to zero.
5. **Page size from `/proc/self/auxv`,** because `Os.sysconf` is hidden SDK API (same reason
   `posix_fadvise` lives in JNI).
6. **Planner ubatch default 512 (spec); the validation harness loads at 256.** Both numbers are
   logged so the difference cannot hide.
7. **Telemetry alert not shown firing live on this phone.** At 2.4 GB available a 4.68 GB 7B is
   `TooLarge` (resident fraction 1.92), so only an experiment-mode override would load it. S0's
   5.54 M major faults over a few dozen tokens is O(10^5)/token, two orders past the 1,000
   threshold; the threshold comparison itself is host-tested.
---

## 8. M4 pins and evidence (HF networking, downloads, library)

| Component | Pin | Where |
|---|---|---|
| OkHttp | **4.12.0** | `android-app/app/build.gradle.kts` (`implementation`) |
| OkHttp MockWebServer | **4.12.0** | `testImplementation` (host tests only) |
| kotlinx-coroutines | **1.10.2** | `implementation` |
| kotlinx-coroutines-test | **1.10.2** | `testImplementation` |
| Compile/link impact | OkHttp 4.12 needs API 21+; `Files.move(ATOMIC_MOVE)` needs API 26+; `minSdk 28` already covers both | no bump |

**HF identity rule, re-verified for M4:** the `resolve/main` ETag is not the content hash. The
tree API's `lfs.oid` is. Downloads verify SHA-256 against `lfs.oid` before the atomic rename;
files without `lfs.oid` are marked unverified rather than trusted.

**End-to-end on the test phone** (debug build, internal `filesDir/models`), 2026-12-11:

| Step | Result |
|---|---|
| Search `smollm2` (limit 5) | 5 rows in ~0.7 s; 169,095 / 24 stars on the chosen repo |
| Detail, 24 GGUF files, 6 peeked (3 parallel, suffix Range) | **5.2 s cold**, down from 17.8 s before the peek fix; second open hit the header cache with 0 network |
| Recommended quant | `Q4_K_M` (105,454,432 B), `rec=true` |
| Download `Q2_K` (88,202,080 B) | 9.9-20.4 MiB/s, ~6 s transfer |
| SHA-256 on disk | `741ad12b64088fedc17c33aacb22e48be1972ef36a39f03666dd68bd15614fb9` = `lfs.oid` |
| Network disabled mid-transfer | aborted at 22,885,253 B; `.part` = 22,885,253 B; failure event reported 22,885,253 B (25.9 %) |
| Resume after re-enabling | `Range: bytes=22885253-` equivalent on device: first progress event = 22,885,253 B, then 100 %, hash re-verified, `.part` removed |
| Load the downloaded file | 159 ms load, 50.0 tok/s decode (32 tokens), eject 23 ms, archived 88,202,080 B |

**Measured limits and deviations (deliberate):**

1. **`GgufFile.badge` is nullable** (the spec declares it non-null). A badge is a plan for *this*
   device and needs the remote header. The detail call peeks at most 6 model groups / 16 HTTP
   requests; the rest carry `badge = null` ("not inspected") instead of a size-only guess.
2. **The search endpoint returns no `cardData`, even with `full=true`** (checked live). Rows
   therefore fall back to a tag-derived subtitle such as "Text generation · Chat"; the repo
   detail call still reads the real card description.
3. **Peek windows are appended, not re-fetched.** A 135M model's header is ~1.79 MB, so a 1 MiB
   first window needs one suffix request. Re-fetching from byte 0 (the first implementation)
   transferred 3 MiB per file and made the detail call take 17.8 s.
4. **Peek requests run 3 at a time** with a shared 16-request budget; order is preserved so the
   recommended quant is always planned first.
5. **Downloads go to internal `filesDir/models`** (M4 decision; the external app dir remains for
   dev/import). No storage permission is needed.
6. **A failed shard keeps finished shards and the current `.part`.** Progress events carry the
   partial byte count (the first version reported 0 after a real 22 MB abort; fixed and tested).


---

## 9. M5 pins and evidence (public Engine, InferenceService, RealEngine, release APK)

**No new external dependencies.** OkHttp 4.12.0, kotlinx-coroutines 1.10.2 (+ test) from §8
reused; `kotlinx-coroutines-android`; nothing added. Toolchain pins unchanged. `minSdk`/
`targetSdk`/`compileSdk`, NDK, llama.cpp, Kotlin, AGP, Gradle unchanged.

**New code:** `engine/contract/Engine.kt`, `engine/RealEngine.kt`, `engine/LoadedModel.kt`,
`engine/util/DefaultsCodec.kt`, `service/InferenceService.kt`. AndroidManifest adds
`FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_SPECIAL_USE`, `POST_NOTIFICATIONS`;
`InferenceService` `specialUse`. (`FOREGROUND_SERVICE_SPECIAL_USE` requires API 34; runtime
guards are harmless on 28. `startForegroundService` used on API 26+.)

**Release signing.** `android-app/build.gradle.kts` reads optional
`android-app/keystore.properties` (`storeFile`, `storePassword`, `keyAlias`, `keyPassword`;
relative `storeFile` resolved against `android-app/`). Absent it, `assembleRelease` builds
unsigned. Local verification key generated 2026-12-11 with `keytool -genkeypair -keyalg
RSA -keysize 2048 -validity 10000`, stored at repo-root `release.keystore`; passwords live
only in `keystore.properties`. `*.keystore`, `*.jks`, `keystore.properties` are gitignored
(already). ApkSigner scheme verified: **v2**. CI should point the same four properties at a
real key; **this keystore is not an app-store key.**

**Release output.** `android-app/app/build/outputs/apk/release/app-release.apk`, 11,158,337 B,
versionName 0.1.0, versionCode 1, arm64-v8a, `isMinifyEnabled=false` (R8 not used; ProGuard
rules are referenced but inert). Verified on the phone:

| Check | Result |
|---|---|
| `zipalign -c -P 16 4 app-release.apk` | **Verification successful** (16 KB pages; also re-checked after every rebuild) |
| `.so` `llvm-readelf` LOAD alignment | verified in M1; NDK 29 packages 16 KB-aligned segments; `useLegacyPackaging=false` |
| `apksigner verify` | 1 signer, APK Signature Scheme v2 |
| release merged manifest | `SMOKE_*` entries = **0**; `INTERNET`, `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_SPECIAL_USE`, `POST_NOTIFICATIONS` present; `InferenceService` present |
| clean install | `adb uninstall`; `adb install`; `am start` `.MainActivity`; no `FATAL EXCEPTION` / `AndroidRuntime`; app alive |

**Tests.** Host suite **170/170** (M4 164 + M5 `DefaultsCodecTest` 6). New M5 tests:
clamping, enum/case fallback, corrupt JSON, `minAutoFitCtx`/`threads`/`temperature`/`topP`/
`topK`/`maxTokens` ranges, `hfToken` trim, `kvTypeOrNull` wire names, round-trip of every
field.

**Device acceptance.** realme RMX3990 (`e3e8175b`), debug + release, 2026-12-11:

| Requirement | Result |
|---|---|
| 30-minute chat soak without crash | **PASS**: 1,800 s, 1,938 rounds, 119,397 tokens, 66.3 avg tok/s, no crash/exception, no unbounded RSS growth, eject clean (§ HANDOFF 9.3); raw log `m5-soak-logcat.txt` |
| Airplane-mode chat after loading | **PASS**: wifi + data off, `Active default network: none`, load + generate + eject |
| Release APK on a clean device | **PASS**: `uninstall`, signed `app-release.apk`, launch, no crash (chat verified on debug with same source) |
| `zipalign -c -P 16` release | **PASS** |
| Loaded + notification EJECT | `notification EJECT wasLoaded=true`, `LoadedModel.clear`, in-flight call ends `no model loaded` (not a crash); service `stopSelf`; verified `ejectIntent`. Shell cannot invoke non-exported service; debug `SMOKE_EJECT` relays it; a user taps the notification. |
| Telemetry 500 ms | measured intervals 473-544 ms, average ~503 ms, after `delay(500 - spent)`; fields per §12B; `tokPerSec` live |

**Deviations (deliberate):**

1. **No wake-lock.** Special-use FGS only; Android battery hygiene; inference is foreground
   usage. Watchdog eject is what protects memory pressure, not a keep-awake.
2. **Watchdog floor `FLOOR_BYTES` = 320 MiB** + `info.lowMemory`; poll 2 s; because
   Android 14+ no longer delivers `TRIM_MEMORY_RUNNING_*`, `onTrimMemory` uses the *COMPLETE*
   (80) constant; `onLowMemory` also ejects. `am send-trim-memory` is *not* accepted evidence
   (§M4 note); the real check would pressure memory.
3. **Memory watchdog threshold vs planner:** planner refuses loads above guardrail; watchdog
   ejects an already-loaded model under pressure. `GuardrailPreset.Off` still can't stop the
   watchdog (it protects *other* apps; the user can reload).
4. **`POST_NOTIFICATIONS` declared, not requested** by the engine; Track U requests it.
   Ongoing notification invisible without grant; FGS unaffected.
5. **`Engine` contract:** 12 §12B methods implemented; 9 extra engine-defined types added,
   none renamed; additive fields allowed. `GgufFile.badge` remains nullable (M4).
   `ModelDefaults.prefetch` persisted, unused in-engine. `EjectResult` in contract is
   `com.universalllm.app.engine.contract.EjectResult`; the JNI `NativeEngine.EjectResult`
   stays internal. `telemetry.TelemetrySnapshot` (internal) vs contract `TelemetrySnapshot`
   (public): mapped field-by-field; `tokPerSec = decodeTokPerSec`. `Badge` typealias to
   `FitBadge`. `modelMiB`, `RSSFile` vs `RSSAnon` correctly split. `memUsedByOsMb` derived.
   `memTotalMb`, `memFreeMb`, `memUsedByModelMb`, `modelResidentMb`, `modelMappedMb` are MiB
   not kB. Flow shapes per §12B; no StateFlow leaks internal type.
6. **Process death:** persisted defaults + resumable downloads + rebuildable library; model
   must be reloaded; `LoadedModel` resets; native state dies with process; in-flight
   generation not checkpointed. Rotation-safe (no engine globals per screen).
7. **`cancelGeneration`** cancels native; returns `Done(cancelled=true)`, not an error, when
   the native call was in progress. `generate` after eject returns `TokenEvent.Error`. No
   stop-word or safety filtering added. No token truncation beyond `maxTokens`. No rate
   limiting. No conversation persistence. No `system` role injection. `ChatMessage.role`
   passed through (native chat template applies); roles `system`,`user`,`assistant`.
   `seed` `-1` → random; `temperature=0` → greedy.
8. **`loadModel` refusals are not `Failed(exception)` but `Failed(error, explanation?)`.**
   `requested > autoFitCtx` refuses; `requested < 512` clamps (was `coerceIn`); `nThreads`
   clamps 1-16. `kvType`/`guardrail` unknown → defaults. `minAutoFitCtx` only shifts the
   planner's floor. `nBatch=256` fixed (matches planner `ubatch`). `nCtx=null` → AutoFit.
9. **Scope:** `RealEngine.externalDirectory()` returns the optional external dir but
   downloads/library stay internal (M4). `modelsDirectory()` exposed for UI display.
   `EngineFacade` (old `Engine` object) remains for benchmarks, not renamed back.

**Open (from HANDOFF §9.5).** UI integration; `POST_NOTIFICATIONS` request; calibration
button (`Profiler.profile(force=true)`); `prefetch`; staff picks; real 7B; `.so` `-nr`
repack; `FakeEngine` swap.
---

## 10. Friend Compose UI integration (source overlay + RealEngine)

**No engine pin bumps.** Keep AGP **8.13.2**, Gradle **8.14.3**, Kotlin **2.2.20**, JDK
**17**, compileSdk **36**, minSdk **28**, targetSdk **36**, arm64-v8a only, NDK
**29.0.14206865**, CMake **3.22.1**, llama.cpp `1579b02545274244eb159d204218d8dfab37baf0`
(v1.1.1). Existing OkHttp **4.12.0**, kotlinx-coroutines **1.10.2**, MockWebServer,
coroutines-test **1.10.2**, MockWebServer **4.12.0**, JUnit **4.13.2**
retained. Release signing config retained (`android-app/keystore.properties`, gitignored;
no keys committed). 

**Add UI pins (UI track; verified in real merged scratch + repo):**

| Component | Pin |
|---|---|
| Kotlin Compose plugin | **2.2.20** (`org.jetbrains.kotlin.plugin.compose`, applies `ComposeCompiler`; no separate compose-compiler pin) |
| Compose BOM | **2025.10.00** (`androidx.compose:compose-bom`, verified; Friend source check also used this) |
| Material 3 | `androidx.compose.material3:material3`, BOM |
| Material icons extended | `androidx.compose.material:material-icons-extended`, BOM |
| Compose runtime | `androidx.compose.runtime:runtime`, BOM |
| Compose UI | pulled transitively + BOM in Friend screens; verified |
| Activity Compose | **1.10.1** |
| Lifecycle ViewModel Compose | **2.9.0** |
| Lifecycle Runtime Compose | **2.9.0** |
| `android.useAndroidX` | `true` |
| `buildFeatures.compose` | `true` |

Friend standalone pins **not** copied: AGP **9.5.2**, Gradle **9.6.0**, Kotlin **2.2.10**,
compileSdk **37**, Compose BOM **2026.12.00**, `targetSdk 36` remains my **36**; Friend
`kotlinOptions` not copied; my Kotlin `compilerOptions` remains. 

**Source.** `D:\universal-llm-ui-engine-handoff.zip`, verified source overlay against my
`Engine` + `Models`. Original `D:\...ui-project.zip`. No UI-project `app-debug.apk`.
**Merge.** Original six screens + Friend returned overlay into my `app/src/main` + `app/src/test`.
Keep my MainActivity + app + manifest + resources + app ID + app name **KOMPACTLM**; don't
copy Friend standalone `MainActivity`, root `Engine`, `FakeEngine`, app label, launcher,
or generated Gradle. Friend test-only `FakeEngine`; production `FakeEngine` removed/not
present. Release has no `FakeEngine`, no `SMOKE_*`, debug `SmokeTestReceiver` remains
debug-only. 

**Wiring.** `ComponentActivity`; `ViewModelProvider` + `viewModelFactory.initializer`;
**one** `FriendUiOwner(RealEngine(applicationContext))`; `setContent { FriendUi(owner) }`.
`FriendUiOwner` across rotation; not per recomposition. `RealEngine` not ejected on
`FriendUiOwner.close`. `POST_NOTIFICATIONS` request API 33+; no other chat permission. 

**Tests + builds (real repo + clean scratch):**

```text
testDebugUnitTest    186/186   (original 170 + FriendUiContractTest 8 + companyImageUrl test 1 + ContextCompressorTest 4 + ContextWindowSelectionTest 3; HANDOFF 14)
assembleDebug        PASS
assembleRelease      PASS   (signed in verified local keystore setup)
zipalign -c -P 16 4 PASS
apksigner verify     PASS
release SMOKE_*      0
app name             KOMPACTLM
device               realme RMX3990 e3e8175b; debug install + launch; no FATAL
rendered tabs        Chat / Explore / Library / Loaded / Task Mgr + KOMPACTLM
```

**2026-12-12 re-verification (release APK, same device):** 186/186 tests; build, align,
sign, `SMOKE_*` = 0 as above. Library shows 2k/4k/8k/16k/32k presets and a continuous
512..32,768 slider snapped to 64 tokens (`21,760` observed, `21,760 % 64 = 0`); the value
survived switching to Chat and back. Planner refused `21,760 > 8,192` AutoFit for SmolLM2-135M
and loaded the 4k preset instead. Sampling sheet defaulted to `Max output tokens: 2048`; with
it set to 128, chat ended mid-answer with `Stopped at the 128-token output limit. Raise Max
output tokens in the chat settings.` Vulkan branch still crashes in
`vk::Device::getBufferAddress` during model load and remains unmerged (HANDOFF 14.4).

**Contract mapping retained:** `Token.text`; `Done.stats`; `cancelled`; `systemPrompt`
prepended once; `temperature/topP/topK`; persisted `maxTokens`; `nCtx=null` AutoFit;
`nThreads=null`; `guardrail`; `kvType=q8_0/q4_0/f16`; `LoadState.Failed(explanation)`;
`GgufFile.badge=null`; `DownloadProgress` + `DownloadState`; `EjectResult.wasLoaded/ms`;
`ModelDefaults`. **Not exposed / contract-extension candidates:** `CUSTOM` guardrail,
`prefetch`, `minP`, `repeatPenalty`, `seed`, loaded-state `Flow`, canonical
`no model loaded` alias. 