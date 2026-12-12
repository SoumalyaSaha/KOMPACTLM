# HANDOFF.md — Universal Offline LLM Engine

**Last updated:** 2026-12-11
**Current milestone:** M1 complete — M2 not started.
**Owner of this track:** engine (Track E, BUILD_SPEC §12B). UI screens are Track U and out of scope here.

---

## 0. TL;DR

| Item | Result |
|---|---|
| S0 spike (§11) | **PASS** — a 4.36 GiB model loads and generates on an 8 GB phone with ~2.7 GB available, at **0.20 tok/s**, RSS 3.35 GiB < file size |
| MemTotal (8 GB variant confirmed) | **7,591,252 kB = 7.24 GiB** |
| Control 0.5B Q4_K_M | **34.0 tok/s** decode, 795 MiB peak RSS |
| 7B negative control (`-lm none`) | **Killed during load** — MemAvailable collapsed to 163 MB |
| **M1 build chain** | **DONE** — APK installs and logs `llama 1.1.1`, NEON+DOTPROD+FP16, 16 KB-aligned `.so`, `-O3` |
| **M2 engine** | **DONE** — GGUF parser/classifier (29 host tests), JNI `loadModel`/`generate`/`cancel`/`eject`, 26 tok/s on 0.5B, eject 73–81 ms, 10× load/eject flat at 184.9 MB RSS |
| **M3 planner/profiler/telemetry** | **DONE** — flash 991 MB/s, RAM 13,046 MB/s, planner KV exact (**25.50 MiB** measured), compute buffer **−0.48 %**, 120 host tests, §7 JSON contract end-to-end on device |
| Test device | realme 14 Pro Lite 5G (RMX3990), Snapdragon 7s Gen 2, Android 16 |
| Toolchain | SDK 36 / build-tools 36.0.0 / NDK 29.0.14206865 / CMake 3.22.1 / AGP 8.13.2 / Gradle 8.14.3 / Kotlin 2.2.20 / JDK 17 |

**Meaning for the product:** the mmap claim is real on this device class, and the resident-fraction
cliff in §6.4 is reproduced almost exactly (62 % resident → 0.2 tok/s). A 7B on this phone is
"Loads but streams from storage", not a chat model. Sub-2B is the supported tier.

---

## 1. S0 spike — full record (§11)

### 1.1 Setup

S0 was run **on the phone**, in Termux, not through the app — as specified.

| Item | Value |
|---|---|
| Termux | 0.118.3 from F-Droid (`com.termux`, versionCode 1002), installed over adb |
| llama.cpp | Termux `llama-cpp` **1.1.1-2** (aarch64) |
| Models | placed in Termux `$HOME/models` (i.e. on `/data`, same filesystem class the app will use) |
| Harness | `llama-server` + `POST /completion`, sampling `/proc/<pid>/{status,stat,io}` once a second |
| Scripts / logs | `/sdcard/Download/s0/` on the phone |

Two setup problems, both recorded because they will recur:

1. `pkg install llama-cpp` alone was **not enough**: `llama-cli` failed at link time with
   `cannot locate symbol _ZNSt6__ndk113__hash_memoryEPKvm`. The F-Droid bootstrap's libc++ was
   older than the repo package. `pkg upgrade` first, then install, fixes it.
2. In this Termux build, **`llama-cli` produces no output at all** when run non-interactively
   (0-byte log; unchanged by `stdbuf`), while `llama-bench`, `llama-server` and `--version` all
   print normally. Generation is therefore measured through `llama-server`, which is also closer
   to how the app will drive the engine.

### 1.2 Step 1 — MemTotal (recorded before anything else)

```
MemTotal:        7591252 kB      → 7.24 GiB   (8 GB variant, confirmed)
MemAvailable:    2,667,388 kB    → 2.54 GiB   (idle-ish, realme UI with apps open)
SwapTotal:       5767164 kB      → 5.5 GiB ZRAM/virtual RAM present
```

`dumpsys meminfo`: Total 7,591,252K, Free 3,458,715K, Used 4,948,121K, ZRAM 757,604K physical
for 2,279,044K swapped.

### 1.3 Step 2 — Control run (Qwen2.5-0.5B-Instruct Q4_K_M)

| Metric | Value |
|---|---|
| File | `qwen2.5-0.5b-instruct-q4_k_m.gguf`, 491,400,032 B (468.6 MiB) |
| SHA-256 | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| Command | `llama-server -m … -c 512 -t 4 -fa auto`, request `n_predict=32, temp=0` |
| Prompt eval | 43.28 tok/s (6 tokens, 138.6 ms) |
| **Decode** | **34.04 tok/s** (32 tokens, 29.38 ms/token, 910.7 ms total) |
| `llama-bench` cross-check | pp32 **85.86 t/s**, tg32 **37.12 t/s** |
| Peak RSS (`VmHWM`) | **814,884 kB = 795.8 MiB** |
| RSS split at end | RssAnon 243,000 kB · RssFile 350,772 kB |
| Major faults | **6** (warm cache) · minor 135,981 |
| `read_bytes` | 520,192 B (page cache was already warm — see caveat) |
| MemAvailable during | ~2.68 GB (barely moved) |

Notes:

- 34 tok/s is **above** the spec's 15–22 tok/s expectation for 0.5B. Burst figure; sustained
  numbers come in M2 with thermal soak.
- RSS (796 MiB) ≈ file (469 MiB) + ~300 MiB compute buffers. This matches §6.4's corrected
  "compute buffer is ~317 MiB, not a 400 MB constant". It also shows RSS > file size is normal
  **and is not evidence of copying** — the anon part is ~243 MB.

### 1.4 Step 3 — The real test (Qwen2.5-7B-Instruct Q4_K_M, file > available RAM)

| Metric | Value |
|---|---|
| Files | 2 shards, 3,993,201,344 + 689,872,288 = **4,683,073,632 B (4.36 GiB)** |
| SHA-256 | shard 1 `dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db`<br>shard 2 `539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a` |
| Command | `llama-server -m …-00001-of-00002.gguf -c 512 -t 4 -fa auto -lm mmap`, `n_predict=32`, `ignore_eos=true` |
| Model load | ~24 s |
| Prompt eval | 2.45 tok/s (13 tokens, 408 ms/token, 5.3 s) |
| **Decode** | **0.20 tok/s** (32 tokens, 4,904.6 ms/token, **152.0 s**) |
| Wall time for 32 tokens | 158 s |
| Peak RSS (`VmHWM`) | **3,509,616 kB = 3.35 GiB** → **77 % of file size** ⇒ mmap working |
| RSS split at end | RssAnon **1,341,872 kB** · RssFile **1,719,420 kB** |
| **Major faults** | **5,539,037** over the run ⇒ **173,095 per generated token** |
| `read_bytes` | **113,202,954,240 B = 113.2 GB** ⇒ ~3.5 GB read from flash per token |
| Min MemAvailable | 1,855,992 kB (1.77 GiB), down from 2.7 GB |
| Output | `" 1,2,3,4,5,6,7,8,9,10,11,12,13,1…"` (32 tokens of coherent counting) |

A first run without `ignore_eos` stopped at 7 tokens on EOS and corroborated the same picture:
0.22 tok/s, 1,258,144 major faults, 33.8 GB read, peak RSS 3,528,224 kB.

**Verdict: PASS.** It loads, it generates ≥32 tokens, and RSS stays well below the file size.
It is also unambiguously streaming: ~173 k major faults/token against the HUD's ~1,000/token
alert threshold, and 113 GB of flash reads to produce 32 tokens.

Why RSS = 1.72 GB file-backed + 1.34 GB anon matters for the planner: the anon part is
compute buffers + weight repacking + KV at ctx 512. KV for Qwen2.5-7B is only ~56 KiB/token
(28 layers × 4 KV heads × 128 head_dim × 2 × 2 B = 57,344 B), i.e. **~28 MiB at 512 ctx**.
So **~1.31 GB of that 1.34 GB is compute/repack overhead**, not KV. This is the §6.4 correction
("validate the total anonymous figure") showing up in real numbers.

### 1.5 Step 4 — `--no-mmap` negative control

Equivalent of §11's `--no-mmap` in this llama.cpp version is `-lm none` (the `--no-mmap` flag no
longer exists; `-lm/--load-mode` replaced it).

```
ready=0  alive=no          ← server never became ready
max RSS sampled: 2,294,612 kB
min MemAvailable:   163,144 kB   (163 MB!)
after death:      3,873,872 kB
```

The process **died during model load**, at ~2.3 GB RSS, after driving available memory to
163 MB. No explicit kill line appears in logcat (vendor logging suppresses lmkd), but the
signature — process gone, memory immediately recovered — is an OOM kill, as §11 predicts.

Caveat recorded per spec §4/VERSIONS: this phone has **5.5 GB of ZRAM swap**, so the kill could
have come from compression exhaustion rather than a clean anon limit. Either way the mmap
control does its job: identical model, identical flags, `-lm none` dies where `-lm mmap` runs.

### 1.6 What S0 changes in the plan

1. **The core claim is validated on this exact phone.** mmap + kernel paging runs a model
   larger than available RAM. Route B is not blocked by device memory.
2. **The resident-fraction cliff is reproduced.** 4.36 GiB file vs 2.7 GB available = 62 %
   resident → 0.20 tok/s. The spec's 60 %-of-MemAvailable recommendation cap would put this model
   in "Loads but streams from storage", exactly as §6.4 says. No formula change needed.
3. **Overhead is dominated by compute buffers, not KV.** ~1.31 GB anon for a 7B at ctx 512,
   vs ~28 MiB of KV. M3's ±15 % test must use the load-log compute buffer, as corrected.
4. **Sub-2B remains the supported tier** on this device. 0.5B runs at 34 tok/s with 796 MiB RSS.
5. **`-nr/--no-repack` exists in this build and repack is ON by default.** Not yet A/B'd; worth
   a quick test in M3 because it moves the anon overhead. (Do not add it to the product blindly.)

### 1.7 Deviations and environment quirks (for the record)

| # | Deviation / quirk | Handling |
|---|---|---|
| 1 | Test phone is realme 14 Pro Lite 5G, not Galaxy M35 5G (§4/§11) | Recorded in VERSIONS.md; all planner numbers re-based on this device |
| 2 | §4 Exynos 1380 CPU note is wrong for this device | The *conclusion* holds: Cortex-A78/A55-class, no i8mm/SME, DotProd + fp16 |
| 3 | `cpuinfo_max_freq` absent | Profiler must fall back to `scaling_max_freq` (confirmed working) |
| 4 | `nproc` = 6 but sysfs shows 8 online cores | Use `sched_getaffinity` per process, never `nproc` of a shell |
| 5 | 16 KB page support can't be *runtime*-verified here | Device uses 4 KB pages (`getconf PAGE_SIZE` = 4096); verify the `.so` structurally with `llvm-readelf` and `zipalign -c -P 16` in M1 |
| 6 | 5.5 GB ZRAM swap present | Weakens the no-mmap control; noted above |
| 7 | realme blocks `adb install` (`INSTALL_FAILED_VERIFICATION_FAILURE`) | `adb shell settings put global verifier_verify_adb_installs 0` unblocked it |
| 8 | `llama-cli` silent in Termux build | Use `llama-server` / `llama-bench` for measurements |
| 9 | Files pushed by adb into Termux's `Android/data` are unreadable by the app (SELinux) | Push scripts to `/sdcard/Download/…` instead |

### 1.8 Networking finding that affects M4 (verified today)

**The HF `ETag` header is NOT the LFS SHA-256.** For the 7B shards:

| File | `ETag` from `resolve/main` | `lfs.oid` from tree API / actual sha256 |
|---|---|---|
| shard 1 | `3f05ffd1…` | `dfce12e3…` |
| shard 2 | `02b0dbe3…` | `539cf93f…` |

The engine's download verifier **must use `lfs.oid` from `/api/models/{id}/tree/main`**, not the
ETag. §8 already says "verify SHA-256 against the LFS oid"; this is the evidence for why.
(Also note the 0.5B repo behaves the same way.)

---

## 2. Workspace and toolchain status

Created `D:\Projects\universal-llm` (not inside OneDrive — a llama.cpp submodule plus build
artifacts must not sync).

Installed and pinned:

| Component | Version | Location |
|---|---|---|
| platform-tools | 37.0.3 | `D:\Android\sdk\platform-tools` |
| cmdline-tools | 19.0 | `D:\Android\sdk\cmdline-tools\latest` |
| SDK platform | 36 | `D:\Android\sdk\platforms\android-36` |
| build-tools | 36.0.0 | `D:\Android\sdk\build-tools\36.0.0` |
| **NDK** | **29.0.14206865** | `D:\Android\sdk\ndk\29.0.14206865` |
| CMake | 3.22.1 (+ bundled ninja) | `D:\Android\sdk\cmake\3.22.1` |
| JDK | 21 on PATH (pin JDK **17** for the Gradle build) | — |

Still to pin in M1: AGP, Gradle, Kotlin, llama.cpp commit.

---

## 3. Known issues / open questions

1. **Repack A/B still not done** (`-nr` vs default): it changes how much quantized weight data is
   copied into anon memory at load (repacking), which feeds the planner's 200 MB app overhead —
   `overheadProvenance` stays `Estimated` until it is measured. Carried to M4/M5; it does not
   affect the KV or compute-buffer formulas, which M3 validated against llama.cpp's log.
2. ~~`llama-cli` silence~~ — does not reproduce in the app; logging is fine.
3. ~~No sustained/thermal run~~ — done in §5.6: 19.5 tok/s mean over 2.5 min, windows 14.7–24.1.
4. ~~Storage-location benchmark~~ — done in §5.5: internal and external app dir are equal
   (~1.0–1.2 s cold); no microSD on this phone, shared storage blocked by scoped storage.
5. ~~`/proc/self/io` readability inside the app~~ — verified: the app logs `read_bytes` and
   `rchar` (§5.3), so the profiler can use it in M3.
6. ~~In-app tok/s not measurable~~ — measured: 36 tok/s burst (15-token prompt) and 19.5 tok/s
   sustained (§5.6).
7. **Long benchmark runs get frozen by the OS** if the app is background/cached — see §5.9.
   This is a test-harness constraint, not a product bug, but it will also affect any future
   service-only work, so `InferenceService` must be a real foreground service with a
   notification (already required by §7).

---

## 4. M1 — workspace and build chain (DONE)

### 4.1 What exists now

```
universal-llm/
├─ BUILD_SPEC.md  HANDOFF.md  VERSIONS.md  README.md
├─ core-native/
│  ├─ llama.cpp/          submodule, pinned v1.1.1 (1579b025)
│  ├─ jni/universal_llm.cpp
│  ├─ CMakeLists.txt
│  └─ SCHEMAS.md
└─ android-app/
   ├─ settings.gradle.kts  build.gradle.kts  gradle.properties  local.properties (untracked)
   ├─ gradlew / gradlew.bat / gradle/wrapper
   └─ app/
      ├─ build.gradle.kts  proguard-rules.pro
      └─ src/main/{AndroidManifest.xml, java/com/universalllm/app/{Native.kt, MainActivity.kt,
                    engine/Utf8Accumulator.kt}}
         src/test/java/com/universalllm/app/engine/Utf8AccumulatorTest.kt
```

`MainActivity` is a placeholder that prints the JNI payload — the real screens are Track U.

### 4.2 Acceptance evidence (§12 M1)

| Acceptance item | Result | Evidence |
|---|---|---|
| Host JVM unit tests pass | **PASS 7/7** | `Utf8AccumulatorTest`: `tests="7" failures="0" errors="0"` |
| Native library builds for arm64-v8a | **PASS** | `lib/arm64-v8a/libuniversal_llm.so`, 56.14 MiB unstripped, 6,930,016 B packaged |
| `./gradlew assembleDebug` yields an APK | **PASS** | `app-debug.apk`, 9,406,485 B |
| Installed app logs the engine version | **PASS** | see logcat below |
| `.so` is 16 KB-page aligned | **PASS** | all three `LOAD` segments `Align 0x4000`; `zipalign -c -P 16` exit 0 |
| Release-native check | **PASS** | `build.ninja` `FLAGS … -O3 -g -DNDEBUG`, `-march=armv8.2-a+dotprod+fp16`, `-Wl,-z,max-page-size=16384` |
| Static C++ runtime (§4) | **PASS** | `NEEDED` = `libm.so`, `libdl.so`, `libc.so` only — no `libc++_shared.so` |

Runtime proof, `adb logcat -s ULLM`:

```
12-11 02:49:14.125 13928 13928 I ULLM : engine version:
{"v":1,"llama":"1.1.1","system":"CPU : NEON = 1 | ARM_FMA = 1 | FP16_VA = 1 |
 DOTPROD = 1 | LLAMAFILE = 1 | REPACK = 1 | "}
```

`primaryCpuAbi=arm64-v8a` confirmed via `pm dump`.

Build times on this PC (Windows, 8 logical cores):

| Build | Wall time |
|---|---|
| First cold build (empty tree, CMake configure + full native compile) | **2 m 35 s** |
| `clean` + deleted `.cxx`, Gradle build cache warm | 49.5 s |

The 2 m 35 s figure is the honest "first clean native wall time"; the 49.5 s one is a cache hit.

### 4.3 Decisions made during M1

- **llama.cpp pinned to v1.1.1**, the same version the S0 measurements used, so S0 evidence
  applies directly to the app build. `LLAMA_BUILD_IS_DEV=OFF` so the runtime reports `1.1.1`
  rather than `1.1.1-dev`.
- **NDK 29.0.14206865** (not 27.2): 16 KB alignment is the default there, and the explicit
  `max-page-size=16384` link flag keeps the requirement visible even if the toolchain changes.
- **AGP 8.13.2, not 9.x**: 8.13 is the last stable 8.x line, supports compileSdk 36, and avoids
  unnecessary 9.x migration risk on day one. Pinned, not bumped.
- **`buildToolsVersion = "36.0.0"`** set explicitly. Without it AGP silently installed and used
  build-tools **35.0.0** — exactly the "don't let the build auto-pick" failure §4 warns about.
- **No AndroidX / no Compose in the engine module.** The placeholder activity is framework-only;
  UI dependencies belong to Track U.
- **`Utf8Accumulator` added with host tests** because §6.5/§15 require buffering split multi-byte
  UTF-8 across token pieces, and M1's "host unit tests pass" gate needs real logic to test.
  It will be used by `generate()` in M2.

### 4.4 Caveats carried forward

- The `.so` is 56 MiB unstripped / 6.9 MiB packaged. If M5 needs a smaller APK, strip and/or
  disable unused quant kernels — do not do it before the engine is complete.
- 16 KB alignment was verified structurally; this device boots with **4 KB pages**, so a true
  16 KB-page runtime test is not possible here (recorded in VERSIONS §2).

---

## 5. M2 — GGUF inspector + engine + eject (DONE)

### 5.1 What exists now

| Layer | File | Notes |
|---|---|---|
| GGUF parser | `android-app/.../engine/gguf/GgufParser.kt` | incremental `parsePrefix(bytes, fileSize) → Ok / NeedMore(atLeast) / Error` |
| GGUF types | `.../engine/gguf/GgufTypes.kt` | `GgufInfo`, `GgufTensor`, `ParseResult` |
| Classifier | `.../engine/gguf/Classifier.kt` | `ModelClass` (Dense/MoE/Hybrid), `TensorClass`, bytes-by-class |
| `inspectLocal` | `.../engine/gguf/GgufInspector.kt` | header growth loop capped at 64 MiB, shard detection, JSON producer |
| JNI | `core-native/jni/universal_llm.cpp` | `loadModel`, `generate`, `cancel`, `eject`, `dropFileCache` |
| JNI JSON | `core-native/jni/json.h` | minimal strict parser/writer, `\uXXXX` + surrogate pairs |
| Kotlin boundary | `.../engine/NativeEngine.kt`, `.../engine/Json.kt`, `Native.kt` | marshalling, error mapping, UTF-8 assembly |
| CPU topology | `.../engine/CpuTopology.kt` | perf cores from `scaling_max_freq`, `online` parsing |
| Smoke harness | `app/src/debug/.../SmokeTestReceiver.kt` (+ debug manifest) | debug source set only; release has no exported receiver |

The JNI contract is in `core-native/SCHEMAS.md` and describes only what is implemented.

### 5.2 Host tests — 30/30, 0 failures

```
com.universalllm.app.engine.gguf.ClassifierTest      tests=10
com.universalllm.app.engine.gguf.GgufParserTest      tests=12
com.universalllm.app.engine.Utf8AccumulatorTest      tests=8
total=30 failures=0
```

Parser coverage: v2/v3 accepted, v1/bad magic rejected, truncation sweep (`NeedMore` is
monotonic and always makes progress), tensor offsets sum to `fileSize − dataStart`, a
5000-entry string vocab header, nested arrays, alignment 64, header larger than file.

`Utf8AccumulatorTest` covers characters split across every byte boundary, the end-of-stream
replacement for a truncated character, and empty chunks. This is why streaming is done in
bytes and assembled in Kotlin.

### 5.3 On-device end-to-end (0.5B Q4_K_M, Qwen2.5-Instruct)

```
SMOKE start model=/data/data/com.universalllm.app/files/models-internal/qwen05.gguf
             prompt="Say hello in exactly five words." maxTokens=48
inspect: arch=qwen2 class=Dense blocks=24 embd=896 heads=14 kvHeads=[2] ctxTrain=32768
         window=null tensors=291 tensorBytes=485452288 dataStart=5947744
         total=491400032 chatTemplate=true
threads=4 online=8 memTotal=7591252 kB memAvailable=2630124 kB
load: 599.409 ms ctx=512 batch=256 threads=4 kvFallback=false rss=792528 kB
generate: prompt=15 generated=9 prefill=187.896 ms decode=250.169 ms
          tokPerSec=35.9757 kvReused=0 turnsDropped=0 cancelled=false
          rss=796820 kB read_bytes=49152 rchar=22035422
text: Hello! How can I help you today?
eject: wasLoaded=true 70.0764 ms rss=184752 kB
SMOKE done in 1269 ms
```

Confirms: embedded chat template used, Q8_0 KV + flash attention accepted without fallback,
mmap (`read_bytes` = 48 KiB for the whole run, i.e. the weights were faulted from page cache,
not copied), coherent output, and RSS returning to ~185 MB after eject.

### 5.4 Acceptance: load → eject ×10, no RSS growth

nCtx 256, batch 256, 4 threads, same model, 400 ms between cycles:

```
cycle 1/10  load=735.138 ms eject=77.6015 ms rssAfterLoad=774876 kB rssAfterEject=184696 kB growth=0 kB
cycle 2/10  load=697.271 ms eject=78.8737 ms rssAfterLoad=774568 kB rssAfterEject=184332 kB growth=-364 kB
cycle 3/10  load=696.885 ms eject=79.3919 ms rssAfterLoad=775156 kB rssAfterEject=185072 kB growth=376 kB
cycle 4/10  load=680.441 ms eject=76.5367 ms rssAfterLoad=774960 kB rssAfterEject=184496 kB growth=-200 kB
cycle 5/10  load=686.711 ms eject=78.7236 ms rssAfterLoad=775560 kB rssAfterEject=185316 kB growth=620 kB
cycle 6/10  load=676.969 ms eject=76.6435 ms rssAfterLoad=775600 kB rssAfterEject=185432 kB growth=736 kB
cycle 7/10  load=670.325 ms eject=78.2111 ms rssAfterLoad=775636 kB rssAfterEject=185468 kB growth=772 kB
cycle 8/10  load=697.416 ms eject=77.4587 ms rssAfterLoad=775700 kB rssAfterEject=185556 kB growth=860 kB
cycle 9/10  load=656.964 ms eject=73.5541 ms rssAfterLoad=775484 kB rssAfterEject=184744 kB growth=48 kB
cycle 10/10 load=673.934 ms eject=80.6316 ms rssAfterLoad=775664 kB rssAfterEject=184864 kB growth=168 kB
CYCLE done: maxRssAfterLoad=775700 kB rssAfterEject=184696…184864 kB growth=168 kB over 10 cycles
```

RSS returns to 184.7–185.6 MB after every cycle and oscillates (it goes back *down*), i.e.
no monotonic growth. Eject is 73–81 ms, load 657–735 ms warm. The eject path frees context →
model → `llama_backend_free()` → `mallopt(M_PURGE, 0)`; the next load re-runs
`llama_backend_init()`.

### 5.5 Storage benchmark — internal vs external app dir (no microSD on this phone)

The phone has no microSD slot, and scoped storage blocks arbitrary shared storage, so the real
choice is app-internal (`filesDir`, f2fs/ext4) vs external app dir (`/sdcard/Android/data/...`,
FUSE). Cold loads were forced with `posix_fadvise(POSIX_FADV_DONTNEED)` on the model file, and
`/proc/self/io` `read_bytes` proves the read really hit storage.

| Location | Cold load (3 runs) | `read_bytes` per load | eject |
|---|---|---|---|
| external app dir (FUSE) | 1173 / 996 / 983 ms | 491,778,048 / 491,413,504 / 491,401,216 B | 68–76 ms |
| app internal (`filesDir`) | 1179 / 1172 / 1199 ms | 491,401,216 B every run | 88–92 ms |

Both read exactly the 491,400,032-byte model. The difference is inside run-to-run noise, so
**storage location is not a performance lever on this device**; choose internal because it
needs no permissions, has no FUSE layer and is not scanned by the media provider. External app
dir stays as the dev/import location.

First-ever load (all pages cold, freshly copied file) was 3170 ms; that is the realistic
"after reboot / after download" number.

### 5.6 Sustained throughput and thermals

120 s run, nCtx 8192, greedy, `ignoreEos`, counting task:

```
SUSTAIN result: wall=147578 ms generated=2880 cancelled=false decode=147372.0 ms
tokPerSec=19.5424
windows=[19.6,18.7,22.0,20.6,18.8,19.3,19.8,19.5,17.5,16.7,14.7,17.3,17.8,17.3,17.1,
         16.9,17.1,17.5,19.7,18.9,20.4,20.6,21.5,22.4,23.4,24.1,23.2,21.7,22.2,22.2]
SUSTAIN eject: 72.237 ms rss=185932 kB
```

5-second windows never collapse: minimum 14.7 tok/s, maximum 24.1, ending at 22.2. Mean over
the whole 2.5 min is **19.5 tok/s**; this is the number to quote, not the 36 tok/s burst from a
15-token prompt in §5.3. cpuss thermal zones measured 60.4–62.1 °C during the run; no throttle
step change was observed.

### 5.7 Cancel

Starting a 60 s run and broadcasting cancel after ~13 s:

```
CANCEL requested
SUSTAIN result: wall=13486 ms generated=275 cancelled=true decode=13304.4 ms tokPerSec=20.6698
SUSTAIN eject: 76.0736 ms rss=185960 kB
```

The atomic flag is observed both by the decode loop and by llama.cpp's
`llama_set_abort_callback`, so prefill is interruptible too. Eject immediately after a cancel
works.

### 5.8 Deviations from the spec (all deliberate, also in VERSIONS.md)

1. **Token bytes, not strings, cross JNI.** Native emits raw UTF-8 bytes to
   `NativeTokenSink.onTokenBytes(ByteArray)`; Kotlin assembles characters with the unit-tested
   `Utf8Accumulator` before calling the public `TokenSink.onToken(String)`. A token can end
   mid-character.
2. **`dropFileCache(path)` added.** Not in §7. `posix_fadvise(DONTNEED)` after eject returns a
   model's clean page cache immediately; it is also the only way to get cold-load numbers
   without root on this phone. Best-effort, never throws.
3. **`ignoreEos` and `windowTokPerSec`.** Benchmark-only fields used to measure sustained
   throughput instead of answer length. Not used by the UI path.
4. **Engine is not yet the `Engine` interface/`InferenceService`/`RealEngine`.** M2 delivers the
   engine core and the debug harness; the `Engine` implementation, `InferenceService` and
   `RealEngine` are the remaining engine-track work (§12 M2/M3 boundary), so the UI swap is
   not yet one line.

### 5.9 Operational notes for whoever runs this next

* **Android freezes cached apps.** A broadcast started on a force-stopped app got frozen
  mid-generation (0 % CPU, RSS reclaimed) after the OEM "osense" shrinker ran. Run the
  activity first, or set
  `adb shell device_config put activity_manager_native_boot use_freezer false`. Otherwise a
  long benchmark silently hangs.
* **Create model directories from the app**, not from `adb shell`. A directory created by
  `adb shell` is owned by `shell:ext_data_rw` and the app cannot traverse it; `chmod 644` on
  the file is also required if `adb shell cp` put it there.
* `adb shell am broadcast --es prompt 'text with spaces'` must be quoted *on the device*
  (single quotes inside the outer PowerShell string), or only the first word arrives.
* `adb push` takes a PC-local source; to move a file between device paths use `adb shell cp`.
* `Os.posix_fadvise` is hidden SDK API and does not compile; that is why `dropFileCache` is in
  the JNI layer.

---

## 6. M3 — profiler, planner, telemetry (DONE)

Per §12 M3: `profileDevice`, `plan(modelInfo, deviceProfile) → Plan` with the §6.4
resident-fraction rules and the "why not bigger" explanation, `telemetry`, and the in-app
`/proc/self/io` readability check carried over from M1.

### 6.1 What exists now

| Area | Files | What it does |
|---|---|---|
| Device profiler | `profiler/MemInfo.kt`, `CpuInfo.kt`, `PageSize.kt`, `Profiler.kt`, `BenchCacheStore.kt` | `/proc/meminfo` + `StatFs`; online cpulist, per-policy max freq, perf-core count; `AT_PAGESZ` from `/proc/self/auxv`; native flash and RAM bandwidth, cached 7 days |
| Planner | `planner/Planner.kt`, `planner/Guardrail.kt` | weights/KV/overhead model, AutoFit, resident-fraction cliff, badges, `toJson` |
| Telemetry | `telemetry/Telemetry.kt` | 500 ms `/proc` sampler: RSS split, faults, `/proc/self/io`, CPU %, decode tok/s, streaming alert |
| §7 facade | `Engine.kt` + `GgufInspector.fromJson` | `inspectLocal` / `profileDevice` / `plan`, string in → JSON out, never throws |
| Native | `universal_llm.cpp` | `benchFileRead` (`O_DIRECT` with buffered fallback), `benchRamBandwidth` |
| Debug harness | `SmokeTestReceiver.kt` | `SMOKE_PROFILE`, `SMOKE_PLAN` (inspect → profile → plan → load verbose → generate → telemetry → eject) |

### 6.2 Host tests — 120/120, 0 failures

```
EngineJsonTest = 8            GgufParserTest = 12          PlannerTest = 34
ClassifierTest = 10           BenchCacheStoreTest = 7      CpuInfoTest = 9
DeviceProfileTest = 6         MemInfoTest = 7              PageSizeTest = 5
TelemetryParsersTest = 6      TelemetrySamplerTest = 7     Utf8AccumulatorTest = 8
```

The planner suite runs synthetic GGUFs (dense, MoE, sharded, sliding-window, missing
`head_count_kv`) against a 24 GB phone, a 1 GB phone and this phone's real 2.4 GB
`MemAvailable`, so the verdicts are pinned rather than eyeballed.

### 6.3 Profiler, measured on the test phone

| Measurement | Value | Notes |
|---|---|---|
| Flash sequential | **991–1,032 MB/s** | `O_DIRECT` accepted, best of two passes with cache eviction |
| Flash random (equal volume) | **1,021 MB/s** | same bytes read, random offsets — this flash controller does not care |
| RAM copy bandwidth | **13,046 MB/s** | after the DCE fix below; the first run reported 1.03e10 "MB/s" |
| Performance cores | **4 of 8** | kernel online list, `scaling_max_freq` = 2.4 GHz |
| Page size | **4096 B** | `/proc/self/auxv` `AT_PAGESZ` |
| Profile total | **541 ms** with both benchmarks; cached calls are ~15 ms |

The **RAM benchmark bug is worth remembering**: `memcpy` into a buffer that is never read is
dead-code-eliminated at `-O3`, so the first version timed two `Clock::now()` calls and
"measured" 1.03e10 MB/s — 800× too fast. The fix reads a byte of the destination after each
copy and folds it into a checksum that is returned in the JSON, so the compiler cannot remove
the copy *and* a future regression is visible. A `ByteArray` version of the same benchmark
also cannot exist: a 256 MB source/destination pair exceeds ART's 384 MB heap
(`OutOfMemoryError` was observed), which is why it is native.

`ProfileDevice` re-reads memory, free storage and topology on every call (another app can take
500 MB between two generations) and only the two bandwidth numbers are cached, in
`<modelsDir>/.ullm-bench.json` (atomic write, corrupt-safe, 7-day TTL).

### 6.4 Planner formulas, calibrated against a real load log

The `SMOKE_PLAN` run loads the 0.5B with `"verbose": true`, which routes llama.cpp's own
loader log to logcat under `ULLM-native`. That turns the planner from "estimated" into
"checked":

| Quantity | Planner | llama.cpp log | Error |
|---|---|---|---|
| KV cache @ 4096, Q8_0 | 26,738,688 B = **25.50 MiB** | `llama_kv_cache: size = 25.50 MiB (4096 cells, 24 layers), K 12.75 + V 12.75` | **0.00 %** |
| Compute buffer @ ubatch 256 | 161,480,704 B = **154.01 MiB** | `CPU compute buffer size is 154.7598 MiB, matches expectation` | **−0.48 %** |
| Peak RSS during decode | — | 846 MB `VmRSS` (384 MB anon + 446 MB file) | — |
| Decode throughput | 26.9 tok/s (estimated) | **24.8 tok/s** measured | −8 % (provenance stays `Estimated`) |

Two consequences, both now encoded in code:

1. **`ACTIVATION_UBATCH_FACTOR` is 1.14, not 2.0.** The buffer is `vocab × ubatch × 4` (f32
   logits) plus a small activation term; the old factor of 2 doubled the estimate to 308 MB and
   would have wrongly refused loadable models on a tight phone. The factor is back-solved from
   the measurement above and the test asserts the estimate stays within 5 % of 154.7598 MiB.
2. **The spec's 317 MiB anchor still holds** at ubatch 512 (309.6 MiB by the same formula,
   −2 %), so the number in §6.4 was not wrong — the earlier decomposition of it was.

The validation run:

```
PLAN expect ctx=4096 kvPerToken=6528.0 expectedKvBytes=26738688
     computeAtUbatch256=161480704 computeBufferBytes=322961408
     overheadBytes=532676608 hotBytes=288450560 estTokPerSec=26.87
llama_kv_cache: size = 25.50 MiB (4096 cells, 24 layers, 1/1 seqs), K (q8_0): 12.75 MiB, V: 12.75 MiB
~llama_context: CPU compute buffer size is 154.7598 MiB, matches expectation of 154.7598 MiB
PLAN generate prompt=9 generated=22 decode=885.4 ms tokPerSec=24.847
PLAN eject=71.6 ms rss=206620 kB hwm=953436 kB majflt=48 minflt=235351
PLAN done in 3709 ms
```

Note `computeBufferBytes` in the plan JSON is the ubatch-512 figure (308 MB) because the
planner's default is §6.4's ubatch; the harness loads at ubatch 256 and therefore compares
against `computeBufferBytes(info, 256)`. Both numbers are in the log.

### 6.5 Telemetry, measured mid-generation

```
{"v":1,"ok":true,"uptimeMs":1037,
 "memTotalBytes":7773442048,"memAvailableBytes":2190209024,"modelFileBytes":491400032,
 "rssBytes":846204928,"rssAnonBytes":384446464,"rssFileBytes":445534208,
 "minflt":235330,"majflt":48,"minfltDelta":1166,"majfltDelta":21,
 "readBytes":610865152,"readBytesDelta":0,"readMBps":0.0,
 "cpuPercent":364.5,"decodeTokPerSec":21.2,"tokensDelta":22,
 "majfltPerToken":0.9545,"streamingFromFlash":false}
```

* **`RssAnon` 384 MB vs `RssFile` 446 MB** is the whole point of the split: the 446 MB file
  part is reclaimable mmap'd page cache, so a single `VmRSS` number would claim the model
  "costs" 846 MB when its real anon cost is 384 MB.
* **`majfltPerToken` 0.95** on a resident 0.5B, against a threshold of 1,000 — no false
  positive, and `readBytesDelta = 0` confirms nothing came off storage during decode.
* **`cpuPercent` 364 %** on 8 cores is real (llama.cpp uses the 4 A78s plus the batch path);
  the cap is 100 % × online cores, not 100 %.

The streaming alert cannot be exercised on this phone with a model that the planner has not
already refused: at 2.4 GB available, a 4.68 GB 7B is `TooLarge` (resident fraction 1.92, far
past the 0.60 cliff), so only an explicit experiment-mode override would load it. The S0 record
still bounds what the alert would say: the 7B produced **5.54 M major faults** while generating
a few dozen tokens at 0.20 tok/s, i.e. O(10⁵) faults/token — two orders of magnitude past the
1,000 threshold. The threshold itself is pinned by host tests (`>1000 × tokens`, strict).

### 6.6 End-to-end §7 contract

`SMOKE_PLAN` exercises the exact string APIs the UI will call, in order, with no UI:

```
inspectLocal(path)                 → GGUF JSON (with shard totals)
profileDevice(modelsDir, force)    → device JSON
plan(infoJson, deviceJson, guard)  → Plan JSON (badge, AutoFit ctx, explanation)
load(verbose) → generate → telemetry → eject
```

Plan output for the 0.5B on this phone (abridged):

```json
{"badge":"FullRamFit","userLabel":"Fully offloadable on RAM",
 "splitText":"0.5 GB model — all in RAM",
 "explanation":"0.5 GB model, 1.4 GB budget (59% of 2.3 GB available); hot 0.3 GB + KV 0.2 GB
                + overhead 0.5 GB; weights, KV and overhead all fit in the budget; context uses
                the full training length.",
 "guardrail":"Balanced","budgetBytes":1465108070,"memAvailableBytes":2441846784,
 "autoFitCtx":32768,"kvBytes":213909504,"computeBufferBytes":322961408,
 "overheadBytes":532676608,"residentFraction":0.2012,
 "estTokPerSec":26.87,"estTokPerSecProvenance":"Estimated"}
```

Every entry point returns `{"v":1,"ok":false,"error":"…"}` instead of throwing, which is what
lets the UI show a message rather than crash on a truncated GGUF or a deleted file.

### 6.7 Deviations recorded during M3 (all deliberate, also in VERSIONS.md)

1. **`overheadBytes` excludes KV.** §6.4 calls overhead "compute buffer + KV + app" and then
   has AutoFit divide `(budget − hot − overhead)` by `kv_per_token`, which subtracts KV twice.
   Overhead is `compute buffer + 200 MB app`; KV is added explicitly in AutoFit, badges and
   `minWorkingBytes`. Both numbers are in the JSON, so the choice is auditable.
2. **The resident cliff outranks "it fits".** A file above 60 % of `MemAvailable` is
   `LoadsButStreams` even when the Off guardrail would make it resident, because one background
   app is enough to get it killed. This is the S0 62 %-resident observation turned into a rule.
3. **Sliding-window KV is budgeted at full context.** The per-layer window pattern is not
   parsed yet, so KV is over-reserved (a warning says so). Over-reserving blocks a model;
   under-reserving OOMs. The safe direction was chosen.
4. **`head_count_kv` falls back to `head_count`** when the key is absent (llama.cpp's MHA
   default). Without the fallback the KV estimate silently collapses to zero.
5. **Page size comes from `/proc/self/auxv`,** not `Os.sysconf` (hidden SDK API, same reason
   `posix_fadvise` is in JNI). It is correct on 16 KB-page devices, which this one is not.
6. **The planner's ubatch default is 512 (spec), the harness loads at 256.** Both are reported
   so a mismatch cannot hide.

### 6.8 Open items carried forward

* **Real 7B streaming telemetry** (alert firing live) — the shards are no longer on the phone
  and 4.68 GB does not fit in 16 GB free without deleting the 0.5B; S0's fault counters bound
  it. Re-run when a larger device or external storage is available.
* **`.so` packaging A/B** (`-nr` repack) from M1 is still unmeasured.
* `download` / `cancelDownload` are M4 (HF `lfs.oid` verification, not `ETag`).

---

## 7. Next: M4 (downloads) and M5 (Engine, service, RealEngine)

**M4** is HF networking: resumable, verified downloads keyed on `lfs.oid` from
`/api/models/{id}/tree/main` (the `resolve/main` ETag is **not** the SHA-256 — see §1.8), into
internal `filesDir`, with staging and atomic rename. **M5** is the remaining engine-track
integration: the public `Engine` interface implementation, `InferenceService` (foreground,
wake-lock-free, freezer-safe), and `RealEngine` so the UI swap is one line.


---

## 8. M4 (HF Explore, resumable downloads, library) - done

Contract: BUILD_SPEC §6.1, §6.4, §8, §9 and the §12B model types. Engine only; no UI screens.

### 8.1 What was built

| File | Role |
|---|---|
| `engine/contract/Models.kt` | §12B `ModelSummary`, `GgufFile`, `ModelDetail`, `LocalModel`, `DownloadProgress`/`DownloadState`, `typealias Badge = FitBadge` |
| `engine/util/Text.kt` | quant tag from filename, shard parsing, relative time ("2 years ago") |
| `engine/hf/HfParsing.kt` | pure parsing of search / repo / tree JSON, shard grouping, recommended quant, parameter/architecture/capability labels |
| `engine/hf/HfClient.kt` | OkHttp search, repo info, tree, README, header peek, resumable SHA-256-verified download |
| `engine/hf/RemoteModels.kt` | search + detail with pre-download fit badges (peek → planner), bounded and parallel |
| `engine/hf/PeekCache.kt` | in-memory LRU + atomic on-disk header cache keyed by `lfs.oid`/size |
| `engine/store/LocalModelStore.kt` | Library scan/list/delete, split-set aware, `lastUsed` index |
| `engine/download/ModelDownloader.kt` | `Flow<DownloadProgress>` over a shard set, sequential shards, resume-friendly failures |
| debug `SmokeTestReceiver` | `SMOKE_HF` (search → detail/badges → download → hash → list) |

Also: `INTERNET` permission in the main manifest; OkHttp 4.12.0 and coroutines 1.10.2
pinned (VERSIONS §8); `object Engine` renamed `EngineFacade` so the M5 `interface Engine` can
take the name the spec uses.

### 8.2 Tests

**164/164 host tests pass** (120 from M1-M3 + 44 M4) and `assembleDebug`/`assembleRelease` are
green. Release merged manifest has **0** smoke actions; debug has 10. The M4 tests are:

* `QuantTest` / `RelativeTimeTest` - quant tags (`Q3_K_XL`, `Q4_0_4_8`, `IQ4_XS`, `MXFP4`,
  split suffix), buckets, HF ISO timestamps, clock skew.
* `HfParsingTest` - search/repo/tree shapes, short `lfs.oid` treated as unverified, shard
  grouping and totals, recommendation order, parameter fallback, tag subtitle fallback.
* `HfClientTest` (MockWebServer) - exact search URL, gated 401 message, peek over 200 and 206,
  fresh download, **Range resume from `.part`**, server-ignored Range restart, 416 complete,
  hash mismatch deletes the partial, **mid-stream disconnect keeps the partial and the retry
  sends `Range`**.
* `RemoteModelsTest` - badges computed from the header, recommended quant, peek budget leaves
  `badge = null` instead of guessing, header cache removes the second open's network calls.
* `LocalModelStoreTest` - list/delete split sets and `.part`, index survives restart, corrupt
  index ignored.
* `ModelDownloaderTest` - sequential shards with overall progress, unknown file fails cleanly,
  failed shard keeps verified shards, **failure event carries the partial byte count**.

### 8.3 Device evidence (realme RMX3990, debug APK)

Search and detail (logcat, tag `ULLM`):

```
HF search n=5
HF row repo=bartowski/SmolLM2-135M-Instruct-GGUF downloads=169095 stars=24
       updated=2 years ago desc="Text generation · Chat"
HF detail ... params=135M params arch=llama formats=[GGUF] caps=[Chat, Text generation]
HF file name=SmolLM2-135M-Instruct-Q2_K.gguf quant=Q2_K size=88202080 badge=FullRamFit
        ram=47902464 flash=38513664 rec=false sha=741ad12b6408
HF file name=SmolLM2-135M-Instruct-Q4_K_M.gguf quant=Q4_K_M size=105454432 badge=FullRamFit
        ram=52934400 flash=50734080 rec=true sha=2e8040ceae78
HF done in 5171 ms
```

24 GGUF files; 6 were peeked within the 16-request budget, hence 6 badges and 18 honest
`null`s. Detail took 5.2 s cold (3 parallel peeks, suffix-only Range) after the first
implementation took 17.8 s by re-fetching the 1 MiB window (the real header is 1.79 MB).

Download + independent hash (internal `filesDir/models`):

```
HF progress state=Downloading bytes=10274494/88202080 pct=11.6 speed=13.15 MiB/s
...
HF progress state=Done bytes=88202080/88202080 pct=100.0 files=1/1
HF onDisk exists=true len=88202080
       sha256=741ad12b64088fedc17c33aacb22e48be1972ef36a39f03666dd68bd15614fb9
       sizeMatches=true
```

Resume after a real network kill (wifi + data disabled mid-transfer):

```
# before: .part left on disk
-rw------- 22885253 SmolLM2-135M-Instruct-Q2_K.gguf.part
# failure event (after the reporting fix; before the fix it said bytes=0)
HF progress state=Failed bytes=22885253/88202080 pct=25.9 err=Software caused connection abort
# after re-enabling the network, first event of the new run:
HF progress state=Downloading bytes=22885253/88202080 pct=25.9
...
HF download final state=Done bytes=88202080/88202080 %=100.0
HF onDisk sha256=741ad12b... sizeMatches=true
```

The `.part` also survived `adb install -r` (process restart), so resume is not just in-memory.

The downloaded file then loaded and generated, which proves the transfer produced a real model:

```
load: 159.209 ms ctx=512 batch=256 threads=4 kvFallback=false
generate: prompt=10 generated=32 decode=639.887 ms tokPerSec=50.0088
eject: wasLoaded=true 23.4453 ms rss=196424 kB
```

### 8.4 Deviations / notes (also VERSIONS §8)

1. **`GgufFile.badge` is nullable.** A badge needs the remote header; the detail call peeks 6
   groups / 16 requests, and files not inspected stay `null` rather than getting a size-only
   verdict. This is the one shape change from §12B.
2. **Search has no `cardData`** even with `full=true` (verified live), so rows get a tag
   subtitle ("Text generation · Chat") when the card description is absent.
3. **Downloads are internal-only** (`filesDir/models`); the external app dir remains for
   dev/import. No storage permission involved.
4. **A failed transfer reports partial bytes.** The first device run exposed `bytes=0` after a
   22 MB abort; `DownloadProgress` now includes the `.part` length on Failed/Cancelled, and a
   host test locks that in.
5. **Peek cache key is `lfs.oid`** (content hash), falling back to repo+path+size when a repo
   publishes no LFS hash.

### 8.5 Open items carried forward

* Staff-pick list is intentionally empty (needs `UI_BRIEF.md` content); the badge field and
  filter wiring exist and are tested with an empty set.
* Multi-shard *remote* download is covered by host tests and shard grouping, but the phone run
  used a single-file model. No 7B-class shard set fits the current free space (16 GB phone).
* Real 7B streaming telemetry and the `.so` repack A/B remain open from M3/M1.

---

## 9. M5 (public Engine, InferenceService, RealEngine) - done

Contract: BUILD_SPEC §12B. Engine only; no UI screens. The one-line integration swap is
`FakeEngine` → `RealEngine`. Everything below was verified on the realme RMX3990 debug and
release builds, 2026-12-11; host suite is **170/170**.

### 9.1 What was built

| File | Role |
|---|---|
| `engine/contract/Engine.kt` | The §12B `Engine` interface (12 methods) + engine-defined types marked as such |
| `engine/RealEngine.kt` | `RealEngine : Engine`. Coroutine-`Flow` facade over M1-M4; planner-gated `loadModel`, token streaming `generate`, `telemetry` (500 ms), defaults persistence, HF token plumbing, `Flow` error mapping |
| `engine/LoadedModel.kt` | Process-wide loaded-state flag; `InferenceService` (notification / watchdog) can clear it |
| `engine/util/DefaultsCodec.kt` | `SharedPreferences` (de)serialisation of `ModelDefaults`; clamps ranges, restores enums, discards corrupt payloads |
| `service/InferenceService.kt` | `specialUse` `ForegroundService`; ongoing notification + **Eject** action + reopen intent; polled `getMemoryInfo()` watchdog; `onLowMemory` / `onTrimMemory(80)`; no wake-lock |
| `SmokeTestReceiver` (debug) | `SMOKE_ENGINE`, `SMOKE_EJECT`, `SMOKE_TELEMETRY`; `SMOKE` harness set still intact |

Manifest: `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_SPECIAL_USE`, `POST_NOTIFICATIONS`;
`InferenceService` `android:exported="false"`, `foregroundServiceType="specialUse"`, the
required `PROPERTY_SPECIAL_USE_FGS_SUBTYPE`. Release merged manifest has **0** smoke actions;
debug has 11. `EngineFacade` (M4 name) was renamed at M4 precisely to free `Engine` for §12B.

### 9.2 `RealEngine` semantics

* **Failure mapping.** Nothing throws at the UI. `loadModel` → `LoadState.Failed(error,
  explanation?)`, `generate` → `TokenEvent.Error`, downloads → `DownloadProgress(Failed)`.
  A `Flow` emits terminal states then completes; `cancelGeneration()` is safe when idle.
* **Planner-gated load.** `GgufInspector` + shard discovery → `Profiler` → `Planner.plan`
  (guardrail + KV + minCtx + ubatch=256 from `LoadConfig`; defaults from `ModelDefaults`;
  kv `q8_0` with native fallback reported). `plan.canLoad == false` refuses; a requested
  `nCtx > autoFitCtx` refuses with the planner's explanation instead of clamping up. `nCtx`
  otherwise uses AutoFit; `nThreads` uses `ModelDefaults.threads`, then performance-core
  count, clamped. `nBatch = 256`, matching planner `ubatch`. Models directory
  `filesDir/models`. `LoadedModel`, `store.recordUse`, `InferenceService.start` on success;
  `LoadedModel.clear()` *before* native load (native frees the previous engine first) and on
  failure; `LoadedModel.bytes` for streaming heuristics. Only one model is loaded at a time.
* **Generation.** `NativeEngine.generate`; role/content chat-template rendering in native;
  `SamplerParams` clamped (temperature 0-2, topK 1-200, topP 0.01-1, minP 0-1,
  repeatPenalty 0.5-2, maxTokens 1-32k); per-token streaming with `Utf8Accumulator`
  correctness preserved; exactly one terminal `Done(GenerationStats)` or `Error`; token
  accounting live + reconciled; no model → `Error("No model is loaded")`; empty / no-user
  input rejected. `cancelled` is reported, not thrown. `cancelGeneration()` cancels the
  native flag; the in-flight call returns `Done(cancelled=true)`. Nothing said about UI
  rendering; no partial-word dropping.
* **Telemetry.** `TelemetrySampler`, `delay(500 - spent)`; fields per §12B; `mem*` in MiB;
  `modelResidentMb` = RssAnon; `modelMappedMb` = RssFile; `memUsedByModelMb` = RssAnon
  when loaded; `memFreeMb` = MemAvailable; `memUsedByOsMb` = total - free - model
  (floor 0); `flashReadMBps`, `majorFaultsPerSec`, `processCpuPct`, `majflt`, `modelFileBytes`
  analogs internally; `cpuTempC` first readable CPU/SOC zone (0 when hidden); `thermalStatus`
  from `PowerManager.getCurrentThermalStatus`; `batteryTempC` from `ACTION_BATTERY_CHANGED`;
  `cpuName` `Build.SOC_MODEL`. `tokPerSec` = live decode rate (0 idle), not lifetime average.
* **Service.** `onStartCommand` `ACTION_START` → `startForeground`. Special-use FGS keeps the
  process out of Android 14+ cached-app freezing; **no wake-lock**. Watchdog every 2 s ejects
  when `info.lowMemory || availMem < 320 MiB`, posts a "Model ejected" alert (the ongoing
  notification is replaced because `stopSelf` removes it; `postAlert` needs POST_NOTIFICATIONS
  at runtime from the UI). `ACTION_EJECT` ejects + clears + `stopSelf`, from
  `ejectIntent(context)`. `eject()` / `InferenceService.stop` / auto-eject / notification all
  clear `LoadedModel`. Android background-start restrictions on `InferenceService.start` are
  caught; a loaded model works even when the service can't start. `POST_NOTIFICATIONS` must
  be granted by the UI track for visible notifications; `specialUse` FGS itself does not need
  it. `onTrimMemory` + `onLowMemory` are belt-and-braces because Android 14+ no longer
  delivers `TRIM_MEMORY_RUNNING_*`.
* **Defaults.** `SharedPreferences("ullm-engine")."defaults"`, JSON v1, sanitized on read and
  write. Fields (§12B names kept): `minAutoFitCtx` (512-32768, default 2048), `guardrail`
  (Off/Relaxed/Balanced/Strict, default Balanced), `kvType` (`q8_0`/`q4_0`/`f16`, `q8_0`),
  `threads` (0-16, 0 = auto), `temperature` (0-2, 0.7), `topP` (0.01-1, 0.95), `topK`
  (1-200, 40), `maxTokens` (1-32768, 512), `prefetch` (false; recorded only - no prefetch
  logic in the engine contract), `hfToken` (""; per-request `Bearer` for HF, never
  persisted by `HfClient`, sent over TLS only, `setDefaults` rebuilds the client on change).
* **Rotation / process death.** No `StateFlow` is process-global; `RealEngine` re-reads
  persisted `ModelDefaults`. Rotation keeps the `ViewModel`-scoped engine; process death
  starts a fresh process with **no model loaded** (nothing to restore - mmap can't survive
  `kill`); downloads are resumable `.part` files; `PeekCache` is on disk; profiler bench
  cache is on disk; `LocalModelStore` rebuilds from `*.gguf`. The in-flight generation is
  cancelled by process death; no checkpointing. RealEngine is `AutoCloseable` (`close()`
  cancels its `CoroutineScope`, closes `HfClient`, does **not** eject - model eject is
  explicit or service-driven).

### 9.3 Device evidence

**End-to-end `SMOKE_ENGINE`, `SmolLM2-135M-Instruct-Q2_K.gguf`, prompt + maxTokens=24:**

```
ENGINE defaults minCtx=2048 guardrail=Balanced kv=q8_0 threads=0 hfToken=none
ENGINE load states=[Loading, Loaded]
ENGINE loaded ctx=8192 batch=256 threads=4 loadMs=248.4 kvFallback=false badge=FullRamFit
         why="0.1 GB model, 1.4 GB budget (60% of 2.4 GB available); hot 0.0 GB + KV 0.1 GB
               + overhead 0.2 GB; weights, KV and overhead all fit in the budget;
               context uses the full training length."
ENGINE round 1 generated=24 tokPerSec=63.0 cancelled=false
         text="I'm glad you're enjoying the new addition to your collection..."
ENGINE eject wasLoaded=true 87.3 ms
```

**Airplane mode** (`svc wifi disable; svc data disable`; `Active default network: none`):
load `loadMs=193.6`, generate 24 tokens at 61.4 tok/s, `cancelled=false`, eject. No network
is touched on any inference path; airplane-mode chat after loading works.

**Notification EJECT** (rebuilt debug; in-app `ejectIntent` + separate 60 s soak in flight):

```
notification EJECT wasLoaded=true 148.5 ms
ENGINE generate error=generate failed: no model loaded      (in-flight call, not a crash)
ENGINE eject wasLoaded=false 0.1 ms                          (final eject after notification)
```

**Telemetry probe** (8 emits while loaded, logcat `-v epoch`, ms between lines, after the
pacing fix): 496, 532, 539, 482, 473, 479, 544 (average ~503); before the fix, baseline
measured 566 / 608. `tokPerSec` is nonzero while a model is generating; `mem*` splits move;
`cpuTempC`, `thermalStatus`, `batteryTempC`, `cpuName=SM7435`, `memTotalMb=7413`. (Note: the
shell cannot start a non-exported service component; the debug `SMOKE_EJECT` relays the exact
`ejectIntent`. A real user taps the notification action.)

**30-minute soak** (final shipped sources; maxTokens=64; `soakSeconds=1800`; back-to-back
`generate`; model stays loaded; no UI input; original M5 run on the first M5 build of this
source tree; full raw log saved at `docs/m5-soak-logcat.txt`):

```
ENGINE soak rounds=1938 generated=119397 wall=1800094 ms cancelled=false
       averageTokPerSec=66.33 rss=450620 kB hwm=470568 kB majflt=21 minflt=1645446
ENGINE eject wasLoaded=true 54.6 ms rss=182892 kB hwm=470568 kB majflt=25
       cpuTempC rises to ~52.3 and falls; battery ~34.7 °C; thermalStatus=None; no thermal limit
ENGINE done rss=182892 kB hwm=470568 kB majflt=25
```

* No `FATAL`, no `Exception`, no `AndroidRuntime` frame for `com.universalllm`; process
  remained alive; eject after 30 min returns `wasLoaded=true`; **no crash; no unbounded RSS
  growth** (baseline ~180 MB ejected; ~450 MB loaded steady; peak `hwm` ~460 MB; back to
  ~180 MB ejected; per-round `tokPerSec` stays in the 57-71 band, no drift; `majflt` at
  soak end = 21, at eject = 25 - inference did not re-read weights from flash; `RSSFile`
  mmap pages are separate from `RSSAnon`.)
* Also ran on an earlier build the same checks on a short soak: `rss` returns to baseline.

**Release** (`assembleRelease`, signed, built from this source):

```
app-release.apk  11,158,337 B
apksigner verify           OK   (1 signer, APK Signature Scheme v2; locally generated
                                 RSA-2048 key, 10,000-day validity; keystore at repo-root
                                 `release.keystore`, passwords in `android-app/
                                 keystore.properties`; both gitignored, machine-local;
                                 not an app-store key)
zipalign -c -P 16 4 ...    OK   (16 KB page size; also `zipalign` re-checked after each rebuild)
release merged manifest    SMOKE entries = 0 ; INTERNET + FOREGROUND* + POST_NOTIFICATIONS present
release has no debug-only  SmokeTestReceiver
```
`uninstall` (clean slate) → `install app-release.apk` → `am start` `.MainActivity`:
launches; no `FATAL EXCEPTION` / `AndroidRuntime`; `pm path` resolves; process alive. Release
native build uses `RelWithDebInfo` + `-O3` override per §4; 16 KB segment alignment verified
(`zipalign -c -P 16`, and NDK 29 defaults; the `.so` `llvm-readelf` LOAD check passed in M1).

### 9.4 Deviations / notes (also VERSIONS §9)

1. **Types §12B names but doesn't define are "engine-defined"**, additive by policy:
   `ChatMessage`, `SamplerParams`, `LoadConfig`, `LoadState`, `EjectResult`,
   `GenerationStats`, `TokenEvent`, `ModelDefaults`, contract `TelemetrySnapshot`. (The M4
   `telemetry.TelemetrySnapshot` internal shape was already documented; contract shape in §9.2.)
   §12B lists `GgufFile.badge` non-null but M4 made it nullable ("not inspected"); M4
   documents this. §12B `TelemetrySnapshot.tokPerSec` maps to live `decodeTokPerSec`, not an
   average. Nothing in §12B was renamed; `EngineFacade` was renamed *away* at M4.
2. **Settings screen / rotation / process-death UI** is Track U. Engine-side all §12B fields
   exist, persist and sanitize; nothing else in the contract blocks them.
3. **M5-specific UI extras** in BUILD_SPEC's M5 *milestone* (HF token, sampling defaults,
   thread count, prefetch flag, calibration button, rotation, process death, signed release)
   are engine-ready: `setDefaults`, `Profiler.profile(force=true)`, signed `app-release.apk`.
   The prefetch flag is persisted but nothing in §12B reads it.
4. **Notification permission** `POST_NOTIFICATIONS` is declared; a *runtime request* belongs
   to the UI. Watchdog/eject FGS does not depend on notification visibility.
5. **Release signing key** is local and throwaway; keystore + passwords are gitignored. CI
   should inject a real key via `android-app/keystore.properties` pointing at a real
   keystore; absent it, `assembleRelease` builds unsigned.
6. **No wake-lock**; **watchdog floor 320 MiB** chosen below the planner reserve; watchdog
   poll 2 s; FGS type `specialUse`; on Android 14+ `TRIM_MEMORY_RUNNING_*` no longer
   delivered; `mallopt(M_PURGE)` + `posix_fadvise(DONTNEED)` on eject unchanged.
7. `loadModel` hard-refuses `requested > autoFitCtx`; UI can read `LoadState.Failed`
   `.explanation` for the planner's wording.

### 9.5 Open items (unchanged, plus)

* Staff-pick list pending `UI_BRIEF.md`; real 7B streaming telemetry (no 7B-class model fits
  current free space; planner blocks at ~2.4 GB available; 4.68 GB shards verified removed);
  `.so` repack A/B (`-nr`); multi-shard *remote* on phone. `UI_BRIEF.md` is external at
  `D:\UI_BRIEF.md`, not in repo; `REPORT.md` / `AGENT_SPEC.md` absent.
  `BUILD_SPEC.md` remains authoritative; repo `VERSIONS.md` pins updated additively;
  CRLF warnings harmless.

---

## 10. Friend Compose UI merged + `RealEngine`

**Source.** Friend's `D:\universal-llm-ui-engine-handoff.zip`, a **source overlay**
checked against my `Engine.kt` + `Models.kt`, not a replacement app. Friend's original
`D:\...ui-project.zip` supplied screens + `FakeEngine`, which remains test/mock only and is
**not packaged in production**. His `app-debug.apk` was not installed over my app.

### 10.1 Production changes

**New `com.universalllm.app`:** `FriendUi.kt` (`FriendUiOwner`, `FriendUi`, six-tab shell),
`AppSession`, `AppViewModelFactory`, `UiContractMapping`. `FriendUiOwner` constructs no
engine itself; `MainActivity` supplies `RealEngine(applicationContext)`. `close()` on
permanent `ViewModel` disposal; not eject. App title **KOMPACTLM**; app ID, label, native
`MainActivity` initialization, `getExternalFilesDir("models")`, `Native.version()`, launch
intent, FGS + permissions + keystore + native build preserved.

**Screens:** Chat, Explore, Library, Loaded Instances, Local Model Defaults, Task Manager;
shared components + `UniversalLlmTheme`; responsive bottom nav / NavigationRail. No mock
rows/messages/telemetry in production. **CompanyLogo** renders per-organization Hugging Face
avatar beside Explore model name, cached in memory; falls back to initials offline / when no
image exists; no `Engine` contract change. Original `Engine`, `FakeEngine`, standalone
`MainActivity`, original `AppSession`, `AppViewModelFactory`, viewmodels are **not** copied
over my app; returned overlay replaces only contract-ready viewmodels + screens.

**Library loading.** **Context window for next load** offers **AutoFit** (`nCtx=null`, largest
safe planner context) or **Custom**: a continuous 512..32,768 slider rounded to a
**64-token grid**, with 2k/4k/8k/16k/32k preset chips. The selection is held in the
Activity-scoped `LibraryViewModel`, so tab switches and rotation cannot reset it; dragging
selects Custom and tracks the finger. `LibraryViewModel.load` accepts `requestedCtx`, maps
it to `LoadConfig.nCtx`. Custom can't exceed actual `autoFitCtx`; currently loaded ctx isn't
resized - eject + reload. Separate **Minimum AutoFit** in Local Model Defaults maps
`minAutoFitCtx`, not this per-load window. 

**ViewModels:** `ChatViewModel`, `ExploreViewModel`, `LibraryViewModel`, `LoadedViewModel`,
`DefaultsViewModel`, `TaskManagerViewModel`. Key mappings: `Token.text`, `Done.stats`,
`cancelled`, `systemPrompt`, persisted `temperature/topP/topK/maxTokens`, `nCtx=null`
AutoFit + per-load `requestedCtx`, `nThreads=null`, `guardrail`, `kvType` `q8_0/q4_0/f16`,
`minAutoFitCtx`, `hfToken`, `prefetch`. `LoadState.Loading/Failed`, `LoadState.Loaded`
actual fields, `EjectResult`, `GgufFile.badge=null` "Not checked", `DownloadState`, derived
percent/verified. `stop()` keeps collecting `Done.cancelled`.

**Gradle.** Kotlin Compose plugin **2.2.20**; `compose=true`; `android.useAndroidX=true`.
Verified with my pins (AGP **8.13.2**, Gradle **8.14.3**, Kotlin **2.2.20**, JDK 17,
compileSdk **36**, minSdk **28**, targetSdk **36**, arm64-v8a, NDK **29.0.14206865**):
Compose BOM **2025.10.00**, Material3, material icons extended, Activity Compose **1.10.1**,
Lifecycle ViewModel + Runtime Compose **2.9.0**. **Not** Friend standalone AGP 9.5.2 /
Gradle 9.6 / Kotlin 2.2.10 / compileSdk 37. 

**Permissions.** `POST_NOTIFICATIONS` runtime request on API 33+ at appropriate app time;
not required for chat. FGS `specialUse`, `FOREGROUND_SERVICE`,
`FOREGROUND_SERVICE_SPECIAL_USE`, `InferenceService`, EJECT, watchdog retained. 

### 10.2 Verification

1. **Clean scratch merge + full checks:** original UI + returned overlay + my repo;
   **177/177 tests** (170 + Friend's 7), `assembleDebug`, `assembleRelease`,
   `zipalign -c -P 16 4`, `apksigner verify`, **release `SMOKE_*` = 0**, no `FakeEngine`
   release match. Signed output tested.
2. **Real merged repo checks:** `testDebugUnitTest` + `assembleDebug` + `assembleRelease`
   **PASS 183/183**; `zipalign` + `apksigner` **PASS**; release `SMOKE_*` = 0;
   `InferenceService`, `POST_NOTIFICATIONS`, `FOREGROUND_SERVICE_SPECIAL_USE`, KOMPACTLM,
   FGS retained. Release was rebuilt after UI title change.
3. **On-device:** existing debug app `adb install -r`, no `FATAL EXCEPTION`; rendered
   `uiautomator` check finds **Chat / Explore / Library / Loaded / Task Mgr**, **KOMPACTLM**;
   all six screen names + shell present. Screenshot captured; image input unavailable to
   this model, so no claim of visual inspection. (Full engine offline + soak already passed
   at M5.) 
4. **Task Manager regression (user report + reproduced):** initial `RamBar(osMb=0,
   modelMb=0, freeMb=0)` made `total=0`, then Compose `Modifier.weight(NaN/0f)` threw
   `IllegalArgumentException: invalid weight; must be greater than zero` on first render.
   Same crash would occur for any individual zero segment. `RamBar` now clamps negatives,
   omits zero-length segments, renders neutral full-width bar when total is empty/invalid,
   otherwise renders only positive weights. On-device reproduction on **RMX3990** + fixed
   re-test + rendered `uiautomator` checks pass. `CPU`, `RAM`, `Model`, `Flash I/O`,
   `Process`, `Battery`, `Decode` visible; e.g. real `SM7435`, memory splits, temps,
   process CPU, major faults. **No `FATAL EXCEPTION`.** 

### 10.3 Remaining limits

- No public `Engine` loaded-state query; `FriendUiOwner` accepts optional `loadedPath`.
  Pass host-owned `Flow<String?>` (initial value + every change + `null`, especially
  notification / watchdog eject) if out-of-band eject must update immediately. Without it,
  own-action tracking + conservative recovery only. Don't read my `LoadedModel` internal
  from UI. 
- Failed `LoadState` doesn't say whether previous model survived; `markUnknown` is
  conservative. `ChatViewModel` matches both my canonical `"No model is loaded"` and
  actual in-flight native `"generate failed: no model loaded"`; loaded-state `Flow` above
  is still recommended for immediate out-of-band sync. 
- `CUSTOM` guardrail + `customMaxModelGb` removed from UI; not in my contract. `prefetch`
  persisted + sanitized but not acted on. `minP`, `repeatPenalty`, `seed` use my defaults;
  `maxTokens` uses persisted `ModelDefaults`; additive contract extensions require agreement. 
- No folder picker; no model prefetch; no conversation checkpointing; no real-device check
  of notification + watchdog with *this* merged UI, though engine-level notification eject
  was verified. No visual screenshot inspection. 

---

## 11. What is *not* covered (honest limits)

* No JNI `mlock`, no hard wake-lock, no `mmap=false`; no multi-context; no LoRA; no
  quantization; no streaming token budget; no session persistence across process death; no
  network beyond HF + model download; no hardware acceleration; no GPU; no i8mm/SVE; no
  non-arm64 ABI. *(UI is covered above; no other UI screens are implied.)*
* OEM quirks on the realme (implicit broadcasts to a *non-foreground* app can be dropped by
  Android freezing; explicit component + `am start` needed for shell tests; shell cannot
  trigger a non-exported FGS action; `run-as` works only on debug builds).
* First `loadModel` on a clean install runs profiler calibration unless the cache is warm;
  subsequent loads reuse it (7-day flash/RAM bandwidth cache; rest refreshed per call).
* `minflt`/RSS `hwm` in soak numbers are process-lifetime, not per-run; `majflt` totals are
  process-lifetime; `memUsedByOsMb` is derived arithmetic, not a kernel measurement.

---

## 12. Scope check (Dec 12, 2026): Vulkan? prefill speed? image generation? Ternary Bonsai?

### 12.1 Vulkan is **not** enabled; it would not speed up current inference

**Verified current build configuration, not inferred:**

```text
CMakeCache GGML_VULKAN=OFF
CMakeCache GGML_CUDA=OFF
CMakeCache GGML_METAL=OFF
CMakeCache GGML_OPENCL=OFF
CMakeCache GGML_NATIVE=OFF
CMakeLists GGML_NATIVE OFF FORCE
JNI modelParams.n_gpu_layers = 0
APK native: libuniversal_llm.so (+ AndroidX); no libggml-vulkan.so
runtime `llama_print_system_info`: CPU only; NEON=1 ARM_FMA=1 FP16_VA=1 DOTPROD=1
                                  LLAMAFILE=1 REPACK=1; no Vulkan; no i8mm/SVE
backend: llama.cpp v1.1.1 CPU; no GPU; no Vulkan; no CUDA; no Metal; no OpenCL
```

CMake pins in my `core-native/CMakeLists.txt` force `GGML_NATIVE=OFF`; Android NDK builds use
portable arm64; **hardware acceleration is not enabled.**

**What Vulkan could buy if properly added:** llama.cpp's Vulkan backend can offload supported
tensor operations to a phone's Adreno GPU. It can reduce **prompt-processing / prefill** time
(PP / `prefillMs`) and often **token-generation / decode** time (TG / `decodeMs`), reducing
wall time; **`tokPerSec` in my contract measures generated-token decode rate**, not prefill +
decode + tokenization + UI. My `GenerationStats` separately exposes `prefillMs`, `decodeMs`,
`promptTokens`, `generatedTokens`, `tokPerSec`; **prefill tok/s** would be
`promptTokens / prefillMs * 1000`, **decode tok/s** `generatedTokens / decodeMs * 1000`,
**total answer time** `prefillMs + decodeMs` (+ rendering + overhead); `Done.tokPerSec`
remains `generatedTokens / decodeMs * 1000`. Faster prefill helps **TTFT** + long prompts; it
does not change token count, output wording, EOS, context size, model quality, or inference
infrastructure. CPU-only small models may not speed up; **Vulkan can regress** due GPU
upload/download, driver quirks, quantization support, memory pressure or thermal limits. 

**Enabling is engineering work, not a toggle in UI.** Requirements include Android `libvulkan`
+ supported driver, arm64 Vulkan headers + `glslc` shader compiler / SPIR-V build tools,
llama.cpp `GGML_VULKAN=ON`, package backend, rebuild `.so`, verify backend registration. Then
**`n_gpu_layers` must be >0** (currently hardcoded `0`); choose how many layers/offload tensors
GPU keeps (all vs partial), fit GPU + RAM + KV, tune `n_batch`, `n_ubatch`, `n_ctx`, threads,
quantization, `kvType`, KV placement. **Only pinned CPU `GGML_NATIVE=OFF` does nothing for
Vulkan; merely writing Rust doesn't either.** 

### 12.2 No Rust part in this app; Rust wouldn't itself make tokens faster

Route **B** was chosen: **Kotlin + JNI + llama.cpp C++**. `MainActivity` → `RealEngine`
Kotlin → JNI `universal_llm.cpp` → llama.cpp. No Rust in `android-app`, `core-native`, or
JNI; **Route A (Rust `llama-cpp-2`) is deferred**, not used. No Rust rendering rewrite.

Tokenization, sampling, prompt prefill, transformer compute, KV cache, generated-token decode
are in **llama.cpp**. Kotlin/JNI token transport streams token **bytes**; `Utf8Accumulator`
repairs UTF-8 chunks; Compose renders text. Rewriting Kotlin/JNI/Compose in Rust wouldn't
accelerate llama.cpp. A Rust `llama-cpp-2` wrapper could call llama.cpp, but **speed only
changes if Vulkan (or another backend) is enabled + offloading + supported + faster on your
phone**, or if profiling finds a real bottleneck elsewhere. 

Correct speed test: **same model quant + prompt + `nCtx` + maxTokens + threads + phone +
warm/cold cache + same conditions**, A/B `GGML_VULKAN=OFF/ON`, report `prefillMs`, `decodeMs`,
`promptTokens`, `generatedTokens`, `tokPerSec`, total wall, TTFT, output equality, memory,
thermal. **No speedup is promised.** 

### 12.3 Image generation is **not supported**. SDXL / Stable Diffusion GGUF != LLM GGUF

This app accepts `*.gguf`, but not every GGUF file is supported. **Inference is
llama.cpp `generate` chat completion on language models whose `arch` + tensors + KV metadata
are supported by my pinned llama.cpp build.** It has no **Stable Diffusion v1.5**, **SDXL**,
**SDXL Lightning**, **Illustrious / WAI**, **Flux**, **Sana**, etc **image-diffusion pipeline**
(no UNet, VAE, CLIP scheduler + runtime, image output, `mmproj` vision sidecar for this app,
image display). 

**Explore** filters HF GGUF repos and can *list* `sdxl`, `sdxl_lightning`, `stable-diffusion`,
etc if HF has GGUF; **`GgufInspector` can read a generic GGUF container; that doesn't mean
llama.cpp can infer LLM KV or run image diffusion.** Downloads can place non-LLM GGUF in
Library; `loadModel` then refuses it. **KV cost unknown + Likely too large** on image files
is correct refusal, not merely "not enough RAM".

**Actual files checked on his phone** (debug `SMOKE_INSPECT`, since reverted; no loading):

| File | Size | Finding |
|---|---:|---|
| `stable-diffusion-v1-5-pruned-emaonly-Q8_0.gguf` | 1,763,578,176 B | `arch=null`; `kvCount=0`; no `blockCount`, key length, `head_count_kv`, KV; not LLM; `TooLarge`, `canLoad=false`; explanation **KV cost unknown** + **no architecture** |
| `sdxl_lightning_4step.q4_0.gguf` | 2,584,858,432 B | `arch=sdxl`; KV fields absent; **SDXL image-gen**; `TooLarge`, `canLoad=false`; **KV unknown**; not supported LLM |
| `WAI-NSFW-illustrious-SDXL-v110-Q4_K_S.gguf` | 1,491,773,408 B | SDXL image-gen family; KV fields absent; `TooLarge`, `canLoad=false`; **KV unknown**; not supported LLM |
| `Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf` | 629,246,976 B | `arch=clip`; **mmproj vision projection sidecar**, not base LLM; KV unknown; `TooLarge`, `canLoad=false` |

**Wording.** The actual user-facing **`TooLarge` label** in my app is `"Likely too large for
this phone"`. But `kvPerToken==null` returns `FitBadge.TooLarge`, `canLoad=false`,
explanation `"KV cost is unknown for this file, so it cannot be planned safely."`; warnings
add `"GGUF omits head_count_kv or the key length..."`, plus `"GGUF does not declare an
architecture"` when `arch` absent. **In short: `Likely too large` does not always mean RAM
too small; unknown KV + unsupported architecture + disk + speed + min-working + other
`tooLargeReason`s all map to `TooLarge`.** 

**Why SDXL in recommendation doesn't rescue it.** Explore `recommended` means **best
recommended quantization for an inspectable supported LLM GGUF**, not image-gen suitability.
`HfParsing.recommendedQuant` preference order is `Q4_K_M, IQ4_XS, Q4_K_S, Q5_K_M, Q3_K_M,
Q8_0, Q6_K, F16`; it returns a recommended group only when one exists. Unrecommended files
can still appear, sorted smallest-first for peeking; **`badge==null` means not inspected,
not recommended / not too large.** If no `recommended` quant exists, nothing is misleadingly
marked recommended. Image-gen GGUF won't become loadable because it's called `recommended`. 

**Which small model to check instead.** `SmolLM2-135M-Instruct-Q2_K.gguf`, **88,202,080 B**
(~84 MiB), `arch=llama`, `blockCount=30`, `keyLength=64`, `valueLength=64`, `headCount=9`,
`headCountKv=3`, `ctxTrain=8192`, `kvPerTokenBytes=12240`, `kvType=q8_0`, `modelClass=Dense`;
at AutoFit my planner returned `autoFitCtx=8192`, `kvBytes=100,270,080`,
`FitBadge.FullRamFit`, `canLoad=true`. **88 MB was downloaded + SHA-256 verified + loaded +
chatted in my app.** His phone also has `SmolLM2-135M-Instruct-Q2_K.gguf`. 

### 12.4 Ternary Bonsai check

**Correct repo/file names.** `prism-ml/Ternary-Bonsai-2-27B-gguf`, **Prism ML**, Apache-2.0;
repo has **model `assets/bonsai-logo.svg`** + **company logo `cdn-avatars...mEaEo0tgAYZn-NB6S-nuP.png`**;
mmproj `Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf`; base GGUFs `Q2_0`, `PQ2_0`, `PTQ1_0`,
plus `Q2_0` stock-compatible option in upstream README; **not `Q4_K_M`, `Q8_0`, `F16`.** 

**What I verified:** only **mmproj** currently on his phone; no base GGUF. Mmproj can't run
standalone; nothing downloaded because phone has insufficient free space. I read upstream
README. Facts (upstream, not tested in my app): ~27.36B total / 24.35B language + 2.54B
embedding/LM head + 0.46B vision; `arch=qwen35`; hybrid attention ~75% linear / ~25% full;
64 blocks + optional 27-block vision; **Q2_0** ~7.63 GB + says stock llama.cpp **b11556+**
with Hadamard activation runtime + apps must not be old builds that silently emit garbage;
**PQ2_0** ~7.21 GB + **PTQ1_0** ~5.95 GB + custom ternary hybrid-attention kernels in
**PrismML-Eng/llama.cpp fork**, rejected by stock. **My app pins stock `ggml-org/llama.cpp`
`v1.1.1`, commit `1579b02545274244eb159d204218d8dfab37baf0`, not PrismML-Eng fork; no
PQ2_0/PTQ1_0 support claimed; Q2_0 not tested + compatibility with my pinned version not
proven.** Even `Q2_0` requires enough phone storage + ~8GB-class RAM/planner AutoFit; my
planner would need to see KV + full tensor metadata + verify `arch`, and **TooLarge** can
still refuse. 262K training context doesn't mean it fits; my app caps AutoFit + uses planner
memory guardrails. No image/mmproj vision tower in my app. 

### 12.5 Company images in Explore (added + verified)

**`CompanyLogo`** in `android-app/.../ui/CompanyLogo.kt`, rendered in `ModelSummaryRow`
beside `model.name`. No contract change; no new Gradle pin; reuses existing OkHttp. 

* Find organization `org = repoId.substringBefore('/')`.
* Fetch public `https://huggingface.co/$org` HTML; extract organization image `<img src>`
  matching `cdn-avatars.huggingface.co`; fallback `cdn-thumbnails.huggingface.co`.
* Download + `BitmapFactory` PNG; `Image(contentScale=Crop)`. **Not HF token**; public image
  only. **Model repo `assets/bonsai-logo.svg` not used because SVG renderer not added.**
* **Cache** `imageUrls`, decoded `Bitmap`, `misses` per lowercase org in process; failed /
  offline / no image / malformed data / `OutOfMemoryError` -> initials; no crash. No disk
  cache; rotation reuses process cache; process death re-fetches; airplane mode shows cached
  image if present else initials. 
* No `ModelSummary` shape change; Friend contract intact. No image-gen feature accidentally
  added. 

**On device:** restored internet; installed latest debug; Explore searched `Ternary-Bonsai-
2-27B`; row `Ternary-Bonsai-2-27B-gguf`; **rendered Android `Image` with `content-description`
`Ternary-Bonsai-2-27B-gguf company logo`, not fallback letter**. Pure parser test verifies
Prism ML `cdn-avatars` `src`, `cdn-thumbnails` fallback + no-image `null`. 
*(Image pixels can't be inspected by this model; rendered image node + URL + decode path
verified.)*

**Source verification note:** earlier mistaken check inspected original `ui-project.zip`, not
returned `universal-llm-ui-engine-handoff.zip`; corrected. Earlier claimed KV mismatch was
corrected after reading returned `DefaultsScreen`, which uses `q8_0/q4_0/f16`. No accidental
placeholders. Temporary `SMOKE_INSPECT` was reverted. 

---

## 13. Automatic model-independent context compression

**Branch + merge:** `feature/auto-context-compression`; source `ContextCompressor.kt`;
native `Native.countPromptTokens`, JNI `countPromptTokens`, `NativeEngine.countPromptTokens`.
No `Engine` contract change; no extra model; no new per-model template.

### 13.1 Trigger + exact algorithm

Called automatically inside `RealEngine.generate`, before **`NativeEngine.generate`**, using
actual `LoadedModel.ctx`, model chat template + tokenizer, `outputReserve` (`maxTokens`, capped
to leave at least one prompt token; explicit `maxTokens` may be reduced if requested output
alone exceeds ctx-1). Trigger when `countPromptTokens(messages) + outputReserve > nCtx`, not a
guess. `nCtx` can still only be AutoFit or explicit `nCtx <= planner.autoFitCtx`. 

1. Return verbatim if `count + reserve <= nCtx`.
2. Keep all leading/current **system** messages verbatim if possible; keep latest current
   request verbatim if possible; keep **4 most recent prior non-system turns**; identify older
   history.
3. Replace older history with **lossy hierarchical summary**. Summarizer uses currently loaded
   LLM, `temperature=0`, `topK=1`, `topP=1`, `minP=0`, `repeatPenalty=1`, `maxTokens` chosen;
   no output tokens are forwarded. Summary instructions preserve facts, names, numbers,
   constraints, preferences, decisions, corrections, unresolved tasks, tool results; drop
   filler; no invention. 
4. `summarizeConversation` serializes roles + content. If serialized history doesn't fit one
   summarizer call, `splitTextIntoChunks` uses actual token counting + binary-search token-
   budgeted chunks, recursive **map-reduce**; per-chunk + combine summaries. 
5. If current content itself is oversized, `summarizeLongText` chunks + recursively summarizes
   it, preserving current `role` + replacing content with lossy summary. 
6. Check `fits` after each candidate. If summary still can't fit, `hardCompressCurrent` /
   `hardCompressSystem`; deterministic head+tail truncation marked `[compressed]`. Final backstop
   may lose arbitrary details. Native `trimToFit` remains last-resort backstop that would
   otherwise drop old turns; my pre-compression tries not to rely on it. 
7. If `NativeEngine.countPromptTokens` returns -1, generation returns `TokenEvent.Error`, not
   native overflow. If any summary attempt fails, use fallback; cancellation returns exactly
   `TokenEvent.Done(cancelled=true)`; no fake answer. 

### 13.2 What it does **not** do

- **No bigger `nCtx`.** Slider max **32,768**, app `MAX_CTX_CAP`, model `ctxTrain`, planner
  `autoFitCtx`, guardrail, `kvPerToken`, `kvBytes`, `minWorking`, KV type, RAM + flash + disk
  unchanged. **No context eviction inside an active KV cache; no RoPE rescaling; no Flash
  Attention; no KV quantization; no streaming chunked inference.** 
- **No perfect long context.** Summarization + recursive reduction is **lossy**. It can prevent
  overflow, but cannot preserve arbitrary details / answer "recall everything verbatim" / recall
  content discarded by earlier `trimToFit`. Retrieval / notes / RAG / external document tools
  would be separate. 
- **No bypass of phone hangs.** Qwen2.5-7B can hang / OOM / kill app because model weights +
  KV + app + OS exceed RAM, `nCtx` too high, `nBatch`, `nThreads`, `kvType`, CPU saturation +
  thermal + `minWorking`, or **incomplete / incompatible GGUF shards / unsupported quantization
  + architecture**; `.part`, not complete model, can't load. Planner `TooLarge`, `canLoad=false`
  or `minAutoFitCtx` refusal can't be bypassed; reduce `nCtx`, choose smaller quant / model,
  `q4_0`, eject + reload, relieve memory, free disk, don't run alongside image gen / apps. 
- **Qwen2.5-7B not reproduced in my checks.** His phone has incomplete
  `qwen2.5-coder-7b-instruct-q4_0-00001-of-00002.gguf.part` + insufficient free space; no
  complete supported 7B + memory safety. We verified logic + tests, not 7B speed or hang fix. 
- **CPU main + Vulkan separate.** `main` remains CPU. `experiment/vulkan-gpu` only offers
  untested GPU acceleration. Context compression doesn't require GPU. 

### 13.3 Tests + separate branches

`ContextCompressorTest` +4. **186 / 186** after the 2026-12-12 fixes; `assembleDebug`, `assembleRelease`, `testDebugUnitTest`;
release `zipalign`, `apksigner`, `SMOKE_*=0`. Actual JNI C++ + Kotlin compiled. We did **not**
run 7B + measure speed; pure unit tests use injected `countTokens` + `summarize`, not a real
summarization-quality benchmark. 

```text
main                       feature/auto-context-compression merged; CPU intact
experiment/vulkan-gpu      pushed; GGML_VULKAN=ON + n_gpu_layers=-1; device build crashes; no merge
```

---

## 14. Context-slider + output-limit fixes, and refused features (2026-12-12)

### 14.1 Library context slider (root cause + fix)

**Symptom.** The "Context window for next load" slider jumped back / reset when the user
switched tabs or rotated, and the thumb did not follow the finger.

**Root cause.** The selection was `rememberSaveable` state inside the Library composable, so
leaving the tab destroyed it. The old control also had 127 discrete steps of ~252 tokens,
which is why only odd values such as 1,772 or 21,680 could be selected; the thumb snapped to
the nearest tick instead of tracking.

**Fix.** Selection now lives in the Activity-scoped `LibraryViewModel`
(`autoFitContext`, `contextLength`), so tab switches and configuration changes keep it.
`chooseCustomContext` selects Custom; `roundContextTokens` clamps to **512..32,768** and
rounds to a **64-token** grid; the track is continuous; preset chips are 2k/4k/8k/16k/32k.
The requested value is still capped by the planner's measured `autoFitCtx` at load time.

**On-device evidence (release APK, realme RMX3990, 2026-12-12).**
`uiautomator` shows the preset chips and `21,760 tokens requested` after tapping the track
(`21,760 % 64 = 0`), the same value after switching to Chat and back, and the planner refusal
`Requested context 21760 exceeds the 8192-token AutoFit limit` for SmolLM2-135M. Selecting the
4k preset loaded successfully at `4,096 ctx` (4 threads, batch 256, 199 ms).

### 14.2 Output cap: default and visibility

**Symptom.** Answers seemed to stop mid-sentence and users could not tell why.

**Fix.** `ModelDefaults.maxTokens` / `SamplerParams.maxTokens` default **512 -> 2048**. The
chat sampling sheet has an explicit **Max output tokens** slider (128..16,384, rounded to 128,
capped by the loaded context). Native `generate` now reports `hitOutputLimit`, set only when
decode ended because `generatedTokens == maxTokens`; it is threaded through
`NativeEngine.GenStats`, `GenerationStats.hitOutputLimit`, and `ChatViewModel`. The UI then
shows `Stopped at the N-token output limit. Raise Max output tokens in the chat settings.`
EOS, user cancel, and sink errors do not set it.

**On-device evidence.** Sampling sheet showed `Max output tokens: 2048` by default. After
dragging it to 128 and asking `Count the numbers from 1 to 500`, generation ended mid-word
with the exact status `Stopped at the 128-token output limit. Raise Max output tokens in the
chat settings.` (`uiautomator` dump, release APK).

### 14.3 Tests + build

**186/186** host tests (`ContextWindowSelectionTest` +3 for 64-token rounding/clamping;
existing suites unchanged). `testDebugUnitTest`, `assembleDebug`, `assembleRelease` pass;
`zipalign -c -P 16 4` exit 0; `apksigner verify` exit 0; release manifest `SMOKE_*` entries 0;
release `.so` still CPU-only (`GGML_VULKAN=OFF`, `n_gpu_layers=0`), NEON/DOTPROD/FP16.

### 14.4 Vulkan experiment result (not merged)

The branch now **builds** (host MinGW-w64 + `vulkan.hpp` headers + `glslc` + manual
`SPIRV-Headers` config), but loading **crashes on the test phone before any layer runs**,
including with `n_gpu_layers=1`:

```text
llama_prepare_model_devices: using device Vulkan0 (Adreno (TM) 710) - 7669 MiB free
Fatal signal 11 (SIGSEGV), fault addr 0x0, in DefaultDispatch
  #01 vk::Device::getBufferAddress<...>   (vulkan_funcs.hpp:9370)
  #02 ggml_vk_create_buffer_device        (ggml-vulkan-buffers.cpp:229)
  #03 ggml_vk_init_iq_grids
  #05 ggml_backend_vk_host_buffer_type
  #06 llama_model_base::load_tensors
```

**Corrected root cause (host probe, 2026-12-12).** The earlier note here called this a
"driver compatibility failure." That was **wrong**; a direct Vulkan probe on the phone shows
the driver is fine:

```text
device: Adreno (TM) 710  apiVersion=1.1.128          # the *device* is Vulkan 1.1
extensions: 90, VK_KHR_buffer_device_address=YES
core name vkGetBufferDeviceAddress    : NULL         # always, even with BDA enabled
ext  name vkGetBufferDeviceAddressKHR : NON-NULL      # when the extension is enabled
vkGetBufferDeviceAddressKHR -> 0x4000028000  (NON-ZERO, BDA WORKS)
```

So the Adreno 710 implements buffer-device-address correctly, but only under the
extension entry point `vkGetBufferDeviceAddressKHR`, because it is a **Vulkan 1.1** device.
ggml's `ggml_vk_instance_init` checks `vkEnumerateInstanceVersion` (the *loader* reports
1.4.0) instead of the physical device's `apiVersion` (1.1.128), so it thinks core Vulkan 1.2
is present and calls the 1.2-core `vkGetBufferDeviceAddress`. That symbol is null on a 1.1
device -> indirect call to 0x0 -> SIGSEGV in `ggml_vk_create_buffer_device`. It also never
enables `VK_KHR_buffer_device_address`, which is required on 1.1. This is a **ggml software
bug on Vulkan-1.1 devices, not a broken GPU driver**. It is fixable in ggml by enabling the
extension and resolving the `KHR` entry point when the device is < 1.2; that patch has not
been built or benchmarked yet, so `main` stays CPU-only and no speedup is claimed.

**Clean-install re-test (requested after a suspected stale APK).** Uninstalled the app
completely, installed the Vulkan APK fresh, and pushed the official
`unsloth/Qwen3.5-0.8B-GGUF` `Qwen3.5-0.8B-Q4_K_M.gguf` (532,517,120 B,
SHA-256 `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`). The app launched,
then crashed at 6 s in the **same** stack (`vk::Device::getBufferAddress` -> 
`ggml_vk_create_buffer_device` -> `ggml_vk_init_iq_grids` -> `load_tensors`). There was no
prefill and therefore no Vulkan prefill/decode number. The **same model on the CPU release
build loads (30,976 ctx) and generated a reply**, so the failure is the Vulkan symbol-resolution
path, not the APK installation or the GGUF file.

**GPU tiering reality.** Android phones are UMA: the Adreno GPU has no separate VRAM pool to
migrate layers into. llama.cpp assigns tensors with `n_gpu_layers`; it does not dynamically
move layers between GPU, RAM, and storage mid-generation. Storage "streaming" is the existing
mmap + page-cache path, not a managed tier.

### 14.5 Image generation (refused, not implemented)

SD1.5/SDXL GGUFs that users tried (`stable-diffusion-v1-5...Q8_0`,
`sdxl_lightning_4step.q4_0`, `WAI-NSFW-illustrious-SDXL...Q4_K_S`) are diffusion models, not
LLMs. The planner correctly refuses them: no LLM KV metadata / unsupported architecture ->
`kvPerToken=null`, `canLoad=false`, `TooLarge` planning outcome. The pinned llama.cpp text
engine cannot execute them. A separate runtime (for example `stable-diffusion.cpp`) plus its
own native lib, model loader, and UI would be required; none of that is in this repo or
claimed to work. `mmproj` files alone are vision projectors, not base models.

### 14.6 Uninstall behaviour

Models live in internal `filesDir/models` (and optionally app-specific external storage).
`android:allowBackup="false"` and no cloud copy means **uninstalling the app deletes all
downloaded models**; reinstalling starts empty. `adb install -r` normally preserves data, but
switching between differently-signed or debug/release packages can clear app data - re-check
the Library after any such install.

### 14.7 Honest gaps

* Vulkan crashes on this device because ggml resolves the Vulkan-1.2-core `vkGetBufferDeviceAddress`, which is null on the phone's Vulkan-1.1 driver; a host probe proves the driver's `vkGetBufferDeviceAddressKHR` works and returns `0x4000028000`. It is a fixable ggml symbol/version-check bug, not yet patched or benchmarked; no other phone was tested.
* Slider persistence was verified across tab switches; rotation uses the same ViewModel but
  was not separately re-tested after the final build.
* The output-limit test used SmolLM2-135M at 4k context; larger models were not re-run after
  the debug/release reinstall (their model files had been removed from the test phone).
* Image generation and true GPU/RAM/storage tiering remain unimplemented.
---

## 13. v2 E1 - MoE pin inspection (2026-12-12)

Research branch `v2-e1`, debug build with an E1-only harness: `SMOKE` accepts
`--ez dumpNodes true` (logs every unique graph node via `llama_context_params::cb_eval`),
`--ez noRepack true` (`model_params.use_extra_bufts = false`), and `--ei nCtx N`;
`SMOKE_INSPECT` dumps expert-pool vs hot-set bytes by GGML type and the tensor names of chosen
blocks. All on RMX3990 (`e3e8175b`).

### 13.1 Model

`OLMoE-1B-7B-Instruct-Q4_K_M.gguf`, 4,213,513,024 B, `arch=olmoe` (supported:
`LLM_ARCH_OLMOE`, llama-arch.cpp:83), 64 experts, top-8, 7.0B total / 1.3B active.

### 13.2 Router node names in the pinned build (`1579b025`)

844 unique nodes for a 15-token prefill. Per MoE layer `N`, the observed chain is:

```text
ffn_moe_logits-N    MUL_MAT     f32 ne=[64,15,1,1]
ffn_moe_probs-N     SOFT_MAX    f32 ne=[64,15,1,1]
ffn_moe_argsort-N   ARGSORT     i32 ne=[64,15,1,1]
ffn_moe_topk-N      VIEW        i32 ne=[8,15,1,1]     <- selected expert ids
ffn_moe_weights-N   GET_ROWS    f32 ne=[1,8,15,1]
ffn_moe_gate-N      MUL_MAT_ID  f32 ne=[1024,8,15,1]
ffn_moe_up-N        MUL_MAT_ID  f32 ne=[1024,8,15,1]
ffn_moe_swiglu-N    GLU         f32 ne=[1024,8,15,1]
ffn_moe_down-N      MUL_MAT_ID  f32 ne=[2048,8,15,1]
ffn_moe_weighted-N  MUL         f32 ne=[2048,8,15,1]
ffn_moe_out-N       ADD         f32 ne=[2048,15,1,1]
```

Match pattern for the streamer: `ffn_moe_topk-<il>` (ids) and the `ffn_moe_*_MAT_ID`
boundary. The design's "zero router nodes matched" hard-fail does not trigger on this pin.

### 13.2b Arch support for the Inkling task

`inkling2_loop` is present in the pin (`LLM_ARCH_INKLING2_LOOP`, llama-arch.cpp:193), so the
gate-zero answer is YES; no pin bump is needed. The 8.49 GB model was NOT downloaded (the
user stopped it at 697,053,184 B and the partial was deleted).

### 13.3 Repack A/B (the landmine)

Protocol: fresh process, ctx 512, Q8_0 KV, FA auto, 4 threads, prompt 15 tokens, `maxTokens 1`.

| Metric | repack ON (default) | repack OFF (`-nr`) | delta |
|---|---|---|---|
| load wall | 16,264.9 ms | 3,591.2 ms | -12.7 s |
| RssAnon at load | 1,636,884 kB | 106,896 kB | **-1,529,988 kB (~1.46 GiB)** |
| RssFile at load | 151,424 kB | 2,702,840 kB | +2,551,416 kB |
| RssAnon after 1 token | 3,043,848 kB | 100,608 kB | **-2,943,240 kB (~2.81 GiB)** |
| RssFile after 1 token | 65,212 kB | 2,493,548 kB | +2,428,336 kB |
| major faults | 593,824 | 40,456 | -553,368 |
| read_bytes | 7,719,002,112 | 8,001,212,416 | ~same |
| prefill 15 tok | 3,690.6 ms | 3,665.8 ms | ~same |
| decode 1 tok | 206.8 ms | 836.0 ms | noisy, 1 token only [U] |

**Finding: repack copies the expert tensors into anonymous memory.** With repack on, anon
grows to ~2.9 GiB for a 4.2 GiB model while file-backed pages nearly vanish - the expert pool
becomes un-evictable anon, which kills streaming. With repack off, anon stays ~100 MB and the
weights remain reclaimable mmap. Streaming therefore requires repack disabled, exactly as the
design feared. Single-token decode timing is not evidence either way for the >10 % decode-cost
question.

Prefill of 15 tokens costs ~3.67 s in both: ubatch 15 already touches the whole expert pool,
so read_bytes is ~8 GB for one prompt chunk - the prefill-union problem is real on OLMoE too.

### 13.4 E2 - router trace replay and hit-rate curve (OLMoE)

Trace: 144 decode tokens (2,289 layer visits) captured with `traceMoe`, repack off, ctx 512,
written by `moeTraceCallback` from `ffn_moe_topk-<il>` (strided read). Slice = one
(layer, expert) = 3,809,280 B (expert pool 3,900,702,720 B / 1,024). Simulator: EWMA heat
(tau 2,000 tokens), pin set = top-K every 64 tokens with 1.25x hysteresis; temporal
speculation = previous token's experts of the same layer in 25 % of the slots.

| cache | K slices | LRU | heatmap | heatmap+temporal |
|---|---|---|---|---|
| 100 MB | 26 | 0.059 | 0.103 | 0.109 |
| 200 MB | 52 | 0.072 | 0.168 | 0.183 |
| 300 MB | 78 | 0.072 | 0.205 | 0.229 |
| **450 MB** | 118 | 0.072 | 0.258 | **0.283** |
| 600 MB | 157 | 0.433 | 0.301 | 0.327 |
| 800 MB | 210 | 0.477 | 0.338 | 0.372 |
| 1,000 MB | 262 | 0.564 | 0.368 | 0.400 |
| 1,500 MB | 393 | **0.724** | 0.431 | 0.454 |
| 2,000 MB | 525 | 0.824 | 0.477 | 0.608 |
| 3,000 MB | 787 | 0.932 | 0.544 | 0.704 |

Findings. The 0.7 bar needs ~1.5 GB of cache with plain LRU (or ~3 GB with
heatmap+temporal); at the design's 0.45 GB cache the best policy reaches h = 0.283, far
below it. Heatmap+temporal beats LRU only below ~1 GB; above that LRU wins because a large
LRU retains the pool while the pin set churns. So on this device the 2 tok/s claim is not
supported and gpt-oss-20b stays honestly labelled HeavyOffload at ~0.8-1.2 tok/s.
Caveats: 144-token trace (short for tau = 2,000), OLMoE (16 layers x 64 experts) not
gpt-oss (24 x 32), simple policy implementations.

### 13.5 Repack-off decode cost (the open E1 question)

Same prompt, 32 tokens, OLMoE, ctx 512, fresh process each:

| | load | RssAnon at load | decode | tok/s |
|---|---|---|---|---|
| repack ON | 14,590.0 ms | 1,702,652 kB | 3,727.16 ms | 8.59 |
| repack OFF | 3,606.0 ms | 72,936 kB | 6,733.06 ms | 4.75 |

Repack-off costs ~45 % decode on this model, well past the design's 10 % line - but
repack-ON only wins because it caches the expert pool in anon (~3.5 GB during generation),
which is exactly what streaming cannot afford; 128-token repack-ON runs did not complete.
This is a product decision to surface: repack-off for streaming, repack-on for resident.

### 13.6 Inkling 2 Mini (UD-IQ2_XXS) - measurement run (2026-12-12)

Gate zero: `inkling2_loop` IS supported by the pin (`LLM_ARCH_INKLING2_LOOP`,
llama-arch.cpp:193), so no pin bump was needed. File `Inkling-2-Mini-UD-IQ2_XXS.gguf`
from unsloth/Inkling-2-Mini-GGUF, 8,486,237,632 B (verified byte-for-byte after a
first truncated copy).

**Header (SMOKE_INSPECT).** `arch=inkling2_loop`, 744 tensors, 8,474,257,664 tensor bytes.
The file uses Q2_0, which our parser rejected until the 0..43 type-range fix (ggml type
42). Expert pool (all `*_exps` tensors): **7,251,316,736 B** - Q2_0 1,624,375,296;
NVFP4 1,337,720,832; IQ2_XXS 1,226,244,096; IQ2_XS 1,178,468,352; IQ2_S 1,088,225,280;
IQ1_S 796,262,400; F32 20,480. Hot set (everything else): **1,222,940,928 B** - IQ4_XS
492,106,752; Q8_0 383,219,712; F32 147,523,584; Q6_K 99,912,960; Q5_K 50,890,752;
Q4_K 37,324,800; IQ3_XXS 8,128,512; BF16 3,833,856. Every block carries `loop_*`
control tensors (`loop_q/k/v/ffn_ctrl_down|forget|gain`, `loop_msg_query`); blocks 11 and
17 are full-attention blocks (41 tensors, extra `attn_*_inp_norm`/`*_conv_proj`).

**Loop-node check.** Single-token decode traced: 1,344 visits = 28 tokens x 48 layers,
every layer's `ffn_moe_topk-<il>` fires exactly **once per token** (decode pass is a
strict 0..47 sequence). Looped layers do not re-enter the topk node under the same name,
so loop reuse needs no special naming case; the loop is driven inside a block by its
`loop_*` tensors.

**Repack A/B, ctx 4096, prompt 27 tok, 1 token** (RssAnon at load / after token):

| | load | anon at load | anon after token | read_bytes |
|---|---|---|---|---|
| repack ON | 9,611.3 ms | 1,017,012 kB | 645,784 kB | 32,678,133,760 |
| repack OFF | 7,400.4 ms | 515,400 kB | 123,240 kB | 48,606,265,344 |

Repack costs ~0.5 GB anon here (less than OLMoE's 1.5-2.9 GB, consistent with only part
of the expert pool being repacked), and repack-off reads more from flash (48.6 vs 32.7 GB
for the same 28-token work).

**Single-token baseline, ctx 512:** load 7,478.9 ms; prefill 20,002.6 ms for 27 tok
(1.35 tok/s); decode 5,046.6 ms (0.198 tok/s); 42,775 major faults; 16,618,729,472 B read.

**Benchmark (ctx 4096, repack off, app SMOKE harness; device `e3e8175b`):**

| Run | prompt | prefill | decode | tok/s | read_bytes | majflt (delta) |
|---|---|---|---|---|---|---|
| 384 tokens generated | 35 | 12,326.5 ms | 312,743.0 ms | **1.228** | 403,094,515,712 (~1.05 GB/token) | 1,008,471 (~2,626/token) |
| ~1K prompt (630 tok), 1 token | 630 | **129,376.0 ms (4.87 tok/s prefill)** | 2,260.0 ms | 0.442 | 433,400,197,120 | 2,901,459 (cumulative) |

Load for the 384-token run: 7,475 ms, ctx 4096; RssAnon 516,600 kB, RssFile 2,797,424 kB.
After generation: rss 2,880,304 kB (anon 85,744 + file 2,781,976). MemAvailable floor was
not sampled during the run `[U]`.
Decode 1.23 tok/s is inside the expected 1-2.5 tok/s band that was pre-registered for a
streamed model before E2, and the output is coherent (haiku sequence, PASS).

---

## 14. v2 Pillar 3 prototype (deterministic context compaction) - 2026-12-12

Branch `v2-pillar3`. Host-side Kotlin only, behind no UI: `engine/compression/Compression.kt`
(models + `DeterministicContextCompressor`), `CompressionStateCodec.kt` (persistence),
`CompressionGatesTest.kt`. Spec: `Pillar 3 compaction spec.txt` (authority).

**Host tests: 192/192 green** (189 prior + 3 new gate tests).

Acceptance gates on the planted corpus (`nCtx` 8,192, 34 turns, 282 candidates):

| Gate | Required | Measured |
|---|---|---|
| Constraint recall@600 | >= 0.90 | **1.00 (8/8)** |
| Code signature recall | >= 0.95 | **1.00 (5/5)** |
| Supersession accuracy / stale rendered | 1.00 / 0 | **1 edge (Vulkan->OpenCL), 0 stale** |
| Token cap violations | 0 | **0 (487 rendered tokens)** |
| No compression loop | second pass idle | **NotNeeded** |
| Determinism (I7) | byte-identical | **identical** |
| Persistence round-trip | state == decoded | **equal** |
| Selection p95 < 5 ms (device) | device gate | **not measured on device**; host selection 83 ms cold JVM (`[U]`) |

Deviations from the spec (all recorded, none silent): the retained-tail rule that never
splits a user/assistant pair is not enforced; superseded items are counted but only current
items are persisted in the block; cue matching uses compiled word-boundary regexes instead
of an Aho-Corasick automaton (same result, simpler); section redistribution is a two-pass
approximation of 6.2 rather than the exact demand-proportional allocator.

### 14.1 Device latency gate (measured 2026-12-12)

`SMOKE_COMPRESS_LATENCY` on RMX3990: 600 turns, 15 runs, warm process, block 391 tokens.

```text
COMPRESS p50=94 ms p95=151 ms max=151 ms all=[81,86,88,88,88,89,89,94,96,97,97,98,101,117,151]
```

**Gate (p95 < 5 ms) FAILS by ~30x.** Host JVM was 83 ms, so this is not an emulator/JIT
artifact. The hot spot is supersession: `applySupersession` is O(n^2) over the capped pool
(282 candidates) and recomputes `anchors()` - two regex scans - for every pair. Next step
before any UI wiring: precompute anchors once per candidate and invert-index them, then
re-measure; then the scoring stage if needed. The 34-turn planted corpus is also being
extended to an adversarial one.

### 14.2 Supersession optimization and re-measure (2026-12-12)

Anchors are now computed once per candidate and inverted-indexed, so a correction only
compares against units sharing an anchor (removes the O(n^2) pair scan). 192/192 tests green.

Re-measured on RMX3990 (same 600-turn harness): `p50=96 ms p95=146 ms`
(all=[82,83,86,86,87,92,93,96,100,107,109,112,118,132,146]) vs `p50=94 p95=151` before.
**The optimization did not move the number** -> supersession was not the hot spot; the earlier
diagnosis was wrong. The remaining cost scales with the capped candidate pool (~2,000 units at
this conversation length) and needs a real profile before touching the 5 ms gate. Per the
project rule, the gate is revisited with data only after that profile, not moved in advance.

### 14.3 Latency profile and scoring fix (2026-12-12)

Per-stage `nanoTime` split (600 turns, warm, 15 runs) before the fix:
`{score=65, supersede=16, sections=1, select=5, render=9}` ms -> **scoring was dominant**
(the O(n^2) supersession hypothesis was wrong). Scoring did one `ln()` per term per candidate
twice (max pass + map pass) plus a per-candidate list sort and a regex entity count.

Fix: idf cached once per call, tfidf evaluated once per candidate, cue max without allocation,
entity count precomputed at index time. After:

```text
COMPRESS p50=49 ms p95=62 ms all=[35,37,43,45,47,48,48,49,51,51,52,53,54,58,62]
lastStages={score=6, supersede=16, sections=6, select=9, render=11}
```

p50 97 -> 49, p95 146 -> 62. 192/192 host tests green. No single stage dominates any more;
the gate decision (>5 ms) is now a policy question to settle with this data, not a profiling gap.

### 14.4 Gate proposal evaluation (2026-12-12)

Proposal under test: trigger p95 <= 100 ms at 600 turns, per-turn incremental indexing
<= 5 ms, bounded growth to 2,000 turns. Measured on RMX3990 (15 trigger runs each, indexing
over the first indexing pass):

| turns | index p50 | index p95 | index max | trigger p50 | trigger p95 | trigger max | last stages |
|---|---|---|---|---|---|---|---|
| 600 | 1.86 ms | 2.49 ms | 4.42 ms | 48 ms | **63 ms** | 63 ms | score 5, supersede 13, sections 2, select 8, render 10 |
| 2,000 | 1.61 ms | 1.96 ms | 12.90 ms | 90 ms | **121 ms** | 121 ms | score 7, supersede 29, sections 2, select 3, render 27 |

**Verdict: 2 of 3 hold.** Per-turn indexing holds comfortably (p95 2.49 / 1.96 ms vs 5 ms).
Trigger p95 holds at 600 turns (63 ms) but **misses the 100 ms proposal at 2,000 turns
(121 ms)**. Growth is sublinear (1.9x p95 for 3.3x turns; the candidate pool is capped), but
the bound as written does not hold. The two stages that grew are supersede (13 -> 29 ms) and
render (10 -> 27 ms) - render includes the re-render loop that drops items one at a time until
the block fits, which is O(n^2) in the number of dropped items. Next fix if the gate is
adopted: single-pass render with a proportional drop, then supersede.

### 15. Reasoning throttle hook (2026-12-12)

`engine/reasoning/Reasoning.kt`: `ReasoningEffort { DEFAULT, OFF, LOW, MEDIUM, HIGH }`,
`ReasoningMechanism { TEMPLATE_ONOFF, TEMPLATE_LEVELS, TOKEN_BUDGET }`,
`ReasoningCapability(mechanism, supportsLevels, source)` and
`ReasoningCapabilityDetector` - detection reads the chat template (and optional metadata),
never the model name: `reasoning_effort` -> levels, `enable_thinking` -> on/off, a bare
`think` marker -> budget, unknown -> budget with `source=unknown`. `thinkBudget`:
DEFAULT -1, OFF 0, LOW 128, MEDIUM 512, HIGH 2048.

Wiring: `SamplerParams.reasoningEffort` (contract, additive, default preserves behaviour)
-> `NativeEngine.Params` -> `paramsJson.reasoningEffort` -> native `GenConfig`.
Native `generate`: OFF + a template containing `enable_thinking` appends ` /no_think` to the
last user turn (Qwen3/Qwen3.5 style); the think-open/close tokens are found in the vocabulary
and the think block is force-closed at the budget with the vocabulary's own close token,
decoded into the KV - never a truncated token. `Native.chatTemplate()` feeds the detector.

Tests: 199/199 host (6 new: on/off, levels, bare marker, unknown, metadata, budget mapping).

Device benchmark, Inkling, ctx 1024, maxTokens 32, greedy:

```text
LOW: prompt=36 generated=32 prefill=13,818.5 ms decode=29,934.5 ms tokPerSec=1.069
     text: "The capital of France is Paris.<|im_end|>..."
```

LOW answered directly and coherently. The DEFAULT run's stats line was lost from the logcat
ring buffer before it could be read (its text stream began with a think block), so the
DEFAULT-vs-LOW numbers are incomplete `[U]` and must be re-run.

### 14.5 Render batch-drop + 2,000-turn re-measure; reasoning DEFAULT vs LOW

Render fix: the cap loop now batch-drops by the estimated overage/average instead of one item
per re-render. 199/199 host tests green.

Re-measure at 2,000 turns (same harness, 15 runs):
`p50=96 ms p95=221 ms` all=[84,86,86,88,88,90,91,96,98,111,112,124,134,155,221]
stages={score=12, supersede=33, sections=5, select=4, render=27}

The previous run was p50 90 / p95 121 with render 27. Render did not change, so the batch-drop
did not address the cost, and the p95 difference is run-to-run variance (p50 barely moved,
96 vs 90). **The adopted 2,000-turn gate (<=150 ms) is therefore NOT robustly met**: two runs
measured 121 and 221 ms. The 600-turn gate (<=100 ms) is met (63 ms). Next: reduce supersede
and render, or cap the pool lower, then re-measure with more runs.

Inkling DEFAULT vs LOW (ctx 1024, maxTokens 32, same prompt, log capture fixed):

| effort | prefill | decode | tok/s | text |
|---|---|---|---|---|
| DEFAULT | 14,157.5 ms | 29,923.4 ms | 1.0694 | "The capital of France is Paris.<|im_end|>..." |
| LOW | 15,713.3 ms | 30,958.2 ms | 1.0337 | same |

Neither run emitted a ` thinking` block, so **no mechanism fired**: DEFAULT has no budget, and
LOW's 128-token budget never engaged because Inkling's reasoning appears as plain
"Thinking Process:" prose rather than think-delimited tokens. Token-budget enforcement cannot
detect that; capability detection should treat a template with no think markers as
"budget unavailable" and say so to the UI. Both answers were coherent and identical
(PASS on correctness, no measurable effect from LOW).

### 16. Template-kwargs plumbing (2026-12-12)

**Spike decision: link llama.cpp's common chat machinery.** Evidence: `chat.cpp` already
depends on jinja, peg-parser, auto-parser, json-schema, sampling, parsers and common.cpp, so a
"minimal subset" is most of common anyway; `common_chat_templates_inputs` already carries
`tools`, `tool_choice`, `parallel_tool_calls`, `enable_thinking` and
`chat_template_kwargs` (which is how `reasoning_effort` reaches any family's template) - so it
also unblocks the tool-calling tier. Pin-bump risk: none (same pin, build flags only).
Rendering Jinja ourselves was rejected: no tools support and a large correctness surface.

Cost: `LLAMA_BUILD_COMMON=ON`, link `llama-common`, add `common` to the include path.
APK size delta: **74,135,248 -> 77,154,707 B (+3,019,459 B, +2.88 MiB)**.

`applyChatTemplate` now uses `common_chat_templates_init/apply` (cached per model) with
effort kwargs - DEFAULT passes nothing, OFF sets `enable_thinking=false` +
`reasoning_effort=none`, LOW/MEDIUM/HIGH set `reasoning_effort` - and falls back to the C API.
The `/no_think` text injection was removed (OFF is now a real template kwarg).

Inkling re-run (ctx 1024, maxTokens 48, same prompt):

| effort | prompt tokens | decode | tok/s | result |
|---|---|---|---|---|
| DEFAULT | 25 | 42,818.9 ms | 1.121 | reasoned in prose; did NOT reach the answer within 48 tokens |
| LOW | 36 | 43,604.6 ms | 1.101 | direct coherent answer |
| HIGH | 36 | 42,433.7 ms | 1.131 | direct coherent answer |

Effort now demonstrably reaches the template (prompt token counts differ, DEFAULT reasons and
LOW/HIGH answer directly). LOW and HIGH are not yet distinguishable at this cap - the template's
effort float differs, but 48 tokens is too short to show it; a longer cap is needed to grade
the levels. 200/200 host tests green.

### 17. Streamed tier in the planner (2026-12-13)

The resident budget no longer decides a streamed model's fate. A separate streamed
evaluation uses the pinned working set (`fixed` Hot tensors + KV at min ctx + overhead)
against MemAvailable minus the 320 MiB watchdog floor (`STREAMED_FLOOR_BYTES`). TooLarge
only when streamed fit also fails (or arch/storage); the 2 tok/s-class speed estimate no
longer refuses a streamed model. Badge is HeavyOffload with `speedClass` and
`requiresConfirmation`; AutoFit may hold at the minimum context when the streamed tier fits.

- Plan JSON adds `streamedFit`, `streamedMarginBytes`, `speedClass`, `requiresConfirmation`.
- Tests: Inkling numbers (hot 1.22 GB measured, pool 7,251,316,736 B, 2.2 GB available) pass
  at the Balanced guardrail (Off not required); the same model at 1.4 GB refuses; a 7B at
  1.2 GB refuses. 206/206 host tests.
- Device (UI only, no bypass): Inkling loaded from Library at Balanced - "Loaded", 2,048 ctx,
  4 threads, batch 256, **load 11,665 ms** - with the streamed-tier explanation shown. The
  Chat send in that run did not register input (composer stayed empty), so no UI decode
  figure was produced; Inkling's measured 1.228 tok/s comes from the earlier harness run.
  No confirmation dialog is rendered by the UI yet (`requiresConfirmation` is only in the plan JSON).
