# HANDOFF.md — Universal Offline LLM Engine

**Last updated:** 2026-12-11
**Current milestone:** S0 complete (PASS) — M1 not started.
**Owner of this track:** engine (Track E, BUILD_SPEC §12B). UI screens are Track U and out of scope here.

---

## 0. TL;DR

| Item | Result |
|---|---|
| S0 spike (§11) | **PASS** — a 4.36 GiB model loads and generates on an 8 GB phone with ~2.7 GB available, at **0.20 tok/s**, RSS 3.35 GiB < file size |
| MemTotal (8 GB variant confirmed) | **7,591,252 kB = 7.24 GiB** |
| Control 0.5B Q4_K_M | **34.0 tok/s** decode, 795 MiB peak RSS |
| 7B negative control (`-lm none`) | **Killed during load** — MemAvailable collapsed to 163 MB |
| Test device | realme 14 Pro Lite 5G (RMX3990), Snapdragon 7s Gen 2, Android 16 |
| Toolchain | SDK 36 / NDK 29.0.14206865 / CMake 3.22.1 installed; Gradle+AGP+llama.cpp pin pending (M1) |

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

1. **Repack A/B not done** (`-nr` vs default): affects anon overhead by an unknown amount.
   Do it in M3, not now.
2. **`llama-cli` silence** in the Termux package is unexplained; harmless for S0, but if the M1
   build shows the same behaviour it means something real (log sink / buffering) and must be
   understood before shipping logging.
3. **No sustained/thermal run yet.** M2's acceptance requires sustained (not burst) tok/s after
   1–2 min. The 0.5B number above is a burst figure.
4. **Storage-location benchmark (three-way)** is an M2 acceptance item, not done.
5. **`/proc/self/io` readability inside the *app*** is still unverified (M3). It read fine from
   Termux today, which is a good sign but not the same uid/SELinux domain.

---

## 4. Next: M1 (workspace and build chain)

Per §12, M1 does not start until S0 passes — **S0 has passed**, so M1 is unblocked. Order:

1. Create the §3 repo layout: `core-native/` (llama.cpp submodule at a pinned commit + `jni/` +
   `CMakeLists.txt`), `android-app/` (Gradle, app module, `Native` class, debug-only
   `SmokeTestReceiver`).
2. Pin AGP / Gradle / Kotlin / JDK 17; record in VERSIONS.md; do not bump later.
3. Build llama.cpp for `arm64-v8a` in **Release `-O3`** with fp16 enabled, `c++_static`.
4. JNI `version()` first; minimal app that loads the library and logs the version.
5. Acceptance evidence for HANDOFF: host JVM tests, `assembleDebug` APK, version in logcat,
   `llvm-readelf` LOAD alignment + `zipalign -c -P 16`, `build.ninja` showing `-O3`, `.so` size,
   and first clean native wall time.
6. Then §11 step 4's remaining item: try upstream's `llama.android` example as the starting
   point before writing any custom JNI beyond `version()`.
