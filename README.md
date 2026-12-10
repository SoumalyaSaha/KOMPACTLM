# KOMPACTLM — universal offline LLM engine for Android

Runs GGUF models fully offline on an arm64 Android phone. Weights are `mmap`'d
read-only from the GGUF file and paged in by the kernel, so models larger than
RAM still load — they just stream from flash and run slowly.

This repository is the **engine track** (BUILD_SPEC §12B). The UI screens are a
separate track built against the `Engine` interface in §12B.

## Status

| Milestone | State |
|---|---|
| S0 spike (device feasibility) | **PASS** — see [HANDOFF.md](HANDOFF.md) |
| M1 workspace + build chain | **DONE** — APK installs, JNI reports llama 1.1.1, 16 KB aligned, `-O3` |
| M2 inspector / engine / eject | not started |
| M3 planner / profiler / telemetry | not started |

## Read first

- [BUILD_SPEC.md](BUILD_SPEC.md) — authoritative spec.
- [HANDOFF.md](HANDOFF.md) — what is done, what is measured, what is known broken.
- [VERSIONS.md](VERSIONS.md) — pinned toolchain, device baseline, route decision.

## Layout

```
core-native/            llama.cpp (pinned submodule v1.1.1) + thin JNI
  jni/                  universal_llm.cpp — load/generate/cancel/eject
  SCHEMAS.md            JSON payload contracts
android-app/            Gradle project
  app/                  minimal app; UI screens are Track U
```

## Build

```powershell
$env:JAVA_HOME = 'D:\Android\jdk17'
$env:ANDROID_HOME = 'D:\Android\sdk'
cd android-app
.\gradlew.bat assembleDebug
adb install -r app\build\outputs\apk\debug\app-debug.apk
adb logcat -s ULLM
```

Pinned: AGP 8.13.2, Gradle 8.14.3, Kotlin 2.2.20, NDK 29.0.14206865, compileSdk 36,
minSdk 28, arm64-v8a only.

## Test device baseline

realme 14 Pro Lite 5G (RMX3990) · Snapdragon 7s Gen 2 (SM7435) · 8 GB
(`MemTotal` 7,591,252 kB) · Android 16 · 4 KB pages · NEON + DotProd + fp16,
no i8mm.
