# Experimental: Vulkan GPU + CPU offloading

**Status: PREPARED, NOT BUILT, NOT TESTED, NOT MERGED.** `main` remains CPU-only.

## Branch contents

Only branch changes intended for review:

```diff
# core-native/CMakeLists.txt
set(GGML_VULKAN ON  CACHE BOOL "" FORCE)   # main has this OFF / not set
# core-native/jni/universal_llm.cpp
modelParams.n_gpu_layers = -1;             # main uses 0; experimental full offload
```

No Rust, no image-generation pipeline, no contract change, no streaming change. Local test scaffolding used to find build blockers is reverted; no Vulkan `.so`, shaders, keystore, model, credentials or generated build output is committed.

## What this *could* test

Compare `main` CPU vs this branch, same phone + model + quant + prompt + `nCtx` + `maxTokens` + threads + KV + output + context + cold/warm + thermal + memory, verifying both output correctness + speed:

```text
promptTokens / prefillMs * 1000
generatedTokens / decodeMs * 1000
total inference wall
TTFT
output equality
memory pressure / watchdog
```

`GenerationStats.tokPerSec` currently means **decode** rate. It doesn't show prefill speed. Vulkan may speed prefill + decode if supported, but no speedup is promised; `n_gpu_layers=-1` is full-offload experimentation, not tuned memory-safe selection. Start with `n_gpu_layers=1`, `4`, `16`, all; tune `n_batch`, `n_ubatch`, `nCtx`, KV, quantization; find per-model/device winner. Small models + CPU can be faster.

## Current environment attempt (not a test result)

Found:

```text
Android NDK 29.0.14206865
Vulkan header + libvulkan (arm64)
NDK `glslc`  (shaderc v2022.3, ndk-r28b)
SPIRV-Headers source checkout
```

Missing:

```text
host C++ compiler: cl / gcc / clang / clang-cl / MSVC Build Tools
host libraries for compiler ABI checks + linking (kernel32, msvcrt, ...)
built nested `vulkan-shaders-gen` host executable
```

Supplied temp `SPIRV-Headers`, `CMAKE_PREFIX_PATH`, `CMAKE_MAKE_PROGRAM`, `SPIRV-Headers_DIR`, and `CMAKE_MAKE_PROGRAM`; got past `SPIRV-Headers`. **Nested `vulkan-shaders-gen` then failed because Android cross-compile state leaked into a Windows host project** (`-lkernel32`, `-lmsvcrt`, `-lmingw*`, etc not found); Android NDK clang cannot satisfy it. No scratch CMake edits are part of this branch.

## Build on a Vulkan-ready machine

Prerequisites: Windows host C++ compiler + libs OR Linux host + tools; `glslc`; Vulkan headers + runtime; `SPIRV-Headers`; arm64 Android phone with Vulkan driver; complete supported GGUF; enough free disk + RAM; enough phone storage; appropriate `n_gpu_layers`. Android `libvulkan.so` runtime exists on device. Use NDK `glslc`, but build nested host shader generator with a **host** toolchain. Android SDK `sdkmanager shader-tools` isn't sufficient for `glslc`; NDK shader-tools supplies it. Use `git submodule update --init` for `core-native/llama.cpp`. Run the A/B checks above after building.

**Do not merge** unless actual device tests prove supported operations, correct output, speed, memory, thermal + cancellation + eject + streaming behavior on target phones, and release checks still pass. Main CPU track remains the safe fallback.
