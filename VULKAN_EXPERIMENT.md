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

## Build attempt: now builds, crashes at model load (2026-12-12)

**Build got past the host-toolchain problem.** Installed WinLibs MinGW-w64 (UCRT)
16.2.0 via `winget`; put MinGW `bin` and NDK `glslc` on `PATH`; cloned current
Khronos Vulkan-Headers and put its `include` on `CPATH` (NDK 29 has `vulkan.h`
but not the C++ `vulkan.hpp`); supplied a `SPIRV-HeadersConfig.cmake` via
`SPIRV_HEADERS_DIR`/`SPIRV_HEADERS_PREFIX` (also set `CMAKE_MAKE_PROGRAM` to the
SDK ninja). `vulkan-shaders-gen.exe` built and the arm64 `libuniversal_llm.so`
linked. **No source workaround for the shader compiler remains.**

**Runtime fails on the test phone (realme RMX3990, Adreno 710, Android 16), even
with `n_gpu_layers=1`:**

```text
llama_prepare_model_devices: using device Vulkan0 (Adreno (TM) 710) - 7669 MiB free
load_tensors: loading model tensors... (load_mode = mmap)
Fatal signal 11 (SIGSEGV), fault addr 0x0, in DefaultDispatch
  #01 vk::Device::getBufferAddress<vk::detail::DispatchLoaderDynamic, true>
  #02 ggml_vk_create_buffer_device            ggml-vulkan-buffers.cpp:229
  #03 ggml_vk_init_iq_grids
  #05 ggml_backend_vk_host_buffer_type
  #06 llama_model_base::load_tensors
```

**Corrected root cause: this is a ggml symbol/version-check bug, not a driver fault
(2026-12-12).** A host Vulkan probe run on the phone shows the driver is fine:

```text
device: Adreno (TM) 710  apiVersion=1.1.128          # device is Vulkan 1.1
extensions: 90, VK_KHR_buffer_device_address=YES
core name vkGetBufferDeviceAddress    : NULL         # always, even with BDA enabled
ext  name vkGetBufferDeviceAddressKHR : NON-NULL      # when the extension is enabled
vkGetBufferDeviceAddressKHR -> 0x4000028000  (NON-ZERO, BDA WORKS)
```

`ggml_vk_instance_init` gates on `vk::enumerateInstanceVersion()`; the Android loader
reports **1.4.0**, so the 1.2 check passes, but the physical device is only **1.1.128**.
ggml therefore calls the Vulkan-1.2-core `vkGetBufferDeviceAddress`, which is null on a
1.1 device, and never enables `VK_KHR_buffer_device_address`. The null indirect call
faults in `ggml_vk_create_buffer_device`. The fix is to enable the extension and resolve
`vkGetBufferDeviceAddressKHR` when the physical-device `apiVersion < 1.2`. **It has not
been patched or benchmarked; no Vulkan speed/correctness number exists and this branch
must not be merged.** The driver itself can do BDA (probe returned a real address).

**Clean-install control (2026-12-12).** Uninstalled KOMPACTLM, installed this
branch's signed APK fresh, pushed `Qwen3.5-0.8B-Q4_K_M.gguf` from
`unsloth/Qwen3.5-0.8B-GGUF` (532,517,120 B, SHA-256
`bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`), launched,
and ran `SMOKE_ENGINE`. It still faulted at the same
`ggml_vk_create_buffer_device` line ~6 s into load. The identical GGUF on the
`main` CPU release loads at 30,976 ctx and generates, so this is not a stale
APK or a bad model file.

## Build on a Vulkan-ready machine

Prerequisites: Windows host C++ compiler + libs OR Linux host + tools; `glslc`; Vulkan headers + runtime; `SPIRV-Headers`; arm64 Android phone with Vulkan driver; complete supported GGUF; enough free disk + RAM; enough phone storage; appropriate `n_gpu_layers`. Android `libvulkan.so` runtime exists on device. Use NDK `glslc`, but build nested host shader generator with a **host** toolchain. Android SDK `sdkmanager shader-tools` isn't sufficient for `glslc`; NDK shader-tools supplies it. Use `git submodule update --init` for `core-native/llama.cpp`. Run the A/B checks above after building.

**Do not merge** unless actual device tests prove supported operations, correct output, speed, memory, thermal + cancellation + eject + streaming behavior on target phones, and release checks still pass. Main CPU track remains the safe fallback.
