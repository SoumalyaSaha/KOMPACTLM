# Experimental: GPU offloading on the Adreno 710 (Vulkan 1.1 + OpenCL 3.0)

**Status: EXPERIMENTAL. It runs on the test phone, but GPU is slower than CPU for
quantised models. NOT MERGED.** `main` remains CPU-only.

Test phone: realme RMX3990, Snapdragon 7s Gen 2 (SM7435), Adreno 710, Android 16,
8 GB RAM.

## Result summary (2026-12-12)

| Model / path | prefill | decode | output |
|---|---|---|---|
| Qwen3.5-0.8B Q4_K_M, **CPU** (0 GPU layers) | 354 ms / 22 tok (62 tok/s) | **16.83 tok/s** | correct |
| Qwen3.5-0.8B Q4_K_M, **Adreno OpenCL** (all layers on GPU) | 2393 ms / 22 tok (9.2 tok/s) | **4.81 tok/s** | identical to CPU |
| SmolLM2-135M F16, **CPU** | - | 10.1 tok/s | reference |
| SmolLM2-135M F16, **Vulkan** (31/31 layers) | - | **16.4 tok/s** | identical to CPU |

Long run: 384 generated tokens, ctx 512, flash attention disabled, F16 KV, same
build for both rows. Both paths produced the same text (e.g. "Deep blue waves
roll, / Shallow foam breaks, / And the ocean sleeps.").

So: Vulkan gives a real 1.6x win for an **F16** model, but this GPU cannot run
**quantised** models on Vulkan at all, and the OpenCL path that can run them is
3.5x slower than the CPU. For this phone the CPU remains the best choice.

## Why quantised models don't run on Vulkan here

All of this was verified on the device.

1. **The loader reports Vulkan 1.4.0, the device is 1.1.128.** ggml checked the
   instance version, then called the Vulkan-1.2-core `vkGetBufferDeviceAddress`
   (NULL on a 1.1 device) without enabling `VK_KHR_buffer_device_address`.
   Fixed: enable the extension and dispatch to the `KHR` alias on `<1.2`
   devices. Probe evidence: core address NULL, `...KHR` returns a real
   `0x4000028000`.
2. **Shaders were built for Vulkan 1.2/1.3.** On a 1.1 device
   `vkCreateComputePipeline` then fails. Fixed with an experiment-only
   `GGML_VK_TARGET_ENV` override; all 1244 shaders were rebuilt at `vulkan1.1`
   (SPIR-V 1.3, `spirv-val --target-env vulkan1.1` passes).
3. **1.2 feature structs are ignored on 1.1.** `VkPhysicalDeviceVulkan12Features`
   in the create pNext is invalid on a 1.1 device, so `shaderFloat16`,
   `shaderInt8`, BDA and 8-bit storage were never enabled. Fixed by unlinking it
   and enabling `VkPhysicalDeviceShaderFloat16Int8Features`,
   `VkPhysicalDeviceBufferDeviceAddressFeaturesKHR` and
   `VkPhysicalDevice8BitStorageFeatures` (plus `VK_KHR_8bit_storage`).
4. **The driver cannot compile 8-bit storage shaders.** Even with every feature
   enabled, `vkCreateComputePipeline` returns `VK_ERROR_UNKNOWN` (-13) for
   `matmul_quant_f32_f16acc`, and for a 12-line minimal shader whose only
   feature is a `uint8_t` storage buffer. `matmul_f16` compiles fine. The
   driver advertises `VK_KHR_8bit_storage` but cannot use it. Every quantised
   matmul shader needs it, so **Q4/Q5/Q8 models cannot run on Vulkan on this
   phone** without rewriting the quantised shaders to unpack from 32-bit words.
   There is no runtime switch for that in ggml-vulkan.
5. Flash attention also fails to compile (`flash_attn_f32_f16`), so the
   experiment disables FA (and uses F16 KV, which non-FA requires).

## Turnip spike (2026-12-12) - runs, but slower than CPU

Bundled Mesa Turnip via libadrenotools (bylaws, BSD-2), driver package
`Turnip-v27.0.0-20261212-r2-710-720-Test.zip` from The412Banner/Banners-Turnip
(explicitly experimental for the Adreno 710; its meta.json recommends sysmem mode and
says it is unverified on real hardware). The app loads `libvulkan_freedreno.so` from
`filesDir` at startup (before ggml's one-shot Vulkan instance init) and ggml resolves
its instance procs from that handle (patch 0004).

Probe on device (`SMOKE_TURNIP`, matmul_quant_f32_f16acc.spv):

```text
device "Turnip Adreno (TM) 710", apiVersion 1.4.370 (4211058),
driver "turnip Mesa driver", Mesa 27.0.0-devel, conformance 1.4.1,
extensions 173, feat16=1 float16=1 int8=1 8bit=1 bda=1,
createDevice=0, createComputePipeline = 0 (OK)
```

The same shader returns -13 on the vendor driver. So Turnip fixes correctness:
quantised models run on the GPU.

Performance (Qwen3.5-0.8B Q4_K_M, ctx 512, FA off, F16 KV, 384 tokens, same build as
the CPU baseline):

| Path | prefill | decode |
|---|---|---|
| CPU | 354 ms / 22 tok = **62.1 tok/s** | **16.83 tok/s** |
| Turnip Vulkan (all layers GPU) | 3005 ms / 22 tok = **7.3 tok/s** | **7.09 tok/s** |

That is 0.12x CPU on prefill and 0.42x on decode. Per the spike's own rule (commit only
on a clear margin), **the GPU path is not adopted**: Turnip buys compatibility, not
speed, on this device. Work is kept on `experiment/vulkan-gpu` only.

**Decision record (2026-12-12).** CPU stays the product path; the GPU is shelved and the
branch is kept because Turnip proved *correctness* (quantised shaders compile and run) even
though it did not prove speed. The v2 report predicted a 2-4x GPU win on **prefill**; the
measured value is 0.12x, so that prediction was wrong - it assumed prefill is compute-bound
at these batch sizes, which this driver and shared-memory system do not bear out. Decode
(7.09 tok/s) landed inside the predicted 6-12 tok/s band. Flash attention was disabled in
the measured build; even doubling prefill with FA leaves it at a quarter of CPU, so the
conclusion does not depend on that caveat.

**Instrumentation consequence.** Android 16 denies `/proc/pressure/memory` (and
`/proc/vmstat`) to app UIDs, so the report's freeze-instrumentation plan, which assumed PSI
was readable, cannot be built as written. The app records `psiMemoryReadable=false` instead
of misleading zeroes, and the MemAvailable-delta proxy plus frame times is the replacement.

## Why OpenCL was tried, and what happened

Qualcomm's OpenCL 3.0 driver (`/vendor/lib64/libOpenCL.so`, listed in
`/vendor/etc/public.libraries.txt`) works from an app when the manifest
declares `<uses-native-library android:name="libOpenCL.so">`, and
`ggml-opencl` has hand-tuned Adreno kernels for Q4_K/Q6_K/Q8_0. With
`GGML_OPENCL=ON` all layers load on the GPU and quantised models run.

- The vendor `libOpenCL.so` must **not** be packaged into the APK (it depends on
  `libcutils.so`, which an app cannot load). It is linked at build time only and
  excluded from packaging; the device's public library is used at runtime.
- **Gated DeltaNet was wrong on the GPU.** Qwen3.5's hybrid SSM blocks produced
  corrupted output (repeated tokens) with the GDN kernel's
  `cl_qcom_subgroup_shuffle` reduction, while the shared-memory reduction was
  correct. That kernel is tuned for the Adreno 750. The shuffle path is now
  off unless `ULLM_GDN_QCOM_SHUFFLE` is set in the environment.

## Branch contents

Only branch changes intended for review:

```diff
# core-native/CMakeLists.txt
set(GGML_VULKAN OFF ...)                  # this experiment build uses OpenCL
set(GGML_OPENCL ON ...)                   # Adreno OpenCL 3.0 driver
# core-native/jni/universal_llm.cpp
modelParams.n_gpu_layers = -1;             # main uses 0; experimental full offload
ctxParams.flash_attn_type = DISABLED;      # Vulkan 1.1 cannot compile the FA shader
ctxParams.type_k = ctxParams.type_v = F16; # FA is required for quantised KV
```

The llama.cpp submodule is not tracked by this repository, so the three source
edits it needs are kept as patches in `core-native/llama-patches/` (see its
README). No Rust, no image-generation pipeline, no contract change, no streaming
change. No keystore, model, credentials or generated build output is committed.

## What could still make GPU worthwhile

- Re-write the quantised matmul shaders to unpack from 32-bit words, so Vulkan
  does not need 8-bit storage. Large effort; the F16 Vulkan win (1.6x) suggests
  the payoff exists.
- Profile the OpenCL path for Qwen3.5: the hybrid SSM ops and per-op CPU/GPU
  sync are the likely cost. It may be competitive for pure-attention models.
- Any merge needs correct output, speed, memory, thermal, cancellation, eject
  and streaming checks on target phones, with `main` CPU as the fallback.

## Build prerequisites (host machine)

Windows host: MinGW-w64 (UCRT) on `PATH`, NDK `glslc`, Vulkan-Headers `include`
on `CPATH`, `SPIRV-Headers` via `SPIRV_HEADERS_DIR`/`SPIRV_HEADERS_PREFIX`,
`CMAKE_MAKE_PROGRAM` = SDK ninja. For the OpenCL build, OpenCL headers and the
device `libOpenCL.so` via `ULLM_OPENCL_INCLUDE_DIR` / `ULLM_OPENCL_LIBRARY`
(they are not in the NDK; the NDK's `libOpenCL.so` is a stub with no Adreno
platform). Initialize the submodule with `git submodule update --init` and apply
`core-native/llama-patches/*.patch`.
