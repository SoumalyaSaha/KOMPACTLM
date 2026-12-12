# llama.cpp patches for the Adreno 710 experiment

`core-native/llama.cpp` is a git submodule pinned at
`1579b02545274244eb159d204218d8dfab37baf0` and it is **not** tracked by this
repository, so the source edits needed by the GPU experiment live here as
patches instead. They are applied on top of that exact commit.

```sh
git submodule update --init core-native/llama.cpp
cd core-native/llama.cpp
git apply ../llama-patches/0001-vulkan-1.1-adreno710-support.patch
git apply ../llama-patches/0002-vulkan-shaders-target-env-override.patch
git apply ../llama-patches/0003-opencl-gdn-adreno710.patch
```

| Patch | File | What it does |
|---|---|---|
| 0001 | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | On a Vulkan 1.1 physical device: dispatch `vkGetBufferDeviceAddress` through the `VK_KHR_buffer_device_address` alias, enable the 1.1 feature structs (`ShaderFloat16Int8`, `BufferDeviceAddressFeaturesKHR`, `8BitStorage` + `VK_KHR_8bit_storage`) instead of the invalid `Vulkan12Features`, and log the pipeline name when `createComputePipeline` fails. Also resolves instance procs from an app-provided libvulkan handle (weak `ullm_turnip_libvulkan_handle()`) so a bundled Mesa Turnip loaded through libadrenotools can drive the backend. |
| 0002 | `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp` | `GGML_VK_TARGET_ENV` override so shaders can be built for `vulkan1.1`; `im2col` is compiled without `-O` because `spirv-opt` rejects its spec-constant `UConvert` before SPIR-V 1.4. |
| 0003 | `ggml/src/ggml-opencl/ggml-opencl.cpp` | Do not use the `cl_qcom_subgroup_shuffle` reduction in the Gated DeltaNet kernel by default (`ULLM_GDN_QCOM_SHUFFLE` opt-in): it produced corrupted output on the Adreno 710. |

Results and evidence: `../VULKAN_EXPERIMENT.md`. These patches are
experiment-only; nothing here is merged into `main`.
