# RND_INPUT_DOSSIER.md

**Post-mortem and hardware-bottleneck dossier, KOMPACTLM (universal-llm).**
Compiled 2026-12-12 from the repository documents (`HANDOFF.md`, `VERSIONS.md`,
`VULKAN_EXPERIMENT.md`, `core-native/SCHEMAS.md`, `docs/m5-soak-logcat.txt`,
`core-native/llama-patches/`), the pinned llama.cpp source, and device runs in this
session.

**Test device (baseline recorded from the device, VERSIONS §2):**

| Field | Value |
|---|---|
| Model | realme 14 Pro Lite 5G, `RMX3990`, build `RMX3990IN` |
| SoC | Qualcomm SM7435 = Snapdragon 7s Gen 2, platform `parrot` |
| GPU | Adreno 710, Vulkan `1.1.128`, OpenCL 3.0 |
| CPU | 8 cores, 2 policies: cpu0-3 max 1,958,400 kHz; cpu4-7 max 2,400,000 kHz; min 691,200 kHz; governor `walt` |
| CPU ISA (`/proc/cpuinfo`) | `fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp` → **NEON + DotProd + FP16; no i8mm, no BF16, no SVE/SME** |
| MemTotal | **7,591,252 kB** (7.24 GiB) — 8 GB variant |
| MemAvailable idle | 2.67–2.97 GB |
| Swap | **5,767,164 kB** ZRAM (757 MB physical for 2.28 GB swapped) |
| Page size | 4096 B; kernel `5.10.246-android12-9`; Android 16 (SDK 36) |

> The RAM part number (LPDDR4X) is as supplied in the request; it is not recorded in the repo.

**Confidence legend used below:** `[H]` HANDOFF/VERSIONS/SCHEMAS measurement or decision,
`[S]` measured in this session on this device, `[U]` not measured / unverified in this pass.

---

## 1. Hardware and driver bugs

### 1.1 Adreno 710 Vulkan 1.1: BDA dispatch, SPIR-V target, feature structs, 8-bit storage

All four are needed for the Vulkan backend to run at all; the fourth is the hard wall for
quantised models. Patches: `core-native/llama-patches/0001-*`, `0002-*`.

**Probe facts `[S]`** (host-compiled Vulkan probe on the phone):

```text
device: Adreno (TM) 710 apiVersion=1.1.128
subgroup: size=64 stages=0x30 ops=0xbf quadOps=0x0
VK_KHR_16bit_storage YES   VK_KHR_8bit_storage YES   VK_KHR_shader_float16_int8 YES
VK_KHR_shader_integer_dot_product NO   VK_KHR_buffer_device_address YES
storage16=1 storage8=1 uniform8=0 push8=0 shaderFloat16=1 shaderInt8=1 dot=0 bda=1
core vkGetBufferDeviceAddress    = NULL      (even with BDA enabled)
ext  vkGetBufferDeviceAddressKHR = NON-NULL  (real address 0x4000028000)
```

| # | Bug | Root cause | Fix (experiment branch) |
|---|---|---|---|
| 1 | SIGSEGV in `DefaultDispatch` at model load (`ggml_vk_create_buffer_device` → `vk::Device::getBufferAddress`) | ggml gated on **instance** version (loader reports 1.4.0) but called the **1.2-core** `vkGetBufferDeviceAddress`, NULL on a 1.1 device, and never enabled `VK_KHR_buffer_device_address` | Enable the extension and install the `KHR` alias into the dispatcher when physical-device `apiVersion < 1.2` (`ggml-vulkan.cpp`) |
| 2 | `createComputePipeline: ErrorUnknown` on every shader | Shaders were compiled `--target-env=vulkan1.2/1.3`; a 1.1 device rejects them | `GGML_VK_TARGET_ENV=vulkan1.1` override in `vulkan-shaders-gen.cpp`; all 1244 `.spv` rebuilt as SPIR-V 1.3 (`0x00010300`), `spirv-val --target-env vulkan1.1` passes |
| 3 | `shaderFloat16` / `shaderInt8` / BDA / 8-bit never enabled | `VkPhysicalDeviceVulkan12Features` is invalid/ignored in the create `pNext` on a 1.1 device | Unlink it; enable `VkPhysicalDeviceShaderFloat16Int8Features`, `VkPhysicalDeviceBufferDeviceAddressFeaturesKHR`, `VkPhysicalDevice8BitStorageFeatures` + `VK_KHR_8bit_storage`. Log: `enabled extension feature structs (fp16=1 int8=1 bda=1 8bit=1)` |
| 4 | **8-bit-storage shaders still fail** with `VK_ERROR_UNKNOWN` (-13) | Driver advertises `VK_KHR_8bit_storage` and `storageBuffer8BitAccess=1` but cannot compile them | **No workaround in Vulkan.** Shaders would have to unpack quantised blocks from 32-bit words (not implemented upstream) |

**Minimal-shader isolation `[S]`** (same probe, same feature set):

| Shader | Requirements | `createComputePipeline` |
|---|---|---|
| `cpy_f32_f16` | plain copy | **0 (OK)** |
| `matmul_f16` | Float16, 16-bit storage | **0 (OK)** |
| `matmul_bf16` | 16-bit storage | **0 (OK)** |
| `min8` (12-line, `uint8_t` SSBO) | 8-bit storage | **-13 (FAILED)** |
| `matmul_quant_f32_f16acc` | Float16, Int8, StorageBuffer16/8Bit | **-13** |
| `matmul_quant_f32_fp32` | quant, f32 accumulate | **-13** |
| `flash_attn_f32_f16` | FP16, Int8, subgroups shuffle/vote | **-13** |
| `min_wg_half` (fp16 shared) | Float16 | **0** |
| `min_int8` (int8 arithmetic) | Int8 | **0** |
| `min_shuffle` (subgroup shuffle) | subgroups | **0** |

`min8` fails identically when compiled for `vulkan1.2`/`vulkan1.3`, so this is not a target-env
issue: **the 710's Vulkan 1.1 driver cannot compile 8-bit storage shaders at all**, and every
quantised matmul (Q4/Q5/Q8/IQ) depends on them. Flash attention is separately rejected.

For the F16 path the remaining pieces work: SmolLM2-135M F16 ran with **31/31 layers on
`Vulkan0`**, 0 layers on CPU `[S]`.

### 1.2 Adreno 710 OpenCL 3.0: GDN state corruption and vendor-library packaging

Why OpenCL: it is the only driver on this phone that can run quantised models.

**Driver facts `[S]`** (`CL_TARGET_OPENCL_VERSION 300` probe):

```text
platform: QUALCOMM Snapdragon(TM), OpenCL 3.0 QUALCOMM build: commit #b82916be04 08/06/25
device:   QUALCOMM Adreno(TM), "OpenCL 3.0 Adreno(TM) 710", gmem=3706 MB, lmem=32 KB
ext: cl_khr_fp16 cl_khr_subgroups cl_qcom_subgroup_shuffle cl_qcom_reqd_sub_group_size
     cl_qcom_dot_product8 cl_qcom_ml_ops cl_qcom_perf_hint ...
probe kernels: clCreateContext=0, clBuildProgram=0 (uchar dot + half kernels), clCreateKernel=0
```

| # | Bug | Root cause | Fix |
|---|---|---|---|
| 1 | `UnsatisfiedLinkError: dlopen failed: library "libcutils.so" not found: needed by .../libOpenCL.so` | The pulled vendor `/vendor/lib64/libOpenCL.so` was linked and then **packaged into the APK**; it has `DT_NEEDED libcutils.so`, which is not in the app namespace | `packaging.jniLibs.excludes += "**/libOpenCL.so"` (link at build time only) |
| 2 | `dlopen failed: library "libOpenCL.so" not found` after exclusion | Android only exposes public native libraries declared by the app | `<uses-native-library android:name="libOpenCL.so" android:required="true"/>` in the manifest. The driver is listed in `/vendor/etc/public.libraries.txt`, so this is allowed |
| 3 | **Wrong output** on Qwen3.5 (hybrid SSM): degenerate repetition (`"**\n\n**\n\n..."`, `"1. The Sea 2. The Sea"`) while CPU gave `Hello!` | `GGML_OP_GATED_DELTA_NET` kernel's `cl_qcom_subgroup_shuffle` reduction. With `S_v = ssm_d_state = 128`, subgroup 64, `LANES_PER_COLUMN = 8` → partial reduce. The kernel is tuned for Adreno 750 (`ggml-opencl.cpp` comment) | Use the shared-memory + `sub_group_barrier` reduction by default; shuffle is opt-in via `ULLM_GDN_QCOM_SHUFFLE` (`llama-patches/0003-*`). Result after fix: identical text to CPU |

Qwen3.5-0.8B shape facts `[S]`: `n_head=8`, `n_head_kv=2`, `n_embd=1024`, `n_ff=3584`,
`head_k/v=256`, `ssm_d_state=128`, `ssm_d_inner=2048`, `ssm_n_group=16`, `ssm_d_conv=4`,
`ssm_dt_rank=16`; the BF16 Vulkan run assigned **26 layers** to `Vulkan0` (each has a full-attention
layer every 4th block, `full_attention_interval=4`).

Context buffer split during the OpenCL run `[S]`:
`OpenCL compute buffer size is 251.5089 MiB` + `CPU compute buffer size is 9.0108 MiB`.

### 1.3 Measured throughput by backend

Conditions differ per row and are stated; do not compare rows across different models.

| # | Backend / build | Model | prefill | decode | Source |
|---|---|---|---|---|---|
| 1 | CPU, Termux `llama-server`, nCtx 512 | Qwen2.5-0.5B Q4_K_M | 43.28 tok/s (6 tok) | **34.04 tok/s** (32 tok) | `[H]` HANDOFF §1.3 |
| 2 | CPU, app, nCtx 512, Q8_0 KV, FA auto | Qwen2.5-0.5B Q4_K_M | 187.9 ms / 15 tok (79.8 tok/s) | **35.98 tok/s** (9 tok) | `[H]` HANDOFF §5.3 |
| 3 | CPU, nCtx 8192, sustained 120 s | Qwen2.5-0.5B Q4_K_M | — | **19.54 tok/s mean** (2880 tok / 147.4 s); 5 s windows 14.7–24.1 | `[H]` HANDOFF §5.6 |
| 4 | CPU, Termux, nCtx 512 | Qwen2.5-7B Q4_K_M (4.68 GB) | 2.45 tok/s (13 tok) | **0.20 tok/s** (32 tok / 152 s) | `[H]` HANDOFF §1.4 |
| 5 | CPU, Termux, first 7B run (no `ignore_eos`) | Qwen2.5-7B Q4_K_M | — | **0.22 tok/s** (7 tok) | `[H]` HANDOFF §1.4 |
| 6 | CPU, soak, maxTokens 64 | SmolLM2-135M Q2_K | — | **66.33 tok/s avg** (119,397 tok / 1800 s, 1938 rounds) | `[H]` `docs/m5-soak-logcat.txt` |
| 7 | CPU, experiment build (FA off, F16 KV), ctx 512 | Qwen3.5-0.8B Q4_K_M | 354 ms / 22 tok (62.1 tok/s) | **16.83 tok/s** (384 tok / 22,817.5 ms) | `[S]` |
| 8 | **OpenCL**, all layers GPU, ctx 512 | Qwen3.5-0.8B Q4_K_M | 2393 ms / 22 tok (9.2 tok/s) | **4.81 tok/s** (384 tok / 79,837.8 ms) | `[S]` |
| 9 | **Vulkan F16**, 31/31 layers, ctx 512 | SmolLM2-135M F16 | not recorded | **16.42 tok/s** (128 tok / 7797 ms) | `[S]` |
| 10 | CPU, same build, ctx 512 | SmolLM2-135M F16 | not recorded | **10.11 tok/s** (128 tok / 12,665.5 ms) | `[S]` |
| 11 | Vulkan (BF16 weights), 26/26 layers | Qwen3.5-0.8B BF16 | — | **3.30 tok/s** (128 tok / 38,747 ms) | `[S]` |
| 12 | OpenCL, 31/31 layers | SmolLM2-135M Q4_K_M | — | **12.07 tok/s** (6 tok, short run) | `[S]` |

Note: rows 9/10 logged decode only; no prefill figure was captured for the F16 Vulkan runs.
Row 12 is a 6-token run and is noisy.

**Reading the table:** Vulkan F16 is a real **1.62×** decode win over CPU (rows 9 vs 10), but
F16 weights are bulky. The quantised path is what the app needs, and there OpenCL is
**0.29×** of CPU on Qwen3.5 (rows 8 vs 7). The Adreno 710 is a low-end GPU; per-op dispatch
and synchronisation costs dominate at batch 1, and the hybrid SSM ops add more small kernels.

---

## 2. Kernel, mmap and memory bottlenecks

### 2.1 mmap is real; RSS is not the model's cost

| Observation | Value | Source |
|---|---|---|
| 0.5B file | 491,400,032 B (468.6 MiB) | `[H]` |
| 0.5B telemetry mid-decode | `rss=846,204,928 B = anon 384,446,464 + file 445,534,208`; MemAvailable 2,190,209,024 | `[H]` SCHEMAS telemetry |
| 0.5B peak RSS (PLAN run) | `hwm=953,436 kB` | `[H]` |
| 0.5B 30-min soak | loaded steady `rss=450,620 kB`, `hwm=470,568 kB`, eject `182,892 kB`, `majflt` 21→25, `minflt` 1,645,446 | `[H]` soak log |
| 0.5B warm read from storage | `read_bytes = 49,152 B` for a whole run | `[H]` HANDOFF §5.3 |
| 7B file | 4,683,073,632 B (4.36 GiB, 2 shards) | `[H]` |
| 7B peak RSS | `VmHWM 3,509,616 kB` = 77 % of file | `[H]` |
| 7B end RSS split | `RssAnon 1,341,872 kB` + `RssFile 1,719,420 kB` | `[H]` |

The `RssFile` part is reclaimable mmap page cache; the anon part is what the process really
owns. For the 7B at ctx 512, KV is only ~28 MiB (57,344 B/token × 512), so **~1.31 GB of the
1.34 GB anon is compute buffer + weight repacking**, not KV.

**UMA pitfall for v2 telemetry:** the phone has no separate VRAM pool. With Vulkan/OpenCL the
weights move out of the process RSS into driver allocations that still consume the same system
RAM: Qwen3.5-0.8B Q4_K_M load was `rss=566,904 kB` on OpenCL vs `1,375,536 kB` on CPU `[S]`,
and the Vulkan device reports "7669 MiB free". **Do not treat the GPU "free" figure or the lower
RSS as freed memory.** `inference/RealEngine.kt` maps `memUsedByModelMb = RssAnon` only, so a
GPU-resident model is under-reported to the Task Manager.

### 2.2 Compute-buffer formula and the `ACTIVATION_UBATCH_FACTOR` truncation

`Planner.kt:205-213`:

```text
logits     = vocab × ubatch × 4
activation = (nEmbd + nFfn) × ubatch × 4 × ACTIVATION_UBATCH_FACTOR.toLong()
computeBuffer = logits + activation
```

`ACTIVATION_UBATCH_FACTOR` is `1.14` (`Planner.kt:192`), but `.toLong()` on a `Double` **truncates
to 1**, so the factor is currently a no-op. The 0.5B number still reproduces exactly:
`151,936 × 256 × 4 + (896 + 4,864) × 256 × 4 × 1 = 155,582,464 + 5,898,240 = 161,480,704 B`
(154.01 MiB), vs llama.cpp's `154.7598 MiB` → **−0.48 %**. With the factor applied it would be
162,306,458 B (+0.51 %), still inside the 5 % test. The calibration "works" partly because the
factor rounds to 1.0; a future edit that changes it to `1.5` (→ 1) or relies on it would silently
do nothing. Fix in v2: multiply as `Double` and round once.

Measured anchors `[H]`: compute buffer @ ubatch 256 = **154.7598 MiB**, @ 512 ≈ **308–317 MiB**;
KV @ 4096 Q8_0 for 0.5B = **25.50 MiB** (K 12.75 + V 12.75), planner exact (0.00 % error).

### 2.3 KV-cache quantisation

`Planner.kt:11-23`: bytes/element = `2 × factor`, `q8_0 = 0.53125` (34 B / 32 values),
`q4_0 = 0.28125` (18 B / 32), `f16 = 1.0`.

`kvPerToken = Σ_layers heads_kv(l) × (keyLen + valueLen) × 2 × factor`. For the 0.5B:
24 layers × 2 heads × (64+64) × 1.0625 = **6,528 B/token** → 25.50 MiB at 4096.

Native behaviour `[H]` (`SCHEMAS.md` loadModel): `type_k = type_v = kvType`, FA = AUTO because a
quantised V cache requires FA; if context creation fails it retries once as F16/F16 with FA
disabled and reports `kvFallback: true`. Q8_0 KV + FA was accepted on the CPU without fallback.

### 2.4 Weight repacking (anonymous spike)

`REPACK = 1` is compiled in (`llama_print_system_info`), and llama.cpp repacks quantised weights
into anonymous memory at load. `-nr/--no-repack` exists but the A/B is **still not measured**
`[H]` HANDOFF §3.1. Evidence that repack matters: the 7B's ~1.31 GB of anon at ctx 512 vs 28 MiB
of KV. Treat repack as a first-class anon cost in v2 planning.

### 2.5 Allocator retention: `mallopt` + `dropFileCache`

On eject, `freeEngineLocked()` (`universal_llm.cpp:329-349`) does `llama_free(ctx)` →
`llama_model_free(model)` → `llama_backend_free()` → `mallopt(M_PURGE, 0)` (guarded by
`__ANDROID__ && M_PURGE`). `dropFileCache(path)` (`SCHEMAS.md`) is
`open(O_RDONLY)` → `posix_fadvise(fd, 0, size, POSIX_FADV_DONTNEED)` → `close`, best-effort,
never throws.

Result `[H]`: RSS returns to 184.7–185.6 MB after each eject; 10 load/eject cycles grow by
**168 kB** total and the growth is non-monotonic (it also goes down). Load 657–735 ms warm,
eject 73–81 ms.

### 2.6 Streaming a model larger than free RAM: exact failure mode

S0, Qwen2.5-7B Q4_K_M (4.68 GB) on 2.67 GB available, `-lm mmap`, ctx 512 `[H]`:

| Metric | Value | Derivation |
|---|---|---|
| Decode | **0.20 tok/s** (32 tok, 4,904.6 ms/token, 152.0 s) | measured |
| Major faults | **5,539,037** | ≈ **173,095 per token**; ≈ **36,441 faults/s** over the 152 s decode |
| Flash reads | **113,202,954,240 B (113.2 GB)** | ≈ **3.54 GB per generated token** |
| Min MemAvailable | 1,855,992 kB (1.77 GiB), from 2.7 GB | measured |
| Peak RSS | 3,509,616 kB (77 % of file) | mmap working, but thrashing |

Why: resident fraction = 4.36 GiB / 2.7 GB ≈ **1.6 (> 100 % of available)**; every token
re-faults most of the weights through the page cache. Flash is ~1 GB/s measured
(991–1,032 MB/s), so 3.5 GB/token ⇒ ~3.5 s/token lower bound, matching the 4.9 s observed.

**`-lm none` (no-mmap) control** `[H]`: max RSS **2,294,612 kB**, MemAvailable collapsed to
**163,144 kB**, process killed during load. No explicit lmkd line (vendor logging), but the
memory was immediately recovered → OOM-kill signature. Caveat: 5.5 GB ZRAM means the kill may
have been compression exhaustion rather than a clean anon limit.

**Direct-reclaim UI stalls `[U]`:** no ftrace, PSI (`/proc/pressure/memory`) or frame-stall
data was captured in any run, so the "UI freezes from direct reclaim" claim **cannot be backed
by this dossier**. What *is* recorded is: MemAvailable dropping to 163 MB–1.8 GB, the process
being killed, and Android freezing cached apps (`osense` shrinker) during long benchmarks
(HANDOFF §5.9). For v2, instrument `/proc/pressure/memory` (some/full avg10) and
`dumpsys gfxinfo` frame times before asserting stall numbers.

---

## 3. Submodule and engine constraints

### 3.1 Pinned llama.cpp: what is actually in v1.1.1 (`1579b025`)

Verified in `core-native/llama.cpp/src/llama-arch.cpp` in this pass, **not** assumed:

| Question | Finding |
|---|---|
| gpt-oss support | **Present**: `{ LLM_ARCH_OPENAI_MOE, "gpt-oss" }` (line 141). The claim "gpt-oss-20b is missing" is **not** true for this pin |
| Qwen4 support | `LLM_ARCH_QWEN4EXP = "qwen4exp"` (line 50) plus `LLM_TYPE_35B_A3B` ("35B.A3B") size label. A Qwen4-35B-A3B checkpoint is therefore *plausibly* targeted, but it has **not been loaded or tested** in this app `[U]` |
| Qwen3.5 support | `qwen35`, `qwen35moe` present; Qwen3.5-0.8B-Q4_K_M and BF16 both loaded and generated in this session `[S]` |
| mtmd (multimodal) | Upstream tree has `tools/mtmd/`, but `LLAMA_BUILD_TOOLS=OFF`, the app never links mtmd, and `universal_llm.cpp` has no `mtmd`/`mmproj`/`clip` call. No vision input. mmproj GGUFs are inspected and refused as non-LLM (`HANDOFF §12.3`) `[H]` |
| Other pins | AGP 8.13.2, Gradle 8.14.3, Kotlin 2.2.20, Compose BOM 2025.10.00, JDK 17.0.21.1, NDK 29.0.14206865, CMake 3.22.1, buildTools 36.0.0, minSdk 28, targetSdk 36, arm64-v8a |

### 3.2 `kv_cache_seq_rm` on hybrid / recurrent architectures

`llama-memory-recurrent.cpp:202-260`: for a partial range, the recurrent cache can only roll
back via a **per-token snapshot index bounded by the snapshots of the last ubatch**
(`cell.rs_max`); otherwise it returns `false` ("models like Mamba or RWKV can't have a state
partially erased"). `llama-memory-hybrid.cpp:146-153` tries the recurrent cache **first** and
returns `false` without mutating the attention cache if the recurrent one refuses.

The app's handling (`universal_llm.cpp:551-566`): computes the longest common token prefix,
forces `common ≤ promptTokens.size() - 1`, calls `llama_memory_seq_rm(memory, 0, common, -1)`;
on `false` it calls `llama_memory_clear(memory, true)` and re-decodes from 0 (`kvReused` is
reported in the reply/plan JSON). For Qwen3.5 (hybrid SSM) this means partial reuse often
degrades to a full re-prefill.

### 3.3 Brittle paths found in the engine code

| # | File:line | Issue | Consequence |
|---|---|---|---|
| 1 | `core-native/jni/universal_llm.cpp:587-594` | On cancel **during prefill**, it stores `g.cachedTokens = promptTokens` although only some chunks were decoded | Next `generate` computes a common prefix longer than the KV actually holds, `seq_rm` succeeds (positions beyond the cache are a no-op), and `nPast` starts too high → silently wrong output. Only cleared by eject/reload. v2: truncate `cachedTokens` to `nPast`, or clear on cancel |
| 2 | `universal_llm.cpp:407-492` | One process-global `g` with one `std::mutex`; `generate` holds it for the whole generation | `eject()`/`loadModel()` from another thread block until generation ends |
| 3 | `universal_llm.cpp:451-461` | KV fallback only runs when `cfg.kvType != F16`; the experiment build forces F16 + FA off | No fallback retry in this configuration; `kvFallback` is always false |
| 4 | `engine/RealEngine.kt:235` | `trySendBlocking(TokenEvent.Token(piece))` result ignored; default 2 s timeout | If the collector stalls >2 s, tokens are silently dropped (the final stats still reconcile). A closed channel throws into the sink, which JNI treats as cancel (`sinkError=true`) |
| 5 | `RealEngine.kt:176/232/238` | `tokensGenerated` is a plain `Long` mutated from the token-sink thread and read by telemetry | Data race; stale gauge values, no crash |
| 6 | `service/InferenceService.kt:49-54,103-109` | Notification EJECT and watchdog `autoEject` call `NativeEngine.eject()` on the **main thread**, and eject waits on the engine mutex | Potential ANR during a long generation; the recorded notification test showed the in-flight call ending with `no model loaded`, not a hang |
| 7 | `InferenceService.kt:87,193` | Watchdog ejects when `availMem ≤ 320 MiB` or `lowMemory` | Correct policy, but it fires *after* the model is loaded; there is no pre-load coordination with the planner beyond the guardrail |
| 8 | `InferenceService.kt:56` | `startForeground` in `onStartCommand` for all actions except EJECT | Must complete within the FGS timeout; the call is synchronous and cheap, but any exception here kills the process |
| 9 | `planner/Planner.kt:212` | `ACTIVATION_UBATCH_FACTOR.toLong()` truncates 1.14 → 1 | Calibration factor is inert (see §2.2) |
| 10 | `Planner.kt:345` | `overheadProvenance = if (computeBuffer > 0L) Estimated else Estimated` | Both branches identical; provenance can never become `Measured` |
| 11 | `Planner.kt:388-392` | `residentFraction = fileBytes / MemAvailable` (whole file, not hot set) | A 4.6 GB MoE with a small hot set is still labelled `LoadsButStreams`; deliberate conservative choice, but it blocks large-MoE models |
| 12 | `Planner.kt:240-243, 322-325` | Sliding-window KV budgeted at full context | Over-reserves RAM for SWA models (safe direction, warning emitted) |
| 13 | `Planner.kt:340` | `ctxCeiling = min(32768, ctxTrain)` | Context above 32K is never used even on long-context models |
| 14 | `RealEngine.kt:145-155` | Planner gate runs before `LoadedModel.clear()`; a refused load keeps the previous model loaded | UI's `LoadState.Failed` does not say whether the old model survived (documented in HANDOFF §10.3) |

### 3.4 Planner constants worth carrying into v2

`MIN_CTX=512`, `MAX_CTX_CAP=32768`, `CTX_STEP=256`, `APP_OVERHEAD_BYTES=200 MiB`,
`RESIDENT_CAP_FRACTION=0.60`, `MIN_TOK_PER_SEC=0.2`, `PARTIAL_TOK_PER_SEC=2.0`,
`STORAGE_HEADROOM_BYTES=3 GiB`, `DEFAULT_UBATCH=512` (engine loads at 256).
Guardrail budgets = MemAvailable × {Off 1.00, Relaxed 0.75, Balanced 0.60, Strict 0.50}.
Badge order: `TooLarge` (arch unknown, storage, `minWorking > budget`, or est < 0.2 tok/s) →
`LoadsButStreams` (resident fraction > 0.60) → `FullRamFit` (file + KV@min + overhead ≤ budget)
→ `PartialOffload` (est ≥ 2.0 tok/s) → `HeavyOffload`.
`estTokPerSec = 1 / (streamed/flashBps + active/ramBps)`.
Telemetry streaming alert: `majfltDelta > 1000 × tokensDelta`.

---

## 4. Not measured / for the v2 design

1. `.so` repack A/B (`-nr`): weight-repack anon cost never measured. `[U]`
2. Live streaming-alert telemetry on a 7B: the planner refuses it; S0 counters bound it. `[U]`
3. Direct-reclaim stalls / PSI: no data (§2.6). `[U]`
4. Thermal throttle onset: 60.4–62.1 °C CPU zones, `thermalStatus=None`, `cpuTemp` 52.3 °C in the
   soak; no throttle step observed, but no long high-load soak on the GPU. `[H]`/`[U]` for GPU.
5. Vulkan quantised path: blocked by the driver (8-bit storage). Only a shader rewrite
   (32-bit-word unpacking) can change that.
6. OpenCL speed: correct but 0.29× CPU on Qwen3.5. Needs profiling by op (the GDN kernel with
   the safe reduction, per-op sync, and 251.5 MiB compute buffer are the prime suspects).
7. Qwen4-35B-A3B: `qwen4exp` arch exists in the pin but was never loaded here.
