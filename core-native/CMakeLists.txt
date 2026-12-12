cmake_minimum_required(VERSION 3.22)

project(universal_llm C CXX)

# ---------------------------------------------------------------------------
# Build flags (BUILD_SPEC §4)
#   * Native code must be optimised even in debug Gradle builds (measured 37x
#     slower at -O0), so Debug gets -O3 as well.
#   * fp16 must be enabled explicitly or the first Android build fails with
#     "instruction requires: fullfp16".
#   * NEON is baseline on arm64; DotProd is the fastest kernel this device
#     class supports (no i8mm, no SME on SM7435).
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

string(TOUPPER "${CMAKE_BUILD_TYPE}" ULLM_BUILD_TYPE)
if(ULLM_BUILD_TYPE STREQUAL "DEBUG")
    # Gradle's debug variant still gets an optimised native library.
    set(CMAKE_C_FLAGS_DEBUG   "-O3 -g -DNDEBUG")
    set(CMAKE_CXX_FLAGS_DEBUG "-O3 -g -DNDEBUG")
    message(STATUS "ULLM: forcing -O3 for Debug native build")
endif()

# llama.cpp / ggml build configuration -------------------------------------
set(BUILD_SHARED_LIBS          OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS          OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS          OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES       OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER         OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP            OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON         OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL                 OFF CACHE BOOL "" FORCE)
# Report "1.1.1", not "1.1.1-dev", so the pinned tag is visible at runtime.
set(LLAMA_BUILD_IS_DEV         OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP                OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE                OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN                ON  CACHE BOOL "" FORCE)  # experiment: Turnip spike (backends isolated)
set(GGML_BACKEND_DL            OFF CACHE BOOL "" FORCE)

# EXPERIMENT (Adreno OpenCL): the Vulkan 1.1 driver on the Adreno 710 rejects
# every shader that uses 8-bit storage, which blocks all quantised (Q4/Q5/Q8)
# models there. Qualcomm ships a working OpenCL 3.0 driver (listed in
# /vendor/etc/public.libraries.txt), and ggml-opencl has hand-tuned Adreno
# kernels for Q4_0/Q4_K/Q6_K/Q8_0. Enable that backend for this experiment.
# The header and library paths are supplied by the (Linux/Windows) build host
# because the NDK does not ship OpenCL; see VULKAN_EXPERIMENT.md.
set(GGML_OPENCL                     OFF CACHE BOOL "" FORCE)  # Turnip spike: Vulkan only
set(GGML_OPENCL_USE_ADRENO_KERNELS  ON  CACHE BOOL "" FORCE)
# The binary-kernel DLL is only published for Windows-on-ARM; Android compiles
# the same Adreno kernels from source, so never look for that library there.
set(GGML_OPENCL_USE_ADRENO_BIN_KERNELS OFF CACHE BOOL "" FORCE)
if(DEFINED ENV{ULLM_OPENCL_INCLUDE_DIR})
    set(OpenCL_INCLUDE_DIR "$ENV{ULLM_OPENCL_INCLUDE_DIR}" CACHE PATH "" FORCE)
endif()
if(DEFINED ENV{ULLM_OPENCL_LIBRARY})
    set(OpenCL_LIBRARY "$ENV{ULLM_OPENCL_LIBRARY}" CACHE FILEPATH "" FORCE)
endif()

if(ANDROID)
    # Fixed ISA baseline for the device class: ARMv8.2 + DotProd + fp16.
    set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16" CACHE STRING "" FORCE)
endif()

add_subdirectory(llama.cpp llama.cpp)

# Turnip spike: bundled Mesa Turnip via libadrenotools (bylaws, BSD-2-Clause;
# vendored source in core-native/adrenotools). Loads a custom
# libvulkan_freedreno.so from the app's internal files dir, giving Vulkan 1.4
# on the Adreno 710 where the vendor 1.1 driver cannot compile 8-bit shaders.
# The hook .so files must land in the APK's lib dir (nativeLibraryDir), which
# adrenotools_open_libvulkan dlopens from an android namespace.
add_subdirectory(adrenotools adrenotools)

# ---------------------------------------------------------------------------
# JNI surface
# ---------------------------------------------------------------------------
add_library(universal_llm SHARED jni/universal_llm.cpp)

target_link_libraries(universal_llm PRIVATE llama adrenotools)

# liblog: llama.cpp's own logging goes to stderr, which Android discards for apps. It is
# routed to logcat from the JNI layer so the load log is available as evidence (§6.4).
if(ANDROID)
    target_link_libraries(universal_llm PRIVATE log)
endif()

# 16 KB page-size compatibility (BUILD_SPEC §4). NDK r29 aligns by default;
# set it explicitly so the requirement is visible in the build and survives a
# toolchain change.
target_link_options(universal_llm PRIVATE
    "-Wl,-z,max-page-size=16384"
    "-Wl,--gc-sections")

target_compile_options(universal_llm PRIVATE -fvisibility=hidden)
