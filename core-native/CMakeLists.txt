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
set(LLAMA_BUILD_COMMON         ON  CACHE BOOL "" FORCE)  # chat templates with kwargs + tools
set(LLAMA_CURL                 OFF CACHE BOOL "" FORCE)
# Report "1.1.1", not "1.1.1-dev", so the pinned tag is visible at runtime.
set(LLAMA_BUILD_IS_DEV         OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP                OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE                OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL            OFF CACHE BOOL "" FORCE)

if(ANDROID)
    # Fixed ISA baseline for the device class: ARMv8.2 + DotProd + fp16.
    set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16" CACHE STRING "" FORCE)
endif()

add_subdirectory(llama.cpp llama.cpp)

# ---------------------------------------------------------------------------
# JNI surface
# ---------------------------------------------------------------------------
add_library(universal_llm SHARED jni/universal_llm.cpp)

target_link_libraries(universal_llm PRIVATE llama llama-common)
# common's headers (chat.h) are not exported by its target.
target_include_directories(universal_llm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/common)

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
