package com.universalllm.app

/**
 * JNI entry point. Loaded once per process.
 *
 * Payload contracts are documented in `core-native/SCHEMAS.md`.
 * All blocking calls must be made from a background dispatcher (BUILD_SPEC §7).
 */
object Native {

    init {
        System.loadLibrary("universal_llm")
    }

    /**
     * Returns JSON: {"v":1,"llama":"<version>","system":"<cpu backend info>"}
     */
    external fun version(): String

    /**
     * Loads a GGUF model with mmap. [configJson] keys: nCtx, nBatch, nThreads, nThreadsBatch,
     * mlock, kvType ("q8_0" | "f16" | "q4_0").
     *
     * Returns {"v":1,"ok":true,"loadMs":…,"ctx":…,"kvFallback":bool} or
     * {"v":1,"ok":false,"error":"…"}.
     */
    external fun loadModel(path: String, configJson: String): String

    /**
     * Runs one chat completion. Token bytes are delivered to [sink] on this (blocking) thread.
     * Returns a stats JSON object; see SCHEMAS.md.
     */
    external fun generate(messagesJson: String, paramsJson: String, sink: NativeTokenSink): String

    /** Sets the cancel flag. Safe to call from any thread while generate() is running. */
    external fun cancel()

    /** Frees context, model and allocator arenas. Idempotent. Returns {"ok":true,"ms":…}. */
    external fun eject(): String

    /**
     * Best-effort eviction of a model file's clean page-cache pages (`posix_fadvise` with
     * POSIX_FADV_DONTNEED). Useful after eject() on memory-constrained devices: without it the
     * kernel can hold hundreds of MB of a model nobody is using. Returns false if it could not.
     */
    external fun dropFileCache(path: String): Boolean
}

/**
 * Internal byte-level sink. The public `TokenSink.onToken(String)` is assembled in Kotlin so
 * UTF-8 splitting is covered by host tests (`Utf8AccumulatorTest`).
 */
interface NativeTokenSink {
    fun onTokenBytes(bytes: ByteArray)
}
