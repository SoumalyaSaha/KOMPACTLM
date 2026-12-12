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
     * The loaded model's chat template ("" when no model is loaded), for reasoning
     * capability detection in Kotlin. Never hardcode a model name for that decision.
     */
    external fun chatTemplate(): String

    /**
     * Loads a GGUF model with mmap. [configJson] keys: nCtx, nBatch, nThreads, nThreadsBatch,
     * mlock, kvType ("q8_0" | "f16" | "q4_0").
     *
     * Returns {"v":1,"ok":true,"loadMs":…,"ctx":…,"kvFallback":bool} or
     * {"v":1,"ok":false,"error":"…"}.
     */
    external fun loadModel(path: String, configJson: String): String

    /** Runs one chat completion. Token bytes are delivered to [sink] on this (blocking) thread. */
    external fun generate(messagesJson: String, paramsJson: String, sink: NativeTokenSink): String

    /** Counts chat-template + content tokens for [messages]; -1 on failure. */
    external fun countPromptTokens(messagesJson: String): Int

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

    /**
     * Sequential and random read throughput of [path] (BUILD_SPEC §6.3). Reads up to
     * [totalBytes] in [blockSize] blocks sequentially, then reads [randomPercent] percent of
     * that block count again in random order (100 = the same volume, for a fair comparison).
     * Uses `O_DIRECT` when the filesystem allows it and reports which path was taken.
     *
     * Returns {"v":1,"ok":true,"direct":bool,"seqMBps":…,"randMBps":…,…}.
     */
    external fun benchFileRead(
        path: String,
        totalBytes: Long,
        blockSize: Int,
        randomPercent: Int,
    ): String

    /**
     * RAM bandwidth: `memcpy` of [bytes] bytes, best of [rounds]. Native because a 256 MB
     * array pair does not fit the app's ART heap. Returns {"v":1,"ok":true,"mbps":…}.
     */
    external fun benchRamBandwidth(bytes: Int, rounds: Int): String
}

/**
 * Internal byte-level sink. The public `TokenSink.onToken(String)` is assembled in Kotlin so
 * UTF-8 splitting is covered by host tests (`Utf8AccumulatorTest`).
 */
interface NativeTokenSink {
    fun onTokenBytes(bytes: ByteArray)
}
