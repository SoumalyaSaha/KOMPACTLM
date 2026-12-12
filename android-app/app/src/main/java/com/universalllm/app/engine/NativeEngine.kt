package com.universalllm.app.engine

import com.universalllm.app.Native
import com.universalllm.app.NativeTokenSink

/**
 * Kotlin-side engine handle over the JNI surface (BUILD_SPEC §6.5/§7).
 *
 * Responsibilities kept here instead of native code:
 *   * JSON marshalling,
 *   * UTF-8 assembly of token pieces ([Utf8Accumulator]) so it is covered by host tests,
 *   * turning native error replies into exceptions,
 *   * a single place that knows the config/param key names.
 *
 * Threading: [load], [generate] and [eject] block. Call them from Dispatchers.Default (or a
 * dedicated thread). [cancel] is safe from any thread, and must NOT be called from inside the
 * token callback of the same generation (it would work, but the callback runs on the generate
 * thread — use another thread/coroutine for the cancel button).
 */
object NativeEngine {

    class EngineException(message: String) : RuntimeException(message)

    data class Config(
        val nCtx: Int = 4096,
        val nBatch: Int = 512,
        val nThreads: Int = 4,
        val nThreadsBatch: Int = 4,
        val mlock: Boolean = false,
        val kvType: String = "q8_0",
        /**
         * Route llama.cpp's own log to logcat. Used by the M3 validation run to capture the
         * "compute buffer size" and "KV self size" lines; not enabled for normal loads.
         */
        val verbose: Boolean = false,
        /**
         * v2 E1 research: false disables llama.cpp's extra buffer types (weight repacking),
         * the `-nr/--no-repack` equivalent. Used to measure repack's anonymous-memory cost.
         */
        val noRepack: Boolean = false,
        /** v2 E1 research: log every graph node name/op through cb_eval instead of running. */
        val dumpNodes: Boolean = false,
        /** v2 E2 research: append per-layer selected expert ids to <filesDir>/moe-trace.txt. */
        val traceMoe: Boolean = false,
    )

    data class LoadResult(
        val loadMs: Double,
        val ctx: Int,
        val nBatch: Int,
        val nThreads: Int,
        val kvFallback: Boolean,
    )

    data class Params(
        val maxTokens: Int = 128,
        val temperature: Float = 0.7f,
        val topK: Int = 40,
        val topP: Float = 0.95f,
        val minP: Float = 0.05f,
        val repeatPenalty: Float = 1.1f,
        val repeatLastN: Int = 64,
        val seed: Int = -1,
        /**
         * Benchmark-only: keep generating past end-of-generation so a timed run measures
         * throughput instead of stopping after one short answer. Never set from the UI path.
         */
        val ignoreEos: Boolean = false,
        /** Reasoning throttle; DEFAULT preserves the template's own behaviour. */
        val reasoningEffort: com.universalllm.app.engine.reasoning.ReasoningEffort =
            com.universalllm.app.engine.reasoning.ReasoningEffort.DEFAULT,
    )

    data class GenStats(
        val cancelled: Boolean,
        val sinkError: Boolean,
        val promptTokens: Int,
        val generatedTokens: Int,
        val prefillMs: Double,
        val decodeMs: Double,
        val tokPerSec: Double,
        val kvReused: Int,
        val turnsDropped: Int,
        /** Native stopped because `maxTokens` was reached, not on an end-of-generation token. */
        val hitOutputLimit: Boolean = false,
        /** Sustained throughput over consecutive ~5 s windows, in order. */
        val windowTokPerSec: List<Double> = emptyList(),
    )

    data class EjectResult(val wasLoaded: Boolean, val ms: Double)

    data class Message(val role: String, val content: String)

    fun load(path: String, config: Config = Config()): LoadResult {
        val configJson = Json.obj(
            "v" to 1,
            "nCtx" to config.nCtx,
            "nBatch" to config.nBatch,
            "nThreads" to config.nThreads,
            "nThreadsBatch" to config.nThreadsBatch,
            "mlock" to config.mlock,
            "kvType" to config.kvType,
            "verbose" to config.verbose,
            "noRepack" to config.noRepack,
            "dumpNodes" to config.dumpNodes,
            "traceMoe" to config.traceMoe,
        )
        val reply = Json.parse(Native.loadModel(path, configJson))
        requireOk(reply, "loadModel")
        return LoadResult(
            loadMs = reply.double("loadMs"),
            ctx = reply.int("ctx"),
            nBatch = reply.int("nBatch"),
            nThreads = reply.int("nThreads"),
            kvFallback = reply.bool("kvFallback"),
        )
    }

    /** Chat-template + content token count, or -1 when counting fails. */
    fun countPromptTokens(messages: List<Message>): Int {
        if (messages.isEmpty()) return 0
        val messagesJson = Json.obj(
            "v" to 1,
            "messages" to messages.map { mapOf("role" to it.role, "content" to it.content) },
        )
        return Native.countPromptTokens(messagesJson)
    }

    /** Blocking chat completion. [onToken] is invoked on the calling thread with valid UTF-8. */
    fun generate(
        messages: List<Message>,
        params: Params = Params(),
        onToken: (String) -> Unit,
    ): GenStats {
        if (messages.isEmpty()) {
            android.util.Log.e("ULLM", "BUG: NativeEngine.generate called with no messages", Exception("empty messages"))
        }
        require(messages.isNotEmpty()) { "messages must not be empty" }

        val messagesJson = Json.obj(
            "v" to 1,
            "messages" to messages.map { mapOf("role" to it.role, "content" to it.content) },
        )
        val paramsJson = Json.obj(
            "v" to 1,
            "maxTokens" to params.maxTokens,
            "temperature" to params.temperature,
            "topK" to params.topK,
            "topP" to params.topP,
            "minP" to params.minP,
            "repeatPenalty" to params.repeatPenalty,
            "repeatLastN" to params.repeatLastN,
            "seed" to if (params.seed < 0) 0xFFFFFFFFL else params.seed.toLong(),
            "ignoreEos" to params.ignoreEos,
            "reasoningEffort" to params.reasoningEffort.name.lowercase(),
        )

        val accumulator = Utf8Accumulator()
        val sink = object : NativeTokenSink {
            override fun onTokenBytes(bytes: ByteArray) {
                val text = accumulator.accept(bytes)
                if (text.isNotEmpty()) onToken(text)
            }
        }

        val reply = Json.parse(Native.generate(messagesJson, paramsJson, sink))
        val tail = accumulator.flush()
        if (tail.isNotEmpty()) onToken(tail)

        requireOk(reply, "generate")
        return GenStats(
            cancelled = reply.bool("cancelled"),
            sinkError = reply.bool("sinkError"),
            promptTokens = reply.int("promptTokens"),
            generatedTokens = reply.int("generatedTokens"),
            prefillMs = reply.double("prefillMs"),
            decodeMs = reply.double("decodeMs"),
            tokPerSec = reply.double("tokPerSec"),
            kvReused = reply.int("kvReused"),
            turnsDropped = reply.int("turnsDropped"),
            hitOutputLimit = reply.bool("hitOutputLimit", false),
            windowTokPerSec = reply.arr("windowTokPerSec").mapNotNull { it.doubleOrNull() },
        )
    }

    fun cancel() = Native.cancel()

    fun eject(): EjectResult {
        val reply = Json.parse(Native.eject())
        requireOk(reply, "eject")
        return EjectResult(reply.bool("wasLoaded"), reply.double("ms"))
    }

    fun version(): JsonValue = Json.parse(Native.version())

    /** Chat template of the loaded model, or null. Used for reasoning capability detection. */
    fun chatTemplate(): String? = Native.chatTemplate().ifBlank { null }

    private fun requireOk(reply: JsonValue, call: String) {
        if (!reply.bool("ok", false)) {
            throw EngineException("$call failed: ${reply.str("error", "unknown error")}")
        }
    }
}
