package com.universalllm.app.engine.contract

import com.universalllm.app.engine.reasoning.ReasoningCapability
import com.universalllm.app.engine.reasoning.ReasoningEffort
import kotlinx.coroutines.flow.Flow

/**
 * The shared contract from BUILD_SPEC §12B. This is the *only* surface the UI track codes
 * against; `FakeEngine` and `RealEngine` both implement it, so integration is one line.
 *
 * The data types below marked "engine-defined" are the ones §12B names but does not spell out.
 * They are additive by policy: fields may be added, but existing names and shapes must not
 * change without the UI track agreeing.
 */
interface Engine {

    /** Explore: search Hugging Face (GGUF only). Emits one finished page per collection. */
    fun searchModels(query: String): Flow<List<ModelSummary>>

    /** Explore: repo detail with pre-download fit badges, README and metadata. */
    fun modelDetail(repoId: String): Flow<ModelDetail>

    /** Explore: resumable, SHA-256-verified download. */
    fun downloadModel(repoId: String, file: String): Flow<DownloadProgress>

    /** Library: models on disk, most recently used first. */
    fun listLocalModels(): Flow<List<LocalModel>>

    /** Library: deletes the model and every shard. */
    fun deleteModel(path: String)

    /** Loaded Instances: planner-gated load, emitting progress then the final state. */
    fun loadModel(path: String, config: LoadConfig): Flow<LoadState>

    /** Loaded Instances: frees ctx, model and backend memory. */
    fun eject(): Flow<EjectResult>

    /** Chat: streaming tokens followed by exactly one terminal event. */
    fun generate(messages: List<ChatMessage>, params: SamplerParams): Flow<TokenEvent>

    /** Chat stop button. Safe when nothing is generating. */
    fun cancelGeneration()

    /** Task Manager: a snapshot every 500 ms while collected. */
    fun telemetry(): Flow<TelemetrySnapshot>

    /** Local Model Defaults. */
    fun getDefaults(): Flow<ModelDefaults>

    fun setDefaults(defaults: ModelDefaults)

    /**
     * Chat: the reasoning control the loaded model supports, or null when nothing is loaded.
     * Detected from the model's chat template, never from its name. Additive with a default
     * so existing implementations keep compiling.
     */
    fun reasoningCapability(): ReasoningCapability? = null
}

// ---- engine-defined types -------------------------------------------------------------------

/** `role` is `system`, `user` or `assistant`, matching the chat template. */
data class ChatMessage(val role: String, val content: String)

/**
 * Sampling parameters as the Chat sheet exposes them. Defaults match llama.cpp's usual
 * chat-oriented values; [maxTokens] is the only hard stop.
 */
data class SamplerParams(
    val temperature: Float = 0.7f,
    val topP: Float = 0.95f,
    val topK: Int = 40,
    val minP: Float = 0.05f,
    val repeatPenalty: Float = 1.1f,
    val maxTokens: Int = 2048,
    val seed: Int = -1,
    val reasoningEffort: ReasoningEffort = ReasoningEffort.DEFAULT,
)

/**
 * Load request. `null` means "let the planner decide": `nCtx` becomes AutoFit, `nThreads`
 * becomes the performance-core count. A non-null `nCtx` larger than AutoFit is rejected rather
 * than allowed to OOM.
 */
data class LoadConfig(
    val nCtx: Int? = null,
    val nThreads: Int? = null,
    /** Guardrail preset name: Off / Relaxed / Balanced / Strict. */
    val guardrail: String = "Balanced",
    /** `q8_0` (default) or `q4_0` / `f16`. */
    val kvType: String = "q8_0",
    /** The user confirmed the streamed (slow) tier after a `NeedsConfirmation` event. */
    val allowStreamed: Boolean = false,
)

sealed interface LoadState {
    data class Loading(val path: String) : LoadState

    /**
     * The model fits only as a streamed (slow) tier: the UI must confirm before loading.
     * Nothing has been loaded or freed at this point, so cancel leaves the previous model
     * state untouched. Confirm by calling `loadModel` again with `LoadConfig.allowStreamed`.
     */
    data class NeedsConfirmation(
        val path: String,
        val label: String,
        val speedClass: String,
        val streamedMarginBytes: Long,
        val explanation: String,
    ) : LoadState

    data class Loaded(
        val path: String,
        val ctx: Int,
        val nBatch: Int,
        val nThreads: Int,
        val loadMs: Double,
        val kvFallback: Boolean,
        val badge: Badge?,
        val explanation: String,
    ) : LoadState

    data class Failed(
        val error: String,
        /** The planner's own words when the load was refused, so the UI can show *why*. */
        val explanation: String? = null,
    ) : LoadState
}

data class EjectResult(val wasLoaded: Boolean, val ms: Double)

data class GenerationStats(
    val promptTokens: Int,
    val generatedTokens: Int,
    val prefillMs: Double,
    val decodeMs: Double,
    val tokPerSec: Double,
    val cancelled: Boolean,
    /**
     * True when the native loop stopped because `maxTokens` was reached, not because the model
     * emitted an end-of-generation token. Defaults false so older callers stay source-compatible.
     */
    val hitOutputLimit: Boolean = false,
)

sealed interface TokenEvent {
    data class Token(val text: String) : TokenEvent
    data class Done(val stats: GenerationStats) : TokenEvent
    data class Error(val message: String) : TokenEvent
}

/** Task Manager row. Byte fields are already converted to MiB for direct display. */
data class TelemetrySnapshot(
    val cpuName: String,
    val cpuTempC: Float,
    val thermalStatus: String,
    val memTotalMb: Long,
    val memUsedByOsMb: Long,
    val memUsedByModelMb: Long,
    val memFreeMb: Long,
    val modelResidentMb: Long,
    val modelMappedMb: Long,
    val flashReadMBps: Float,
    val majorFaultsPerSec: Float,
    val processCpuPct: Float,
    val batteryTempC: Float,
    val tokPerSec: Float,
)

/** Persisted by `RealEngine`; every field is safe to send back verbatim. */
data class ModelDefaults(
    val minAutoFitCtx: Int = 2048,
    val guardrail: String = "Balanced",
    val kvType: String = "q8_0",
    /** 0 = derive from the performance-core count. */
    val threads: Int = 0,
    val temperature: Float = 0.7f,
    val topP: Float = 0.95f,
    val topK: Int = 40,
    val maxTokens: Int = 2048,
    val prefetch: Boolean = false,
    val hfToken: String = "",
)
