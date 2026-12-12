package com.universalllm.app.engine.contract

import com.universalllm.app.engine.planner.FitBadge

/**
 * The types of the §7/§12B shared contract that the engine produces for the Explore tab.
 *
 * The UI track codes against `FakeEngine` using these same names; the swap to `RealEngine` is
 * meant to be one line. Keep this file additive: adding fields is safe, renaming is not.
 *
 * One deliberate deviation from the spec's declaration: [GgufFile.badge] is **nullable**.
 * A badge is a plan against *this* device, and a plan needs the remote GGUF header. The
 * detail call peeks the most useful files (see `RemoteModels.peekLimit`) and leaves the rest
 * `null` rather than inventing a verdict from the file size alone. `null` means "not inspected
 * yet", and the UI can show that honestly.
 */
typealias Badge = FitBadge

data class ModelSummary(
    val repoId: String,
    val name: String,
    val description: String,
    val downloads: Long,
    val stars: Int,
    /** "3 days ago", "2 months ago", or "unknown" when the API has no timestamp. */
    val updatedAgo: String,
    val staffPick: Boolean,
    /**
     * Capability labels derived from the repo's HF tags at search time (e.g. "Vision",
     * "Tool calling", "Reasoning"). They describe the model, not this phone.
     */
    val capabilities: List<String> = emptyList(),
)

data class GgufFile(
    /** Path inside the repo, e.g. `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` (shard 1 for split sets). */
    val name: String,
    val quant: String,
    /** Total bytes of the file, or of the whole shard set when [shardCount] > 1. */
    val sizeBytes: Long,
    val badge: Badge?,
    val recommended: Boolean,
    /**
     * Weights the planner keeps resident (hot bytes). Excludes KV and the compute buffer,
     * which the plan JSON reports separately.
     */
    val ramPinnedBytes: Long,
    /** Weights expected to be streamed from flash (`weightsBytes - hotBytes`). */
    val flashStreamedBytes: Long,
    /** LFS SHA-256 (`lfs.oid`). Null only for non-LFS files, which are then unverified. */
    val sha256: String? = null,
    val shardCount: Int = 1,
)

data class ModelDetail(
    val summary: ModelSummary,
    val files: List<GgufFile>,
    val parameters: String,
    val architecture: String,
    val formats: List<String>,
    val capabilities: List<String>,
    val readme: String,
)

data class LocalModel(
    val name: String,
    val path: String,
    val sizeBytes: Long,
    val quant: String,
    val format: String,
    val lastUsedAgo: String,
)

enum class DownloadState { Queued, Downloading, Verifying, Done, Failed, Cancelled }

/**
 * One download's progress across all shards.
 *
 * [bytesDownloaded] and [totalBytes] are **overall** (all shards), while [file] names the shard
 * currently being transferred. A UI progress bar can therefore use [percent] directly.
 */
data class DownloadProgress(
    val repoId: String,
    val file: String,
    val bytesDownloaded: Long,
    val totalBytes: Long,
    val bytesPerSecond: Double,
    val filesDone: Int,
    val filesTotal: Int,
    val state: DownloadState,
    val sha256: String? = null,
    val error: String? = null,
) {
    val percent: Double
        get() = if (totalBytes <= 0L) 0.0 else (bytesDownloaded * 100.0 / totalBytes).coerceIn(0.0, 100.0)

    val verified: Boolean get() = state == DownloadState.Done && sha256 != null
}
