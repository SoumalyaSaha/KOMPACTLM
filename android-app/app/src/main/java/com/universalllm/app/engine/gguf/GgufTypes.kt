package com.universalllm.app.engine.gguf

/** Outcome of an incremental header parse (BUILD_SPEC §6.1). */
sealed class ParseResult {
    /** The whole header (and therefore every tensor offset) was parsed. */
    data class Ok(val info: GgufInfo) : ParseResult()

    /**
     * The supplied prefix ended mid-structure. [atLeast] is the total number of bytes from the
     * start of the file that the parser needs next. It is strictly greater than the prefix size
     * and never larger than the file.
     */
    data class NeedMore(val atLeast: Long) : ParseResult()

    /** The bytes are not a GGUF header, or they are inconsistent with the known file size. */
    data class Error(val message: String, val atOffset: Long = -1L) : ParseResult()
}

/**
 * One tensor as described by the tensor-info section.
 *
 * [size] is derived from offsets (BUILD_SPEC §6.1): the next tensor's offset minus this one's,
 * and for the last tensor the end of the file minus [GgufInfo.dataStart]. It is never taken from
 * a quantisation table.
 */
data class GgufTensor(
    val name: String,
    val dims: List<Long>,
    val type: Int,
    val offset: Long,
    val size: Long,
) {
    /** Element count, e.g. 151936 × 896 = 136,134,656. */
    val elements: Long get() = dims.fold(1L) { acc, d -> acc * d }

    /** Bytes per element implied by the file, not by a table. Useful as a sanity check. */
    val bytesPerElement: Double get() = if (elements == 0L) 0.0 else size.toDouble() / elements
}

/**
 * Everything the engine and planner need from a GGUF header.
 *
 * For a split model this describes *shard 1*; [fileSize] is that shard's size, and
 * [totalModelBytes] carries the sum of all shards once known (see GgufInspector).
 */
data class GgufInfo(
    val version: Int,
    val arch: String?,
    val name: String?,
    val fileType: Int?,
    val alignment: Int,
    val dataStart: Long,
    val fileSize: Long,
    val tensorCount: Int,
    val kvCount: Int,
    val tensors: List<GgufTensor>,
    val blockCount: Int?,
    val embeddingLength: Int?,
    val headCount: Int?,
    val headCountKv: List<Int>?,
    val headCountKvIsArray: Boolean,
    val keyLength: Int?,
    val valueLength: Int?,
    val contextLength: Int?,
    val expertCount: Int?,
    val expertUsedCount: Int?,
    val slidingWindow: Int?,
    val hasChatTemplate: Boolean,
    val tokenizerModel: String?,
    /** Sum of shard sizes for split models; equals [fileSize] for single-file models. */
    val totalModelBytes: Long = fileSize,
    /** Zero-based shard index when the filename matches `*-0000N-of-0000M.gguf`. */
    val shardIndex: Int? = null,
    val shardCount: Int? = null,
) {
    val tensorBytes: Long get() = tensors.sumOf { it.size }

    val isSplit: Boolean get() = (shardCount ?: 1) > 1

    /** Bytes a single KV entry costs per token on average (per-layer aware). */
    fun headCountKvForLayer(layer: Int): Int? {
        val list = headCountKv ?: return null
        return when {
            list.isEmpty() -> null
            layer in list.indices -> list[layer]
            else -> list.last()
        }
    }

    /** Falls back to the scalar head count when the GGUF omits a key/value length. */
    fun effectiveKeyLength(): Int? = keyLength ?: embeddingLength?.let { e ->
        headCount?.takeIf { it > 0 }?.let { h -> e / h }
    }

    fun effectiveValueLength(): Int? = valueLength ?: effectiveKeyLength()

    /** Vocabulary size from the token embedding matrix, when the model has one. */
    fun vocabSize(): Long? =
        tensors.firstOrNull { it.name.startsWith("token_embd") }
            ?.dims?.getOrNull(1)?.takeIf { it > 0 }
}
