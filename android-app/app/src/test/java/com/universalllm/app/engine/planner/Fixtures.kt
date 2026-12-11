package com.universalllm.app.engine.planner

import com.universalllm.app.engine.gguf.GgufInfo
import com.universalllm.app.engine.gguf.GgufTensor
import com.universalllm.app.engine.profiler.DeviceProfileLike

/**
 * Hand-built GGUFs whose shapes are real and whose sizes are arithmetically checkable.
 *
 * These are deliberately *not* copies of a real file: the planner must be correct for shapes it
 * has never seen, and a fixture derived from the planner's own arithmetic would test nothing.
 */
object Fixtures {

    const val MB = 1024L * 1024

    private fun tensor(
        name: String,
        dims: List<Long>,
        bytesPerWeight: Double,
        offset: Long,
    ): GgufTensor {
        val elements = dims.fold(1L) { acc, d -> acc * d }
        val size = (elements * bytesPerWeight).toLong().coerceAtLeast(1L)
        return GgufTensor(name, dims, type = 12, offset = offset, size = size)
    }

    /** A Qwen2.5-0.5B shape: 24 layers, n_embd 896, n_ff 4864, GQA 14/2, head_dim 64. */
    fun qwen05b(
        layers: Int = 24,
        embd: Int = 896,
        ffn: Int = 4864,
        heads: Int = 14,
        headsKv: List<Int>? = List(layers) { 2 },
        vocab: Int = 151936,
        ctx: Int = 32768,
        bytesPerWeight: Double = 0.6,
        experts: Int? = null,
        slidingWindow: Int? = null,
        extra: List<Pair<String, List<Long>>> = emptyList(),
    ): GgufInfo {
        val tensors = ArrayList<GgufTensor>()
        var offset = 0L

        fun add(name: String, vararg dims: Long) {
            val t = tensor(name, dims.toList(), bytesPerWeight, offset)
            tensors += t
            offset += t.size
        }

        add("token_embd.weight", embd.toLong(), vocab.toLong())
        add("output_norm.weight", embd.toLong())
        add("output.weight", embd.toLong(), vocab.toLong())

        for (blk in 0 until layers) {
            val kvDim = if (heads > 0) {
                (embd / heads).toLong() * (headsKv?.getOrNull(blk) ?: heads)
            } else {
                0L
            }
            add("blk.$blk.attn_norm.weight", embd.toLong())
            add("blk.$blk.attn_q.weight", embd.toLong(), embd.toLong())
            add("blk.$blk.attn_k.weight", embd.toLong(), kvDim)
            add("blk.$blk.attn_v.weight", embd.toLong(), kvDim)
            add("blk.$blk.attn_output.weight", embd.toLong(), embd.toLong())
            add("blk.$blk.ffn_norm.weight", embd.toLong())
            if (experts != null) {
                // Routed experts as GGUF stores them: one tensor holding all experts.
                add("blk.$blk.ffn_gate_inp.weight", embd.toLong(), experts.toLong())
                add("blk.$blk.ffn_gate_exps.weight", embd.toLong(), ffn.toLong(), experts.toLong())
                add("blk.$blk.ffn_up_exps.weight", embd.toLong(), ffn.toLong(), experts.toLong())
                add("blk.$blk.ffn_down_exps.weight", ffn.toLong(), embd.toLong(), experts.toLong())
            } else {
                add("blk.$blk.ffn_gate.weight", embd.toLong(), ffn.toLong())
                add("blk.$blk.ffn_up.weight", embd.toLong(), ffn.toLong())
                add("blk.$blk.ffn_down.weight", ffn.toLong(), embd.toLong())
            }
        }

        for ((name, dims) in extra) add(name, *dims.toLongArray())

        val total = tensors.sumOf { it.size }
        return GgufInfo(
            version = 3,
            arch = "qwen2",
            name = "synthetic",
            fileType = 15,
            alignment = 32,
            dataStart = 4096,
            fileSize = total,
            tensorCount = tensors.size,
            kvCount = 40,
            tensors = tensors,
            blockCount = layers,
            embeddingLength = embd,
            headCount = heads,
            headCountKv = headsKv,
            headCountKvIsArray = headsKv != null,
            keyLength = if (heads > 0) embd / heads else null,
            valueLength = if (heads > 0) embd / heads else null,
            contextLength = ctx,
            expertCount = experts,
            expertUsedCount = if (experts != null) maxOf(1, experts / 4) else null,
            slidingWindow = slidingWindow,
            hasChatTemplate = true,
            tokenizerModel = "gpt2",
        )
    }

    /** Gemma-3n-ish: a big per-layer embedding table that streams one row at a time. */
    fun lookupModel(layers: Int = 30, embd: Int = 2048, vocab: Int = 262144): GgufInfo {
        val tensors = ArrayList<GgufTensor>()
        var offset = 0L

        fun add(name: String, bpw: Double, vararg dims: Long) {
            val t = tensor(name, dims.toList(), bpw, offset)
            tensors += t
            offset += t.size
        }

        add("token_embd.weight", 0.6, embd.toLong(), vocab.toLong())
        // All layers' per-token rows, stacked: one column per token id.
        add("per_layer_token_embd.weight", 0.6, (embd.toLong() * layers), vocab.toLong())
        for (blk in 0 until layers) {
            add("blk.$blk.attn_q.weight", 0.6, embd.toLong(), embd.toLong())
            add("blk.$blk.ffn_gate.weight", 0.6, embd.toLong(), (embd * 4).toLong())
        }

        val total = tensors.sumOf { it.size }
        return GgufInfo(
            version = 3, arch = "gemma3n", name = "lookup", fileType = 15, alignment = 32,
            dataStart = 4096, fileSize = total, tensorCount = tensors.size, kvCount = 30,
            tensors = tensors, blockCount = layers, embeddingLength = embd, headCount = 8,
            headCountKv = List(layers) { 1 }, headCountKvIsArray = true,
            keyLength = embd / 8, valueLength = embd / 8, contextLength = 8192,
            expertCount = null, expertUsedCount = null, slidingWindow = 512,
            hasChatTemplate = true, tokenizerModel = "gemma",
        )
    }
}

/** A fake device so a 24 GB phone and a 1 GB phone can both be tested. */
data class FakeDevice(
    override val memAvailableBytes: Long,
    override val freeStorageBytes: Long = 32L * 1024 * 1024 * 1024,
    override val flashSeqMBps: Double = 1000.0,
    override val ramMBps: Double = 10_000.0,
    override val flashMeasured: Boolean = true,
    override val ramMeasured: Boolean = true,
) : DeviceProfileLike
