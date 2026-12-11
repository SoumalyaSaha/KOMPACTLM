package com.universalllm.app.engine.gguf

/**
 * GGUF classifier (BUILD_SPEC §6.2).
 *
 * The model class decides which planner formula applies; the per-tensor class feeds `hot_bytes`
 * and the streamed-bytes arithmetic in §6.4. Unknown names must never fail — they default to
 * [TensorClass.LayerStream].
 */
enum class ModelClass { Dense, SparseMoE, Lookup }

enum class TensorClass { Hot, LayerStream, ExpertCold, LookupCold }

object Classifier {

    /** Large embedding-lookup tensors used by per-layer-embedding models (Gemma 3n / PLE). */
    private val LOOKUP_MARKERS = listOf(
        "per_layer_token_embd",
        "per_layer_token_proj",
        "per_layer_model_proj",
    )

    fun classifyModel(info: GgufInfo): ModelClass {
        val experts = info.expertCount ?: 0
        if (experts > 1) return ModelClass.SparseMoE
        if (info.tensors.any { t -> LOOKUP_MARKERS.any { t.name.contains(it) } }) {
            return ModelClass.Lookup
        }
        return ModelClass.Dense
    }

    fun classifyTensor(name: String): TensorClass = when {
        LOOKUP_MARKERS.any { name.contains(it) } -> TensorClass.LookupCold

        // Routed experts first: "blk.N.ffn_*_exps" must not fall through to Hot via ffn_gate_inp.
        name.contains("_exps") -> TensorClass.ExpertCold

        // Shared experts stay resident.
        name.contains("_shexp") -> TensorClass.Hot

        // Embedding and output matrices.
        name.startsWith("token_embd") -> TensorClass.Hot
        name.startsWith("output") -> TensorClass.Hot

        // Every norm, including QK-norms and per-layer ffn/post norms.
        name.contains("_norm") -> TensorClass.Hot

        // Attention weights (attn_q/k/v/output). MoE routers live under ffn_ but are Hot.
        name.contains("attn_") -> TensorClass.Hot
        name.contains("ffn_gate_inp") -> TensorClass.Hot

        // Dense feed-forward blocks are the streaming layer.
        name.contains(".ffn_") -> TensorClass.LayerStream

        // Per BUILD_SPEC §6.2: unknown names default to LayerStream, never an error.
        else -> TensorClass.LayerStream
    }

    /** Convenience for the planner: bytes per class. */
    fun bytesByClass(info: GgufInfo): Map<TensorClass, Long> {
        val out = LinkedHashMap<TensorClass, Long>()
        for (t in info.tensors) {
            val c = classifyTensor(t.name)
            out[c] = (out[c] ?: 0L) + t.size
        }
        return out
    }
}
