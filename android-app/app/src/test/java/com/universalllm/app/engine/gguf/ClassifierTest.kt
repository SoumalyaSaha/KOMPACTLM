package com.universalllm.app.engine.gguf

import org.junit.Assert.assertEquals
import org.junit.Test

class ClassifierTest {

    private fun tensor(name: String, size: Long = 100) =
        GgufTensor(name, listOf(10), 0, 0, size)

    private fun info(tensors: List<GgufTensor>, experts: Int? = null) = GgufInfo(
        version = 3,
        arch = "llama",
        name = null,
        fileType = null,
        alignment = 32,
        dataStart = 0,
        fileSize = 1000,
        tensorCount = tensors.size,
        kvCount = 0,
        tensors = tensors,
        blockCount = 2,
        embeddingLength = 896,
        headCount = 14,
        headCountKv = listOf(2),
        headCountKvIsArray = false,
        keyLength = 64,
        valueLength = 64,
        contextLength = 4096,
        expertCount = experts,
        expertUsedCount = if (experts != null) 2 else null,
        slidingWindow = null,
        hasChatTemplate = false,
        tokenizerModel = "gpt2",
    )

    @Test
    fun denseModelWhenNoExpertsAndNoLookupTensors() {
        val m = info(listOf(tensor("token_embd.weight"), tensor("blk.0.ffn_gate.weight")))
        assertEquals(ModelClass.Dense, Classifier.classifyModel(m))
    }

    @Test
    fun sparseMoeWhenExpertCountAboveOne() {
        val m = info(listOf(tensor("blk.0.ffn_gate_exps.weight")), experts = 64)
        assertEquals(ModelClass.SparseMoE, Classifier.classifyModel(m))
    }

    @Test
    fun expertCountOfOneIsStillDense() {
        val m = info(listOf(tensor("blk.0.ffn_gate_inp.weight")), experts = 1)
        assertEquals(ModelClass.Dense, Classifier.classifyModel(m))
    }

    @Test
    fun lookupModelWhenPerLayerEmbeddingTensorPresent() {
        val m = info(listOf(tensor("per_layer_token_embd.weight"), tensor("blk.0.ffn_gate.weight")))
        assertEquals(ModelClass.Lookup, Classifier.classifyModel(m))
    }

    @Test
    fun hotTensorNames() {
        listOf(
            "token_embd.weight",
            "output.weight",
            "output_norm.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_output.weight",
            "blk.0.attn_q_norm.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.attn_norm.weight",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate_shexp.weight",
        ).forEach { name ->
            assertEquals("expected Hot for $name", TensorClass.Hot, Classifier.classifyTensor(name))
        }
    }

    @Test
    fun routedExpertsAreCold() {
        listOf(
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ).forEach { name ->
            assertEquals("expected ExpertCold for $name", TensorClass.ExpertCold, Classifier.classifyTensor(name))
        }
    }

    @Test
    fun lookupTensorsAreCold() {
        listOf(
            "per_layer_token_embd.weight",
            "per_layer_model_proj.weight",
        ).forEach { name ->
            assertEquals("expected LookupCold for $name", TensorClass.LookupCold, Classifier.classifyTensor(name))
        }
    }

    @Test
    fun denseFeedForwardIsLayerStream() {
        listOf(
            "blk.3.ffn_gate.weight",
            "blk.3.ffn_up.weight",
            "blk.3.ffn_down.weight",
        ).forEach { name ->
            assertEquals("expected LayerStream for $name", TensorClass.LayerStream, Classifier.classifyTensor(name))
        }
    }

    @Test
    fun unknownNamesDefaultToLayerStreamAndNeverThrow() {
        listOf("something_new", "", "blk.", "rope_freqs.weight").forEach { name ->
            assertEquals(TensorClass.LayerStream, Classifier.classifyTensor(name))
        }
    }

    @Test
    fun bytesByClassSumsToTensorBytes() {
        val m = info(
            listOf(
                tensor("token_embd.weight", 1000),
                tensor("blk.0.attn_q.weight", 500),
                tensor("blk.0.ffn_gate.weight", 2000),
                tensor("blk.0.ffn_gate_exps.weight", 3000),
                tensor("per_layer_token_embd.weight", 400),
            ),
            experts = 8,
        )
        val byClass = Classifier.bytesByClass(m)
        assertEquals(3000L, byClass[TensorClass.ExpertCold])
        assertEquals(400L, byClass[TensorClass.LookupCold])
        assertEquals(2000L, byClass[TensorClass.LayerStream])
        assertEquals(1500L, byClass[TensorClass.Hot])
        assertEquals(m.tensorBytes, byClass.values.sum())
    }
}
