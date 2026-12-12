package com.universalllm.app.engine.compression

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Pillar 3 acceptance gates (spec 9.5) on a planted English technical corpus.
 *
 * The corpus plants known constraints, code signatures and correction pairs; the test
 * measures recall in the rendered 600-token memory block, supersession staleness, the
 * token cap, the no-loop rule, determinism and persistence.
 */
class CompressionGatesTest {

    private val counter = HeuristicTokenCounter()

    private fun turn(id: Long, role: Role, text: String) = ChatTurn(
        id = id,
        role = role,
        text = text,
        createdAtMs = id * 1_000,
        tokenCount = HeuristicTokenCounter.estimate(text),
    )

    private fun filler(tag: String) = buildString {
        append("Explanation of $tag. ")
        repeat(14) {
            append("A transformer layer mixes information across positions through attention, ")
            append("and the feed-forward path refines each position independently. ")
        }
    }

    private val plantedConstraints = listOf(
        "must keep the model fully offline, no network calls at inference time",
        "must support unrooted devices and arm64 only",
        "the memory block must never exceed 600 tokens",
        "must not use the GPU while the model is streaming",
        "must reserve at least 320 MiB for the watchdog floor",
        "must clear the KV cache before any rebuild",
        "must keep provenance for every retained item",
        "must disable rolling compression below 2048 context",
    )

    private val plantedSignatures = listOf(
        "fun computeAttention(query: Tensor, key: Tensor): Tensor",
        "class SparseMoePageManager(cache: Cache, heat: Heatmap)",
        "fun replayRouterTrace(trace: ByteArray, policy: Policy): Double",
        "interface ContextCompressor { suspend fun maybeCompress(r: CompressionRequest) }",
        "const val MAX_CTX_CAP = 32768",
    )

    private fun corpus(): List<ChatTurn> {
        val turns = ArrayList<ChatTurn>()
        var id = 1L
        for (c in plantedConstraints) {
            turns.add(turn(id++, Role.USER, c))
            turns.add(turn(id++, Role.ASSISTANT, filler("background ${id}")))
        }
        turns.add(turn(id++, Role.USER, "use Vulkan for the GPU backend"))
        turns.add(turn(id++, Role.ASSISTANT, filler("vulkan planning")))
        turns.add(turn(id++, Role.USER, "correction: do not use Vulkan, use OpenCL instead"))
        turns.add(turn(id++, Role.ASSISTANT, filler("opencl planning")))
        for (s in plantedSignatures) {
            turns.add(turn(id++, Role.ASSISTANT, s))
            turns.add(turn(id++, Role.ASSISTANT, filler("implementation note ${id}")))
        }
        // Repeated paragraph to exercise dedup.
        val repeated = "The planner must be deterministic and the same input must produce the same plan every time. "
        turns.add(turn(id++, Role.ASSISTANT, repeated.repeat(6)))
        turns.add(turn(id++, Role.ASSISTANT, repeated.repeat(6)))
        for (i in 0 until 6) turns.add(turn(id++, Role.ASSISTANT, filler("tail $i")))
        return turns
    }

    private fun request(turns: List<ChatTurn>, nCtx: Int = 8192) = CompressionRequest(
        conversationId = "test",
        conversationVersion = 1,
        systemPrompt = "You are a helpful on-device assistant.",
        previousBlock = null,
        turns = turns,
        newUserTurn = turn(9_999, Role.USER, "Summarise what we agreed."),
        nCtx = nCtx,
        maxGeneratedTokens = 256,
    )

    @Test
    fun gatesOnPlantedCorpus() = runBlocking {
        val turns = corpus()
        val compressor = DeterministicContextCompressor(counter)
        for (t in turns) compressor.indexTurn(t)

        val result = compressor.maybeCompress(request(turns))
        assertTrue("expected Compressed, was $result", result is CompressionResult.Compressed)
        result as CompressionResult.Compressed
        val block = result.block
        val rendered = block.renderedText

        compressor.lastSelectionDebug.filter { it.contains("t27") || it.contains("sup=") && !it.endsWith("sup=0 sel=false tok=0") }.take(0)


        // Gate: token cap, zero violations.
        assertTrue("rendered ${block.renderedTokens} tokens", block.renderedTokens <= 600)

        // Gate: constraint recall@600 >= 0.90.
        val foundConstraints = plantedConstraints.count { rendered.contains(it) }
        val constraintRecall = foundConstraints.toDouble() / plantedConstraints.size
        println("constraint recall = $constraintRecall ($foundConstraints/${plantedConstraints.size})")
        assertTrue("constraint recall $constraintRecall", constraintRecall >= 0.90)

        // Gate: code signature recall >= 0.95.
        val foundSigs = plantedSignatures.count { rendered.contains(it) }
        val sigRecall = foundSigs.toDouble() / plantedSignatures.size
        println("code signature recall = $sigRecall ($foundSigs/${plantedSignatures.size})")
        assertTrue("code signature recall $sigRecall", sigRecall >= 0.95)

        // Gate: supersession - the stale items must not render.
        assertFalse("stale Vulkan item rendered", rendered.contains("use Vulkan for the GPU backend"))
        assertTrue("correction missing", rendered.contains("OpenCL"))
        val staleRendered = block.items.count { it.text.contains("use Vulkan for the GPU backend") }
        assertEquals(0, staleRendered)
        assertTrue(result.diagnostics.supersededCount >= 1)

        // Gate: no compression loop - a second pass on the rebuilt state is NotNeeded.
        val second = compressor.maybeCompress(
            request(result.retainedTurns).copy(previousBlock = block),
        )
        assertTrue("second pass should not compress again, was $second", second is CompressionResult.NotNeeded)

        // Latency (host proxy for the device p95 gate).
        println("selectionMs=${result.diagnostics.selectionMs} indexingMs=${result.diagnostics.indexingMs}")
        assertTrue("selection took ${result.diagnostics.selectionMs} ms", result.diagnostics.selectionMs < 200)

        // Determinism (I7): a fresh compressor on the same input renders the same bytes.
        val again = DeterministicContextCompressor(counter)
        for (t in turns) again.indexTurn(t)
        val secondRun = again.maybeCompress(request(turns)) as CompressionResult.Compressed
        assertEquals(block.renderedText, secondRun.block.renderedText)
    }

    /** Adversarial corpus: near-duplicates, a long paste, correction chains, non-English punctuation. */
    private fun adversarialCorpus(): List<ChatTurn> {
        val turns = ArrayList<ChatTurn>()
        var id = 100L
        fun add(role: Role, text: String) { turns.add(turn(id++, role, text)) }

        // Near-duplicate constraints that differ only in a number (must not collapse via dedup).
        add(Role.USER, "must keep the KV cache under 512 MiB at all times")
        add(Role.USER, "must keep the KV cache under 768 MiB at all times")
        add(Role.USER, "must keep the KV cache under 512 MiB at all times")
        // Correction chain A -> B -> C; only C may render.
        add(Role.USER, "the default guardrail is Off")
        add(Role.ASSISTANT, filler("guardrail background"))
        add(Role.USER, "correction: the default guardrail is Balanced, not Off")
        add(Role.USER, "correction: actually the default guardrail is Strict")
        // Long paste with embedded signatures, errors and constants.
        val paste = buildString {
            append("```kotlin\n")
            repeat(25) { i ->
                append("fun processBlock$i(input: Tensor, weights: FloatArray): Tensor { return input }\n")
            }
            append("class StreamingScheduler(cache: Cache, budget: Long)\n")
            append("const val MAX_PINNED_SLICES = 384\n")
            append("E GL_OUT_OF_MEMORY: allocation of 128 MiB failed\n")
            append("```")
        }
        add(Role.ASSISTANT, paste)
        // Non-English punctuation (CJK and Devanagari sentence enders).
        add(Role.USER, "约束：上下文不得超过六百个 token。必须保留来源信息！这是最终决定？")
        add(Role.USER, "अवरोध: स्मृति 600 टोकन से अधिक नहीं होनी चाहिए। यह अंतिम निर्णय है।")
        // Bulk background to force eviction.
        repeat(20) { add(Role.ASSISTANT, filler("adversarial $it")) }
        return turns
    }

    @Test
    fun adversarialCorpusStillMeetsTheGates() = runBlocking {
        val turns = adversarialCorpus()
        val compressor = DeterministicContextCompressor(counter)
        for (t in turns) compressor.indexTurn(t)
        val result = compressor.maybeCompress(request(turns)) as CompressionResult.Compressed
        val rendered = result.block.renderedText

        assertTrue("rendered ${result.block.renderedTokens}", result.block.renderedTokens <= 600)
        assertTrue("Strict correction missing", rendered.contains("Strict"))
        assertFalse("stale Off rendered", rendered.contains("guardrail is Off"))
        assertFalse("stale Balanced rendered", rendered.contains("guardrail is Balanced"))
        assertTrue("MAX_PINNED_SLICES missing", rendered.contains("MAX_PINNED_SLICES"))
        assertEquals(0, result.block.items.count { it.text.contains("guardrail is Off") })
        println("adversarial blockTokens=${result.block.renderedTokens} stages=${compressor.lastStageMs}")
    }

    @Test
    fun smallContextIsRefusedWithAWarning() = runBlocking {
        val turns = corpus()
        val compressor = DeterministicContextCompressor(counter)
        for (t in turns) compressor.indexTurn(t)
        val result = compressor.maybeCompress(request(turns, nCtx = 1024))
        assertTrue(result is CompressionResult.Failed)
        result as CompressionResult.Failed
        assertEquals(CompressionFailure.SMALL_CONTEXT_DISABLED, result.reason)
        assertTrue(result.diagnostics.warnings.isNotEmpty())
    }

    @Test
    fun stateRoundTripsThroughThePersistenceCodec() = runBlocking {
        val turns = corpus()
        val compressor = DeterministicContextCompressor(counter)
        for (t in turns) compressor.indexTurn(t)
        compressor.maybeCompress(request(turns))

        val state = compressor.snapshot()
        val encoded = CompressionStateCodec.encode(state)
        val decoded = CompressionStateCodec.decode(encoded)
        assertEquals(state, decoded)

        val restored = DeterministicContextCompressor(counter)
        restored.restore(decoded)
        assertEquals(state, restored.snapshot())
    }
}
