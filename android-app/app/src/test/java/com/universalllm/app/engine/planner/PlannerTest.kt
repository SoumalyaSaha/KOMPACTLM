package com.universalllm.app.engine.planner

import com.universalllm.app.engine.gguf.Classifier
import com.universalllm.app.engine.gguf.ModelClass
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PlannerTest {

    private val gib = 1024L * 1024 * 1024
    private val mib = 1024L * 1024

    // ---- KV --------------------------------------------------------------------------------

    /**
     * Qwen2.5-0.5B: 24 layers × 2 KV heads × (64 + 64) values × 1.0625 B/value.
     *
     * 24 × 2 × 128 × 1.0625 = 6528 bytes per token. At 4096 context that is 26.7 MB, the same
     * arithmetic as llama.cpp's own `KV self size` line.
     */
    @Test
    fun kvPerTokenMatchesTheHandComputation() {
        val info = Fixtures.qwen05b()
        assertEquals(6528.0, Planner.kvPerTokenBytes(info, KvType.Q8_0)!!, 0.001)
        assertEquals(12288.0, Planner.kvPerTokenBytes(info, KvType.F16)!!, 0.001)
        assertEquals(3456.0, Planner.kvPerTokenBytes(info, KvType.Q4_0)!!, 0.001)
    }

    @Test
    fun kvAtContextIsLinear() {
        val info = Fixtures.qwen05b()
        assertEquals(6528L * 4096, Planner.kvBytes(info, KvType.Q8_0, 4096))
        assertEquals(6528L * 8192, Planner.kvBytes(info, KvType.Q8_0, 8192))
    }

    /** MHA models (Llama 1/2, some Mistral) omit `head_count_kv`; llama.cpp defaults to n_head. */
    @Test
    fun missingHeadCountKvFallsBackToHeadCount() {
        val info = Fixtures.qwen05b(heads = 14, headsKv = null)
        val headDim = info.effectiveKeyLength()!!
        val expected = 24 * 14 * (headDim + headDim) * 1.0625
        assertEquals(expected, Planner.kvPerTokenBytes(info, KvType.Q8_0)!!, 0.001)
        assertEquals(14, Planner.headsKvForLayer(info, 0))
    }

    @Test
    fun perLayerHeadCountKvIsHonoured() {
        val perLayer = List(24) { if (it < 4) 2 else 1 }
        val info = Fixtures.qwen05b(headsKv = perLayer)
        val expected = (4 * 2 + 20 * 1) * 128 * 1.0625
        assertEquals(expected, Planner.kvPerTokenBytes(info, KvType.Q8_0)!!, 0.001)
    }

    @Test
    fun missingKvGeometryMakesKvUnknown() {
        val info = Fixtures.qwen05b(heads = 0, headsKv = null)
        assertNull(Planner.kvPerTokenBytes(info, KvType.Q8_0))
    }

    // ---- overhead --------------------------------------------------------------------------

    /**
     * Validated against a real llama.cpp load log (HANDOFF §M3), not the spec's prose:
     *
     *     llama_context: CPU compute buffer size is 154.7598 MiB   (0.5B, ubatch 256)
     *
     * The estimate must land within 5 % of that, which the §6.4 ±15 % rule comfortably allows.
     */
    @Test
    fun computeBufferMatchesTheMeasuredLoadLog() {
        val info = Fixtures.qwen05b()
        val estimatedMiB = Planner.computeBufferBytes(info, ubatch = 256).toDouble() / mib
        val measuredMiB = 154.7598
        val error = kotlin.math.abs(estimatedMiB - measuredMiB) / measuredMiB
        assertTrue("estimated=$estimatedMiB MiB error=${error * 100}%", error < 0.05)
    }

    /**
     * Regression (v2 Step 0 #2): the activation factor is fractional (1.14) and must be
     * applied in floating point. Multiplying a Long by `ACTIVATION_UBATCH_FACTOR.toLong()`
     * silently truncates it to 1, which made the calibrated factor inert.
     */
    @Test
    fun computeBufferAppliesTheFractionalActivationFactor() {
        val info = Fixtures.qwen05b()
        val vocab = info.vocabSize()!!
        val logits = vocab * 256 * 4L
        val activation = kotlin.math.round((896 + 4864) * 256 * 4.0 * Planner.ACTIVATION_UBATCH_FACTOR).toLong()

        assertEquals(logits + activation, Planner.computeBufferBytes(info, ubatch = 256))
        // The truncated form (factor -> 1) must not be what the planner returns.
        assertNotEquals(logits + (896 + 4864) * 256 * 4L, Planner.computeBufferBytes(info, ubatch = 256))
    }

    /**
     * The spec's anchor: ~317 MiB compute buffer for a 0.6B model at ubatch 512.
     *
     * vocab 151,936 × 512 × 4 B (f32 logits) = 296.7 MiB, plus the activation term ≈ 310 MiB.
     */
    @Test
    fun computeBufferLandsNearTheSpecAnchor() {
        val info = Fixtures.qwen05b()
        val mibValue = Planner.computeBufferBytes(info).toDouble() / mib
        assertTrue("was $mibValue MiB", mibValue in 295.0..330.0)
    }

    @Test
    fun computeBufferScalesWithUbatch() {
        val info = Fixtures.qwen05b()
        val a = Planner.computeBufferBytes(info, ubatch = 256)
        val b = Planner.computeBufferBytes(info, ubatch = 512)
        assertEquals(2.0, b.toDouble() / a.toDouble(), 0.001)
    }

    /** MoE GGUFs store experts in `ffn_*_exps`; using that width would inflate the buffer. */
    @Test
    fun computeBufferIgnoresRoutedExpertWidth() {
        val dense = Fixtures.qwen05b()
        val withExperts = Fixtures.qwen05b(
            extra = listOf("blk.0.ffn_gate_exps.weight" to listOf(896L, 4864L, 8L)),
        )
        assertEquals(Planner.computeBufferBytes(dense), Planner.computeBufferBytes(withExperts))
    }

    @Test
    fun computeBufferIsZeroWithoutEmbeddingLength() {
        val info = Fixtures.qwen05b().copy(embeddingLength = null)
        assertEquals(0L, Planner.computeBufferBytes(info))
    }

    // ---- weights / hot set -----------------------------------------------------------------

    @Test
    fun weightsPartitionSumsToTheTensorTotal() {
        val info = Fixtures.qwen05b()
        val w = Planner.weights(info)
        assertEquals(info.tensorBytes, w.totalBytes)
        assertEquals(w.totalBytes, w.fixedBytes + w.streamBytes + w.expertBytes + w.lookupBytes)
        assertEquals(24, w.streamByBlock.size)
    }

    @Test
    fun denseHotIsFixedPlusTheTwoLargestStreamBlocks() {
        val info = Fixtures.qwen05b()
        val w = Planner.weights(info)
        val topTwo = w.streamByBlock.values.sortedDescending().take(2).sum()
        assertEquals(w.fixedBytes + topTwo, Planner.hotBytes(info, w, ModelClass.Dense))
        assertTrue(Planner.hotBytes(info, w, ModelClass.Dense) < w.totalBytes)
    }

    @Test
    fun moeHotIncludesOnlyTheActiveExperts() {
        val info = Fixtures.qwen05b(experts = 8)
        val w = Planner.weights(info)
        val active = info.expertUsedCount!!.toLong()
        val perExpert = w.expertBytes / info.expertCount!!
        assertEquals(w.fixedBytes + perExpert * active, Planner.hotBytes(info, w, ModelClass.SparseMoE))
        assertTrue(Planner.hotBytes(info, w, ModelClass.SparseMoE) < w.totalBytes)
    }

    @Test
    fun lookupHotExcludesTheColdTables() {
        val info = Fixtures.lookupModel()
        val w = Planner.weights(info)
        assertEquals(w.fixedBytes + w.streamBytes, Planner.hotBytes(info, w, ModelClass.Lookup))
        assertTrue(w.lookupBytes > 0)
    }

    @Test
    fun moeExpertsAreClassedColdNotHot() {
        val info = Fixtures.qwen05b(experts = 8)
        val w = Planner.weights(info)
        assertTrue("experts=${w.expertBytes}", w.expertBytes > 0)
        assertEquals(0L, w.streamBytes)
        assertEquals(ModelClass.SparseMoE, Classifier.classifyModel(info))
    }

    // ---- guardrail -------------------------------------------------------------------------

    @Test
    fun guardrailBudgetsAreFractionsOfAvailable() {
        val available = 8L * gib
        assertEquals(8L * gib, Guardrail(GuardrailPreset.Off).budgetBytes(available))
        assertEquals((8L * gib * 0.75).toLong(), Guardrail(GuardrailPreset.Relaxed).budgetBytes(available))
        assertEquals((8L * gib * 0.60).toLong(), Guardrail(GuardrailPreset.Balanced).budgetBytes(available))
        assertEquals((8L * gib * 0.50).toLong(), Guardrail(GuardrailPreset.Strict).budgetBytes(available))
    }

    @Test
    fun customGuardrailNeverExceedsAvailableMem() {
        val available = 2L * gib
        assertEquals(available, Guardrail.custom(16.0).budgetBytes(available))
        assertEquals(1L * gib, Guardrail.custom(1.0).budgetBytes(available))
    }

    // ---- AutoFit ---------------------------------------------------------------------------

    @Test
    fun autoFitRoundsDownToA256Multiple() {
        val info = Fixtures.qwen05b()
        val plan = Planner.plan(info, FakeDevice(memAvailableBytes = 3L * gib), Guardrail(GuardrailPreset.Off))
        assertEquals(0, plan.autoFitCtx % 256)
    }

    @Test
    fun autoFitIsClampedToTheTrainingContext() {
        val info = Fixtures.qwen05b(ctx = 2048)
        val plan = Planner.plan(info, FakeDevice(memAvailableBytes = 64L * gib))
        assertTrue(plan.autoFitCtx <= 2048)
    }

    @Test
    fun autoFitNeverGoesBelowTheMinimum() {
        val info = Fixtures.qwen05b()
        val plan = Planner.plan(info, FakeDevice(memAvailableBytes = 512L * mib))
        assertEquals(Planner.MIN_CTX, plan.autoFitCtx)
        assertFalse(plan.canLoad)
        assertEquals(FitBadge.TooLarge, plan.badge)
    }

    @Test
    fun autoFitIsCappedAt32768() {
        val info = Fixtures.qwen05b(ctx = 131072)
        val plan = Planner.plan(info, FakeDevice(memAvailableBytes = 64L * gib))
        assertTrue(plan.autoFitCtx <= Planner.MAX_CTX_CAP)
    }

    // ---- badges ----------------------------------------------------------------------------

    @Test
    fun smallModelOnABigPhoneFitsFullyInRam() {
        val info = Fixtures.qwen05b()
        val plan = Planner.plan(info, FakeDevice(memAvailableBytes = 24L * gib))
        assertEquals(FitBadge.FullRamFit, plan.badge)
        assertTrue(plan.fitsFully)
        assertTrue(plan.canLoad)
        assertEquals(0.0, plan.streamedBytesPerToken, 0.0)
        assertTrue(plan.estTokPerSec > Planner.PARTIAL_TOK_PER_SEC)
    }

    /**
     * The 7B class on the spec's reference phone (MemAvailable ~4.3 GB): too big to be
     * resident, but the streamed working set fits, so it is the (slow) streamed tier.
     */
    @Test
    fun sevenBOnTheReferencePhoneIsTheStreamedTier() {
        val plan = Planner.plan(sevenB(), FakeDevice(memAvailableBytes = 4300L * mib))
        assertEquals(FitBadge.HeavyOffload, plan.badge)
        assertTrue(plan.streamedFit)
        assertTrue(plan.requiresConfirmation)
        assertTrue(plan.speedClass.isNotEmpty())
        assertTrue(plan.streamedBytesPerToken > 0.0)
        assertTrue(plan.explanation.contains("60%"))
    }

    /**
     * A 7B on a phone with only 1.2 GB available: even the streamed working set (hot + KV +
     * overhead + the watchdog floor) does not fit, so it is honestly refused.
     */
    @Test
    fun sevenBRefusesWhenEvenTheStreamedWorkingSetDoesNotFit() {
        val plan = Planner.plan(sevenB(), FakeDevice(memAvailableBytes = 1200L * mib))
        assertEquals(FitBadge.TooLarge, plan.badge)
        assertFalse(plan.canLoad)
        assertFalse(plan.streamedFit)
        assertTrue(plan.minWorkingBytes > plan.budgetBytes)
    }

    /**
     * Inkling 2 Mini IQ2_XXS with the measured header numbers (hot 1,222,940,928 B, expert
     * pool 7,251,316,736 B) on this phone (~2.2 GB available): the streamed tier must pass at
     * the Balanced guardrail - Off is not required.
     */
    @Test
    fun inklingLoadsAsTheStreamedTierWithoutRelaxingTheGuardrail() {
        val base = Fixtures.qwen05b(
            layers = 48, embd = 512, ffn = 1024, heads = 8, headsKv = List(48) { 2 }, vocab = 32000,
        )
        // Sized so the whole hot set lands at the measured 1.22 GB.
        val hot = com.universalllm.app.engine.gguf.GgufTensor(
            "token_embd.weight", listOf(512L, 262144L), 23, 0L, 1_190_000_000L,
        )
        val exps = com.universalllm.app.engine.gguf.GgufTensor(
            "blk.0.ffn_gate_exps.weight", listOf(1024L, 128L), 12, 0L, 7_251_316_736L,
        )
        val tensors = base.tensors.filter { it.name != "token_embd.weight" } + listOf(hot, exps)
        val total = tensors.sumOf { it.size }
        val info = base.copy(
            tensors = tensors,
            fileSize = total,
            totalModelBytes = total,
            tensorCount = tensors.size,
            expertCount = 128,
            expertUsedCount = 8,
        )
        val plan = Planner.plan(info, FakeDevice(memAvailableBytes = 2200L * mib), ubatch = 256)
        val w = Planner.weights(info)
        assertTrue(
            "streamedFit=${plan.streamedFit} margin=${plan.streamedMarginBytes} " +
                "hot=${plan.hotBytes} kv=${plan.kvBytes} overhead=${plan.overheadBytes} " +
                "compute=${plan.computeBufferBytes} fixed=${w.fixedBytes} stream=${w.streamBytes} " +
                "experts=${w.expertBytes} lookup=${w.lookupBytes}",
            plan.streamedFit,
        )
        assertEquals(FitBadge.HeavyOffload, plan.badge)
        assertTrue(plan.canLoad)
        assertTrue(plan.requiresConfirmation)
        assertTrue(plan.speedClass.isNotEmpty())
        assertEquals(GuardrailPreset.Balanced, plan.guardrail) // Off is not required

        // Same model with too little RAM: the hot set alone no longer fits -> refused.
        val tight = Planner.plan(info, FakeDevice(memAvailableBytes = 1400L * mib), ubatch = 256)
        assertEquals(FitBadge.TooLarge, tight.badge)
        assertFalse(tight.canLoad)
        assertFalse(tight.streamedFit)
    }

    @Test
    fun residentFractionAboveTheCliffForcesTheStreamingBadge() {
        // 1.1 GB of weights against 1.5 GB available = 73 % resident, but it still loads.
        val info = Fixtures.qwen05b(layers = 28, embd = 2048, ffn = 8192, heads = 16, headsKv = List(28) { 4 }, vocab = 32000)
        val plan = Planner.plan(info, FakeDevice(memAvailableBytes = 1536L * mib), Guardrail(GuardrailPreset.Off))
        assertTrue("resident=${plan.residentFraction}", plan.residentFraction > Planner.RESIDENT_CAP_FRACTION)
        // The streamed tier replaces the old "experiment" badge: the 60% cliff still forces
        // streaming, but it is now a supported (confirmed) tier, not a dead end.
        assertEquals(FitBadge.HeavyOffload, plan.badge)
    }

    @Test
    fun downloadWithoutStorageHeadroomIsTooLarge() {
        val info = Fixtures.qwen05b()
        val device = FakeDevice(
            memAvailableBytes = 24L * gib,
            freeStorageBytes = info.fileSize + 1L * gib, // less than the 3 GB headroom
        )
        val plan = Planner.plan(info, device, downloading = true)
        assertEquals(FitBadge.TooLarge, plan.badge)
        assertFalse(plan.canLoad)
        assertTrue(plan.warnings.any { it.contains("storage") })
    }

    @Test
    fun storageCheckIsSkippedWhenNotDownloading() {
        val info = Fixtures.qwen05b()
        val device = FakeDevice(memAvailableBytes = 24L * gib, freeStorageBytes = 0L)
        assertEquals(FitBadge.FullRamFit, Planner.plan(info, device).badge)
    }

    @Test
    fun unknownArchitectureCannotLoad() {
        val info = Fixtures.qwen05b().copy(arch = null)
        val plan = Planner.plan(info, FakeDevice(memAvailableBytes = 24L * gib))
        assertEquals(FitBadge.TooLarge, plan.badge)
        assertTrue(plan.warnings.any { it.contains("architecture") })
    }

    // ---- model classes ---------------------------------------------------------------------

    @Test
    fun moeStreamsOnlyTheUncachedColdExperts() {
        val info = Fixtures.qwen05b(experts = 8)
        val plan = Planner.plan(info, FakeDevice(memAvailableBytes = 1536L * mib), Guardrail(GuardrailPreset.Off))
        assertEquals(ModelClass.SparseMoE, plan.modelClass)
        assertTrue("streamed=${plan.streamedBytesPerToken}", plan.streamedBytesPerToken > 0.0)
        assertTrue(plan.activeBytesPerToken > plan.streamedBytesPerToken)
    }

    @Test
    fun lookupStreamsOneRow() {
        val info = Fixtures.lookupModel()
        val plan = Planner.plan(info, FakeDevice(memAvailableBytes = 8L * gib))
        assertEquals(ModelClass.Lookup, plan.modelClass)
        val table = info.tensors.first { it.name.startsWith("per_layer_token_embd") }
        val expected = (table.size / table.dims[1]).toDouble()
        assertEquals(expected, plan.streamedBytesPerToken, 1.0)
    }

    // ---- provenance and caveats ------------------------------------------------------------

    @Test
    fun unmeasuredBandwidthIsCalledOutInWarnings() {
        val info = Fixtures.qwen05b()
        val device = FakeDevice(
            memAvailableBytes = 24L * gib,
            flashSeqMBps = 800.0,
            ramMBps = 8000.0,
            flashMeasured = false,
            ramMeasured = false,
        )
        val plan = Planner.plan(info, device)
        assertTrue(plan.warnings.any { it.contains("Flash bandwidth") })
        assertTrue(plan.warnings.any { it.contains("RAM bandwidth") })
    }

    @Test
    fun slidingWindowIsReportedAndNotUsedToShrinkKv() {
        val info = Fixtures.qwen05b(slidingWindow = 4096)
        val plan = Planner.plan(info, FakeDevice(memAvailableBytes = 24L * gib))
        assertEquals(4096, plan.slidingWindow)
        // KV is still the full-context size: identical to the non-windowed model. Under-reserving
        // is an OOM, so the planner deliberately over-reserves until per-layer patterns are parsed.
        val plain = Planner.plan(Fixtures.qwen05b(), FakeDevice(memAvailableBytes = 24L * gib))
        assertEquals(plain.kvBytes, plan.kvBytes)
        assertTrue(plan.warnings.any { it.contains("sliding window") })
    }

    @Test
    fun everyPlanCarriesAUserFacingLabelAndExplanation() {
        val info = Fixtures.qwen05b()
        for (available in listOf(512L * mib, 2L * gib, 8L * gib, 24L * gib)) {
            val plan = Planner.plan(info, FakeDevice(memAvailableBytes = available))
            assertTrue(plan.userLabel.isNotBlank())
            assertTrue(plan.explanation.endsWith("."))
            assertNotNull(plan.splitText)
        }
    }

    @Test
    fun overheadIsComputeBufferPlusAppOverhead() {
        val info = Fixtures.qwen05b()
        val plan = Planner.plan(info, FakeDevice(memAvailableBytes = 24L * gib))
        assertEquals(plan.computeBufferBytes + plan.appOverheadBytes, plan.overheadBytes)
        assertEquals(200L * mib, plan.appOverheadBytes)
    }

    @Test
    fun minWorkingIncludesHotKvAndOverhead() {
        val info = Fixtures.qwen05b()
        val plan = Planner.plan(info, FakeDevice(memAvailableBytes = 24L * gib))
        val kvAtMin = (plan.kvPerTokenBytes * plan.minCtx).toLong()
        assertEquals(plan.hotBytes + kvAtMin + plan.overheadBytes, plan.minWorkingBytes)
    }

    private fun sevenB() = Fixtures.qwen05b(
        layers = 28,
        embd = 3584,
        ffn = 18944,
        heads = 28,
        headsKv = List(28) { 4 },
        vocab = 152064,
    )
}
