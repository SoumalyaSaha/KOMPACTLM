package com.universalllm.app.engine.util

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class QuantTest {

    @Test
    fun readsTheCommonQuantTags() {
        assertEquals("Q4_K_M", Quant.fromFileName("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"))
        assertEquals("Q8_0", Quant.fromFileName("model-Q8_0.gguf"))
        assertEquals("IQ4_XS", Quant.fromFileName("SmolLM2-135M-Instruct-IQ4_XS.gguf"))
        assertEquals("F16", Quant.fromFileName("model-f16.gguf"))
        assertEquals("BF16", Quant.fromFileName("model-BF16.gguf"))
        assertEquals("MXFP4", Quant.fromFileName("gpt-oss-20b-MXFP4.gguf"))
        assertEquals("Q4_0_4_8", Quant.fromFileName("model-Q4_0_4_8.gguf"))
        assertEquals("Q3_K_XL", Quant.fromFileName("model-Q3_K_XL.gguf"))
        assertEquals("IQ2_XXS", Quant.fromFileName("model-IQ2_XXS.gguf"))
    }

    @Test
    fun readsThroughShardSuffixesAndSubdirectories() {
        assertEquals(
            "Q4_K_M",
            Quant.fromFileName("sub/dir/model-00002-of-00003-Q4_K_M.gguf"),
        )
        assertEquals("Q5_K_M", Quant.fromFileName("model-Q5_K_M-00001-of-00002.gguf"))
    }

    @Test
    fun doesNotMistakeTheModelNameForAQuant() {
        // "Qwen2.5" must not match Q2 or Q5; there is no quant tag in these names.
        assertEquals("unknown", Quant.fromFileName("Qwen2.5-7B-Instruct.gguf"))
        assertEquals("unknown", Quant.fromFileName("llama-3.2-3B.gguf"))
        assertEquals("unknown", Quant.fromFileName("no-extension"))
    }

    @Test
    fun detectsShardPositions() {
        assertTrue(Quant.isShardTail("model-00002-of-00003.gguf"))
        assertFalse(Quant.isShardTail("model-00001-of-00003.gguf"))
        assertFalse(Quant.isShardTail("model.gguf"))

        assertEquals(
            Triple("model", 2, 3),
            Quant.shardInfo("dir/model-00002-of-00003.gguf"),
        )
        assertNull(Quant.shardInfo("model.gguf"))
    }

    @Test
    fun displayNamesDropOnlyTheExtension() {
        assertEquals("model-Q4_K_M", Quant.displayName("dir/model-Q4_K_M.gguf"))
        assertEquals("model", Quant.displayName("model.GGUF"))
    }
}

class RelativeTimeTest {

    private val now = 1_800_000_000_000L
    private val minute = 60_000L
    private val hour = 60 * minute
    private val day = 24 * hour

    @Test
    fun coversEveryBucket() {
        assertEquals("just now", RelativeTime.ago(now, now))
        assertEquals("just now", RelativeTime.ago(now - 30_000, now))
        assertEquals("1 min ago", RelativeTime.ago(now - minute, now))
        assertEquals("5 mins ago", RelativeTime.ago(now - 5 * minute, now))
        assertEquals("1 h ago", RelativeTime.ago(now - hour, now))
        assertEquals("3 h ago", RelativeTime.ago(now - 3 * hour, now))
        assertEquals("1 day ago", RelativeTime.ago(now - day, now))
        assertEquals("6 days ago", RelativeTime.ago(now - 6 * day, now))
        assertEquals("2 months ago", RelativeTime.ago(now - 61 * day, now))
        assertEquals("2 years ago", RelativeTime.ago(now - 800 * day, now))
    }

    @Test
    fun missingTimestampsAndClockSkewAreHandled() {
        assertEquals("unknown", RelativeTime.ago(0, now))
        assertEquals("unknown", RelativeTime.ago(-5, now))
        assertEquals("just now", RelativeTime.ago(now + hour, now))
    }

    @Test
    fun parsesHuggingFaceTimestamps() {
        assertEquals(
            1_730_402_741_000L,
            RelativeTime.parseIsoToEpochMs("2024-10-31T19:25:41.000Z"),
        )
        assertEquals(
            1_730_402_741_000L,
            RelativeTime.parseIsoToEpochMs("2024-10-31T19:25:41Z"),
        )
        assertNull(RelativeTime.parseIsoToEpochMs("not a date"))
        assertNull(RelativeTime.parseIsoToEpochMs(""))
    }
}
