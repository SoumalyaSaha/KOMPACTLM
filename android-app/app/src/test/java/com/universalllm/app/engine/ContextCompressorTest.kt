package com.universalllm.app.engine

import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ContextCompressorTest {

    private fun words(messages: List<NativeEngine.Message>): Int =
        messages.sumOf { it.content.trim().split(Regex("\\s+")).filter { piece -> piece.isNotEmpty() }.size + 4 } + 4

    private val summarySystem = "Summary of earlier conversation"

    /**
     * Regression: with a 2,048-token context and a large template/system prompt, the hard
     * backstop used to return an EMPTY list, which made native generate() throw
     * "messages must not be empty" (seen on Inkling through the UI). It must always hand the
     * engine at least one message.
     */
    @Test
    fun `hard backstop never returns an empty prompt`() = runTest {
        val hugeSystem = NativeEngine.Message("system", "rules ".repeat(400))
        val current = NativeEngine.Message("user", "Reply OK")
        // Counting is deliberately pessimistic: nothing ever "fits".
        val compressor = ContextCompressor(64, { 100_000 }) { _, _ -> "" }
        val result = compressor.compress(listOf(hugeSystem, current), 8)
        assertTrue("compressor returned no messages", result.isNotEmpty())
        assertTrue(result.any { it.role == "user" })
    }


    @Test
    fun `short context is returned verbatim without summarizer`() = runTest {
        val messages = listOf(NativeEngine.Message("system", "Be brief"), NativeEngine.Message("user", "Hello"))
        var called = false
        val compressor = ContextCompressor(512, ::words) { _, _ -> called = true; "x" }
        val result = compressor.compress(messages, 32)
        assertEquals(messages, result)
        assertFalse(called)
    }

    @Test
    fun `older history is summarized while system recent and current turns remain`() = runTest {
        val old = (1..6).map { NativeEngine.Message(if (it % 2 == 0) "assistant" else "user", "old$it " + "filler ".repeat(80)) }
        val recent = listOf(
            NativeEngine.Message("user", "recent user 1"),
            NativeEngine.Message("assistant", "recent assistant 1"),
            NativeEngine.Message("user", "recent user 2"),
            NativeEngine.Message("assistant", "recent assistant 2"),
        )
        val current = NativeEngine.Message("user", "What did I say earlier?")
        val messages = listOf(NativeEngine.Message("system", "Keep project facts.")) + old + recent + current
        var summarizerCalled = false
        val summarizerInputs = mutableListOf<String>()
        val compressor = ContextCompressor(300, ::words) { content, _ ->
            summarizerCalled = true
            summarizerInputs += content
            "Older facts: project=KOMPACTLM; deadline=Friday; user prefers offline."
        }
        val result = compressor.compress(messages, 48)
        val contents = result.map { it.content }
        assertTrue(contents.any { it.startsWith(summarySystem) || it.contains("Summary of earlier conversation") })
        assertTrue(contents.any { it.contains("project=KOMPACTLM") })
        assertTrue(contents.contains("Keep project facts."))
        assertTrue(contents.contains("recent user 1"))
        assertTrue(contents.contains("recent assistant 1"))
        assertTrue(contents.contains("recent user 2"))
        assertTrue(contents.contains("recent assistant 2"))
        assertEquals(current, result.last())
        assertTrue(summarizerCalled)
        assertTrue(summarizerInputs.any { it.contains("old1") })
        assertFalse(contents.any { it.contains("filler ".repeat(10)) })
    }

    @Test
    fun `oversized current message is recursively reduced to fit`() = runTest {
        val current = NativeEngine.Message("user", "section ".repeat(500) + "THE FINAL REQUEST IS: what is project name?")
        val compressor = ContextCompressor(192, ::words) { content, _ ->
            if (content.contains("project=KOMPACTLM")) "project=KOMPACTLM" else "Earlier section discussed KOMPACTLM and project=KOMPACTLM."
        }
        val result = compressor.compress(listOf(current), 32)
        assertTrue("tokens=${words(result)}", words(result) + 32 <= 192)
        assertEquals("user", result.last().role)
        assertFalse(result.isEmpty())
    }

    @Test
    fun `always terminates and fits when summarizer cannot help`() = runTest {
        val current = NativeEngine.Message("user", "word ".repeat(1000))
        val compressor = ContextCompressor(128, ::words) { _, _ -> "" }
        val result = compressor.compress(listOf(current), 24)
        assertTrue("tokens=${words(result)} result=$result", words(result) + 24 <= 128)
    }
}
