package com.universalllm.app.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class Utf8AccumulatorTest {

    @Test
    fun asciiPassesThrough() {
        val acc = Utf8Accumulator()
        assertEquals("hello", acc.accept("hello".toByteArray()))
        assertEquals(0, acc.pendingBytes)
    }

    @Test
    fun threeByteCharacterSplitAcrossPieces() {
        val acc = Utf8Accumulator()
        val euro = "€".toByteArray()              // E2 82 AC
        assertEquals("", acc.accept(euro.copyOfRange(0, 2)))
        assertEquals(2, acc.pendingBytes)
        assertEquals("€", acc.accept(euro.copyOfRange(2, 3)))
        assertEquals(0, acc.pendingBytes)
    }

    @Test
    fun fourByteEmojiSplitOneBytePerPiece() {
        val acc = Utf8Accumulator()
        val out = StringBuilder()
        for (b in "😀".toByteArray()) {
            out.append(acc.accept(byteArrayOf(b)))
        }
        assertEquals("😀", out.toString())
        assertEquals(0, acc.pendingBytes)
    }

    @Test
    fun asciiFollowedByIncompleteTailKeepsOnlyTheTail() {
        val acc = Utf8Accumulator()
        val bytes = "abc".toByteArray() + "€".toByteArray().copyOfRange(0, 1)
        assertEquals("abc", acc.accept(bytes))
        assertEquals(1, acc.pendingBytes)
    }

    @Test
    fun cjkAcrossManyPiecesIsLossless() {
        val acc = Utf8Accumulator()
        val text = "日本語のテスト"
        val out = StringBuilder()
        for (b in text.toByteArray()) {
            out.append(acc.accept(byteArrayOf(b)))
        }
        assertEquals(text, out.toString())
    }

    @Test
    fun invalidByteDoesNotStallTheStream() {
        val acc = Utf8Accumulator()
        val out = acc.accept(byteArrayOf(0x41, 0xFF.toByte(), 0x42))
        // 'A', replacement for the invalid byte, 'B'
        assertTrue(out.startsWith("A"))
        assertTrue(out.endsWith("B"))
        assertEquals(3, out.length)
        assertEquals(0, acc.pendingBytes)
    }

    @Test
    fun emptyChunkIsHarmless() {
        val acc = Utf8Accumulator()
        assertEquals("", acc.accept(ByteArray(0)))
    }

    @Test
    fun flushReleasesATruncatedCharacterAsReplacement() {
        val acc = Utf8Accumulator()
        // First two bytes of a 3-byte character, then the stream ends.
        assertEquals("", acc.accept("€".toByteArray().copyOfRange(0, 2)))
        assertEquals(2, acc.pendingBytes)
        val tail = acc.flush()
        assertEquals("\uFFFD", tail)
        assertEquals(0, acc.pendingBytes)
        assertEquals("", acc.flush())
    }
}
