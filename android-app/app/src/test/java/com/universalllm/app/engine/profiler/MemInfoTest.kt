package com.universalllm.app.engine.profiler

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MemInfoTest {

    /** Trimmed from the test phone (realme 14 Pro Lite, 8 GB). */
    private val real = """
        MemTotal:        7591252 kB
        MemFree:          180516 kB
        MemAvailable:    2630124 kB
        Buffers:           12044 kB
        Cached:          2161796 kB
        SwapCached:       120012 kB
        SwapTotal:       5767164 kB
        SwapFree:        2951352 kB
    """.trimIndent()

    @Test
    fun parsesTheRealDeviceFile() {
        val mem = MemInfo.parse(real)!!
        assertEquals(7_591_252L * 1024, mem.totalBytes)
        assertEquals(2_630_124L * 1024, mem.availableBytes)
        assertEquals(180_516L * 1024, mem.freeBytes)
        assertEquals(5_767_164L * 1024, mem.swapTotalBytes)
        assertEquals(2_951_352L * 1024, mem.swapFreeBytes)
        assertFalse(mem.usedAvailableFromFreeFallback)
        // The planner budgets against availability, never free.
        assertTrue(mem.availableBytes > mem.freeBytes)
    }

    @Test
    fun fallsBackToMemFreeWhenMemAvailableIsAbsent() {
        val old = "MemTotal: 1000 kB\nMemFree: 200 kB\n"
        val mem = MemInfo.parse(old)!!
        assertEquals(200L * 1024, mem.availableBytes)
        assertTrue(mem.usedAvailableFromFreeFallback)
    }

    @Test
    fun toleratesTabSeparatorsAndExtraWhitespace() {
        val text = "MemTotal:\t  2048 kB\nMemAvailable:   1024   kB\n"
        val mem = MemInfo.parse(text)!!
        assertEquals(2048L * 1024, mem.totalBytes)
        assertEquals(1024L * 1024, mem.availableBytes)
    }

    @Test
    fun ignoresUnparseableLinesAndKeysWithoutUnits() {
        val text = "SomethingElse: whatever\nMemTotal: 512 kB\nMemAvailable: nope\n"
        val mem = MemInfo.parse(text)!!
        assertEquals(512L * 1024, mem.totalBytes)
        // MemAvailable was unparseable, so the free fallback (0) is used and flagged.
        assertEquals(0L, mem.availableBytes)
        assertTrue(mem.usedAvailableFromFreeFallback)
    }

    @Test
    fun returnsNullWithoutMemTotal() {
        assertNull(MemInfo.parse("MemFree: 10 kB\n"))
        assertNull(MemInfo.parse(""))
    }

    @Test
    fun rejectsZeroTotal() {
        assertNull(MemInfo.parse("MemTotal: 0 kB\n"))
    }

    @Test
    fun unavailableIsNeverNegative() {
        val mem = MemInfo.parse("MemTotal: 100 kB\nMemAvailable: 200 kB\n")!!
        assertEquals(0L, mem.unavailableBytes)
    }
}
