package com.universalllm.app.engine.profiler

import org.junit.Assert.assertEquals
import org.junit.Test

class PageSizeTest {

    /** Builds an ELF auxv blob: 8-byte type + 8-byte value pairs, little-endian. */
    private fun auxv(vararg pairs: Pair<Long, Long>): ByteArray {
        val bytes = ByteArray((pairs.size + 1) * 16)
        pairs.forEachIndexed { index, (type, value) ->
            putLong(bytes, index * 16, type)
            putLong(bytes, index * 16 + 8, value)
        }
        return bytes
    }

    private fun putLong(buffer: ByteArray, offset: Int, value: Long) {
        for (i in 0 until 8) {
            buffer[offset + i] = ((value shr (8 * i)) and 0xFF).toByte()
        }
    }

    @Test
    fun readsPageszFromA4kDevice() {
        assertEquals(4096, PageSize.fromAuxv(auxv(3L to 0x7f0000000000L, 6L to 4096L, 0L to 0L)))
    }

    @Test
    fun readsPageszFromA16kDevice() {
        assertEquals(16384, PageSize.fromAuxv(auxv(6L to 16384L, 0L to 0L)))
    }

    @Test
    fun ignoresOtherEntriesAndStopsAtZero() {
        assertEquals(0, PageSize.fromAuxv(auxv(3L to 1L, 4L to 2L, 0L to 0L, 6L to 4096L)))
    }

    @Test
    fun rejectsImpossibleValues() {
        assertEquals(0, PageSize.fromAuxv(auxv(6L to 0L, 0L to 0L)))
        assertEquals(0, PageSize.fromAuxv(auxv(6L to (4L shl 20), 0L to 0L)))
    }

    @Test
    fun truncatedBufferIsNotAnError() {
        assertEquals(0, PageSize.fromAuxv(ByteArray(8)))
        assertEquals(0, PageSize.fromAuxv(ByteArray(0)))
    }
}
