package com.universalllm.app.engine

/**
 * Reassembles token pieces into valid UTF-8 text.
 *
 * llama.cpp can split a multi-byte UTF-8 character across two token pieces
 * (BUILD_SPEC §6.5, §15). Emitting pieces raw produces mojibake, so bytes are
 * buffered and only complete sequences are released.
 *
 * Pure Kotlin, no Android imports: this is host-unit-tested.
 */
class Utf8Accumulator {

    private var pending: ByteArray = EMPTY

    /** Bytes held back because they form an incomplete sequence. */
    val pendingBytes: Int get() = pending.size

    /**
     * Feeds the next piece and returns every character that is now complete.
     * Returns an empty string while only a partial character is available.
     */
    fun accept(chunk: ByteArray): String {
        if (chunk.isEmpty()) return ""
        val buf = if (pending.isEmpty()) chunk else pending + chunk
        val end = completePrefixLength(buf)
        val text = String(buf, 0, end, Charsets.UTF_8)
        pending = if (end == buf.size) EMPTY else buf.copyOfRange(end, buf.size)
        return text
    }

    /** Drops any incomplete trailing bytes. Call when the stream ends. */
    fun reset() {
        pending = EMPTY
    }

    /**
     * Releases buffered bytes at end-of-stream. A truncated character is decoded with the
     * standard replacement character instead of being silently lost — a cancelled generation
     * can end mid-character, and the UI should still show what arrived.
     */
    fun flush(): String {
        if (pending.isEmpty()) return ""
        val text = String(pending, Charsets.UTF_8)
        pending = EMPTY
        return text
    }

    private fun completePrefixLength(bytes: ByteArray): Int {
        var i = 0
        while (i < bytes.size) {
            val lead = bytes[i].toInt() and 0xFF
            val need = when {
                lead < 0x80 -> 1
                lead in 0xC2..0xDF -> 2
                lead in 0xE0..0xEF -> 3
                lead in 0xF0..0xF4 -> 4
                else -> 0   // invalid lead byte: let the decoder replace it
            }
            if (need == 0) {
                i += 1
                continue
            }
            if (i + need > bytes.size) break
            var valid = true
            for (k in 1 until need) {
                if ((bytes[i + k].toInt() and 0xFF) !in 0x80..0xBF) {
                    valid = false
                    break
                }
            }
            if (!valid) {
                i += 1
                continue
            }
            i += need
        }
        return i
    }

    private companion object {
        val EMPTY = ByteArray(0)
    }
}
