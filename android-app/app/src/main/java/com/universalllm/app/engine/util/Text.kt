package com.universalllm.app.engine.util

/**
 * Pure text helpers shared by the Explore tab, the Library tab and the debug harness.
 *
 * Kept free of Android types so they run in host tests and can be reused by the UI track
 * without pulling in the engine.
 */
object Quant {

    /**
     * Canonical GGUF quant tags, longest first so `Q4_0_4_8` is not read as `Q4_0`
     * and `Q4_K_M` is not read as `Q2_K`-style partials.
     *
     * Covers the tags in the wild today: Q2_K..Q8_0 (including K_S/K_M/K_L/K_XL and the
     * legacy `Q4_0_4_4` variants), the i-quants, F16/F32/BF16, and MXFP4.
     */
    private val QUANT = Regex(
        "(?i)(?<![A-Za-z0-9])(" +
            "IQ[1-4]_(?:XXS|XS|S|M|NL)|" +
            "MXFP4|BF16|F16|F32|" +
            "Q[1-8]_K_(?:XXL|XL|S|M|L)|" +
            "Q[1-8]_K|" +
            "Q[1-8]_[01](?:_[0-9]+)*" +
            ")(?![A-Za-z0-9])",
    )

    /** `name-00001-of-00003.gguf` → `name`, `1`, `3`. */
    private val SHARD = Regex("""^(.*)-(\d{5})-of-(\d{5})\.gguf$""", RegexOption.IGNORE_CASE)

    /**
     * Extracts the quant tag from a GGUF filename, e.g.
     * `SmolLM2-135M-Instruct-Q2_K.gguf` → `Q2_K`, `model-f16.gguf` → `F16`.
     *
     * Returns `"unknown"` rather than guessing: showing the wrong quant is worse than showing none.
     */
    fun fromFileName(fileName: String): String {
        val base = fileName.substringAfterLast('/').removeSuffix(".gguf").removeSuffix(".GGUF")
        val stripped = SHARD.matchEntire("$base.gguf")?.groupValues?.get(1) ?: base
        val match = QUANT.findAll(stripped).lastOrNull() ?: return "unknown"
        return match.value.uppercase()
    }

    /** `name-00002-of-00003.gguf` is a continuation shard, not a model of its own. */
    fun isShardTail(fileName: String): Boolean {
        val match = SHARD.matchEntire(fileName.substringAfterLast('/')) ?: return false
        return (match.groupValues[2].toIntOrNull() ?: 0) > 1
    }

    fun shardInfo(fileName: String): Triple<String, Int, Int>? {
        val match = SHARD.matchEntire(fileName.substringAfterLast('/')) ?: return null
        val base = match.groupValues[1]
        val index = match.groupValues[2].toIntOrNull() ?: return null
        val count = match.groupValues[3].toIntOrNull() ?: return null
        if (index < 1 || count < 1) return null
        return Triple(base, index, count)
    }

    /** Display name for a model file: the filename without its extension. */
    fun displayName(fileName: String): String {
        val tail = fileName.substringAfterLast('/')
        return tail.removeSuffix(".gguf").removeSuffix(".GGUF")
    }
}

object RelativeTime {

    private const val MINUTE = 60_000L
    private const val HOUR = 60 * MINUTE
    private const val DAY = 24 * HOUR

    /**
     * "just now" / "5 min ago" / "3 h ago" / "2 days ago" / "6 months ago" / "2 years ago".
     *
     * A missing or zero timestamp becomes "unknown", and a clock skew in the future is clamped
     * to "just now" instead of producing a negative age.
     */
    fun ago(fromEpochMs: Long, nowEpochMs: Long = System.currentTimeMillis()): String {
        if (fromEpochMs <= 0L) return "unknown"
        val delta = (nowEpochMs - fromEpochMs).coerceAtLeast(0L)
        return when {
            delta < MINUTE -> "just now"
            delta < HOUR -> plural(delta / MINUTE, "min")
            delta < DAY -> plural(delta / HOUR, "h", "h")
            delta < 30 * DAY -> plural(delta / DAY, "day")
            delta < 365 * DAY -> plural(delta / (30 * DAY), "month")
            else -> plural(delta / (365 * DAY), "year")
        }
    }

    private fun plural(value: Long, singular: String, plural: String = "${singular}s"): String {
        val n = value.coerceAtLeast(1L)
        return if (n == 1L) "1 $singular ago" else "$n $plural ago"
    }

    /** Parses the ISO-8601 timestamps HF returns (`2024-10-31T19:25:41.000Z`). */
    fun parseIsoToEpochMs(iso: String): Long? {
        if (iso.isBlank()) return null
        return try {
            java.time.Instant.parse(iso).toEpochMilli()
        } catch (_: java.time.format.DateTimeParseException) {
            try {
                // Some cards omit the millis.
                java.time.OffsetDateTime.parse(iso).toInstant().toEpochMilli()
            } catch (_: java.time.format.DateTimeParseException) {
                null
            }
        }
    }
}
