package com.universalllm.app.engine.profiler

import com.universalllm.app.engine.Json
import java.io.File

/**
 * On-disk cache for the expensive profiler measurements (flash and RAM bandwidth).
 *
 * Split out of [Profiler] so the freshness rule is unit tested: a stale or corrupt cache must
 * never make the planner think a benchmark was measured when it was not.
 */
class BenchCacheStore(
    private val file: File,
    private val ttlMs: Long = DEFAULT_TTL_MS,
    private val now: () -> Long = System::currentTimeMillis,
) {

    data class Entry(
        val flashSeqMBps: Double,
        val flashRandMBps: Double,
        val flashDirect: Boolean,
        val flashMeasured: Boolean,
        val ramMBps: Double,
        val atMs: Long,
    )

    /** Returns the entry only if it is present, well-formed and within [ttlMs]. */
    fun read(): Entry? {
        if (!file.isFile) return null
        val json = runCatching { Json.parse(file.readText()) }.getOrNull() ?: return null
        val atMs = json.long("atMs")
        if (atMs <= 0L) return null
        if (now() - atMs > ttlMs) return null

        val seq = json.double("flashSeqMBps")
        val ram = json.double("ramMBps")
        if (seq < 0.0 || ram < 0.0) return null

        return Entry(
            flashSeqMBps = seq,
            flashRandMBps = json.double("flashRandMBps"),
            flashDirect = json.bool("flashDirect"),
            flashMeasured = json.bool("flashMeasured"),
            ramMBps = ram,
            atMs = atMs,
        )
    }

    fun write(entry: Entry) {
        runCatching {
            file.parentFile?.mkdirs()
            val temp = File("${file.absolutePath}.tmp")
            temp.writeText(
                Json.obj(
                    "v" to 1,
                    "flashSeqMBps" to entry.flashSeqMBps,
                    "flashRandMBps" to entry.flashRandMBps,
                    "flashDirect" to entry.flashDirect,
                    "flashMeasured" to entry.flashMeasured,
                    "ramMBps" to entry.ramMBps,
                    "atMs" to entry.atMs,
                ),
            )
            // Replace atomically so a crash mid-write cannot leave a half-parsed cache.
            if (!temp.renameTo(file)) {
                file.delete()
                temp.renameTo(file)
            }
        }
    }

    companion object {
        /** Benchmarks are device properties; a week is plenty and keeps app start cheap. */
        const val DEFAULT_TTL_MS = 7L * 24 * 60 * 60 * 1000
    }
}
