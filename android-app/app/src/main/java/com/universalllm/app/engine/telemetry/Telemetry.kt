package com.universalllm.app.engine.telemetry

import com.universalllm.app.engine.Json
import com.universalllm.app.engine.profiler.MemInfo
import com.universalllm.app.engine.profiler.ProcSource

/**
 * `/proc/self/status` memory fields, in bytes.
 *
 * The split matters more than the total: `RssAnon` is the memory the model *costs*, while
 * `RssFile` is page cache for a mmap'd GGUF and can be reclaimed. A planner that only watched
 * `VmRSS` would think an mmap'd model was free.
 */
data class ProcessMemory(
    val rssBytes: Long,
    val rssAnonBytes: Long,
    val rssFileBytes: Long,
    val rssShmemBytes: Long,
) {
    companion object {
        private const val KIB = 1024L

        fun parse(text: String): ProcessMemory? {
            val values = HashMap<String, Long>(8)
            for (line in text.lineSequence()) {
                val colon = line.indexOf(':')
                if (colon <= 0) continue
                val key = line.substring(0, colon).trim()
                val number = line.substring(colon + 1).trim().split(' ', '\t')
                    .firstOrNull { it.isNotEmpty() } ?: continue
                values[key] = number.toLongOrNull() ?: continue
            }
            val rss = values["VmRSS"]
            if (rss == null && values["RssAnon"] == null) return null
            return ProcessMemory(
                rssBytes = (rss ?: 0L) * KIB,
                rssAnonBytes = (values["RssAnon"] ?: 0L) * KIB,
                rssFileBytes = (values["RssFile"] ?: 0L) * KIB,
                rssShmemBytes = (values["RssShmem"] ?: 0L) * KIB,
            )
        }
    }
}

/**
 * The counters in `/proc/self/stat` and `/proc/self/io` that the HUD needs.
 *
 * `comm` can contain spaces and parentheses (`(WebView sink)`), so the parser must start after
 * the *last* `)`, not split on whitespace. That is the whole reason this lives in its own type.
 */
data class ProcessCounters(
    val minflt: Long,
    val majflt: Long,
    val cpuTicks: Long,
    val readBytes: Long,
    val rchar: Long,
) {
    companion object {
        /** USER_HZ is 100 on Linux regardless of CONFIG_HZ; /proc/stat times use it. */
        const val CLOCK_TICKS_PER_SECOND = 100L

        /** Fields after `comm`, zero-based: state=0, minflt=7, majflt=9, utime=11, stime=12. */
        fun parseStat(text: String): ProcessCounters? {
            val close = text.lastIndexOf(')')
            if (close < 0 || close + 2 > text.length) return null
            val fields = text.substring(close + 1).trim().split(' ')
            if (fields.size < 13) return null

            val minflt = fields[7].toLongOrNull() ?: return null
            val majflt = fields[9].toLongOrNull() ?: return null
            val utime = fields[11].toLongOrNull() ?: return null
            val stime = fields[12].toLongOrNull() ?: return null
            return ProcessCounters(minflt, majflt, utime + stime, readBytes = 0L, rchar = 0L)
        }

        fun parseIo(text: String): Pair<Long, Long>? {
            var readBytes = 0L
            var rchar = 0L
            var seen = false
            for (line in text.lineSequence()) {
                val colon = line.indexOf(':')
                if (colon <= 0) continue
                val key = line.substring(0, colon).trim()
                val value = line.substring(colon + 1).trim().toLongOrNull() ?: continue
                when (key) {
                    "read_bytes" -> {
                        readBytes = value
                        seen = true
                    }
                    "rchar" -> rchar = value
                }
            }
            return if (seen) readBytes to rchar else null
        }
    }
}

/**
 * One 500 ms snapshot (BUILD_SPEC §6.7).
 *
 * Delta fields are what the gauges plot; cumulative fields are kept so a caller can detect a
 * counter reset (process restart) instead of plotting a negative spike.
 */
data class TelemetrySnapshot(
    val tsMs: Long,
    val uptimeMs: Long,
    val memTotalBytes: Long,
    val memAvailableBytes: Long,
    val modelFileBytes: Long,

    val rssBytes: Long,
    val rssAnonBytes: Long,
    val rssFileBytes: Long,

    val minfltTotal: Long,
    val majfltTotal: Long,
    val minfltDelta: Long,
    val majfltDelta: Long,

    val readBytesTotal: Long,
    val readBytesDelta: Long,
    /** MB/s over the sampling window, i.e. what the "flash" gauge shows. */
    val readMBps: Double,

    val cpuPercent: Double,
    val decodeTokPerSec: Double,
    val tokensDelta: Long,

    /** `majfltDelta / tokensDelta`; the streaming detector. */
    val majfltPerToken: Double,
    /** True when the model is being re-read from flash every token. */
    val streamingFromFlash: Boolean,
) {
    val rssMiB: Long get() = rssBytes / (1L shl 20)
    val rssAnonMiB: Long get() = rssAnonBytes / (1L shl 20)
    val rssFileMiB: Long get() = rssFileBytes / (1L shl 20)

    fun toJson(): String = Json.obj(
        "v" to 1,
        "ok" to true,
        "tsMs" to tsMs,
        "uptimeMs" to uptimeMs,
        "memTotalBytes" to memTotalBytes,
        "memAvailableBytes" to memAvailableBytes,
        "modelFileBytes" to modelFileBytes,
        "rssBytes" to rssBytes,
        "rssAnonBytes" to rssAnonBytes,
        "rssFileBytes" to rssFileBytes,
        "minflt" to minfltTotal,
        "majflt" to majfltTotal,
        "minfltDelta" to minfltDelta,
        "majfltDelta" to majfltDelta,
        "readBytes" to readBytesTotal,
        "readBytesDelta" to readBytesDelta,
        "readMBps" to readMBps,
        "cpuPercent" to cpuPercent,
        "decodeTokPerSec" to decodeTokPerSec,
        "tokensDelta" to tokensDelta,
        "majfltPerToken" to majfltPerToken,
        "streamingFromFlash" to streamingFromFlash,
    )
}

/**
 * Stateful sampler for §6.7. Call [sample] every ~500 ms; it turns cumulative kernel counters
 * into per-window rates and decides whether the model is streaming from flash.
 *
 * Not thread-safe by design: one sampler per inference session, driven from a single coroutine.
 */
class TelemetrySampler(
    private val proc: ProcSource = ProcSource.real,
    private val clock: () -> Long = System::currentTimeMillis,
    private val majfltPerTokenThreshold: Long = DEFAULT_MAJFLT_PER_TOKEN,
) {
    private var previous: Sample? = null

    private val maxCpuPercent = 100.0 * Runtime.getRuntime().availableProcessors()

    private data class Sample(
        val atMs: Long,
        val minflt: Long,
        val majflt: Long,
        val cpuTicks: Long,
        val readBytes: Long,
        val tokens: Long,
    )

    /**
     * @param tokensGenerated cumulative tokens produced by the engine (0 when idle)
     * @param modelFileBytes size of the loaded GGUF, for the "is it bigger than RAM" note
     */
    fun sample(tokensGenerated: Long = 0L, modelFileBytes: Long = 0L): TelemetrySnapshot? {
        val now = clock()
        val mem = MemInfo.parse(proc.read("/proc/meminfo") ?: "")
        val process = ProcessMemory.parse(proc.read("/proc/self/status") ?: "")
        val stat = ProcessCounters.parseStat(proc.read("/proc/self/stat") ?: "")
        val io = ProcessCounters.parseIo(proc.read("/proc/self/io") ?: "")

        if (process == null || stat == null) {
            previous = null
            return null
        }

        val counters = if (io != null) stat.copy(readBytes = io.first, rchar = io.second) else stat

        val before = previous
        val elapsedMs = if (before != null) (now - before.atMs).coerceAtLeast(1L) else 0L
        val elapsedSec = elapsedMs / 1000.0
        val jiffies = counters.cpuTicks

        val (minfltDelta, majfltDelta, readDelta, tokensDelta, cpuPercent) = if (before == null) {
            Deltas(0L, 0L, 0L, 0L, 0.0)
        } else {
            // A counter going backwards means the process restarted; report the raw value, not a
            // negative delta, so the gauge does not spike.
            val minD = counters.minflt - before.minflt
            val majD = counters.majflt - before.majflt
            val readD = counters.readBytes - before.readBytes
            val tokD = tokensGenerated - before.tokens
            val cpuTicksDelta = jiffies - before.cpuTicks
            val cpu = if (elapsedSec > 0.0) {
                (cpuTicksDelta.toDouble() / ProcessCounters.CLOCK_TICKS_PER_SECOND) /
                    elapsedSec * 100.0
            } else {
                0.0
            }
            Deltas(
                minD.coerceAtLeast(0L),
                majD.coerceAtLeast(0L),
                readD.coerceAtLeast(0L),
                tokD.coerceAtLeast(0L),
                cpu.coerceIn(0.0, maxCpuPercent),
            )
        }

        val majfltPerToken = if (tokensDelta > 0L) {
            majfltDelta.toDouble() / tokensDelta
        } else {
            0.0
        }

        val decodeRate = if (elapsedSec > 0.0) tokensDelta / elapsedSec else 0.0
        val readMBps = if (elapsedSec > 0.0) (readDelta / 1e6) / elapsedSec else 0.0

        previous = Sample(now, counters.minflt, counters.majflt, counters.cpuTicks, counters.readBytes, tokensGenerated)

        return TelemetrySnapshot(
            tsMs = now,
            uptimeMs = elapsedMs,
            memTotalBytes = mem?.totalBytes ?: 0L,
            memAvailableBytes = mem?.availableBytes ?: 0L,
            modelFileBytes = modelFileBytes,
            rssBytes = process.rssBytes,
            rssAnonBytes = process.rssAnonBytes,
            rssFileBytes = process.rssFileBytes,
            minfltTotal = counters.minflt,
            majfltTotal = counters.majflt,
            minfltDelta = minfltDelta,
            majfltDelta = majfltDelta,
            readBytesTotal = counters.readBytes,
            readBytesDelta = readDelta,
            readMBps = readMBps,
            cpuPercent = cpuPercent,
            decodeTokPerSec = decodeRate,
            tokensDelta = tokensDelta,
            majfltPerToken = majfltPerToken,
            streamingFromFlash = tokensDelta > 0L &&
                majfltDelta > majfltPerTokenThreshold * tokensDelta,
        )
    }

    fun reset() {
        previous = null
    }

    /** Per-window deltas, kept as a type so the destructuring reads clearly. */
    private data class Deltas(
        val minflt: Long,
        val majflt: Long,
        val read: Long,
        val tokens: Long,
        val cpu: Double,
    )

    companion object {
        /** §6.7: sustained >1,000 major faults per token means the weights are coming from flash. */
        const val DEFAULT_MAJFLT_PER_TOKEN = 1000L

        /** The HUD loop period. */
        const val SAMPLE_INTERVAL_MS = 500L
    }
}
