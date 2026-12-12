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
 * Kernel pressure-stall information from `/proc/pressure/memory` (v2 instrumentation).
 *
 * `avg*` fields are percentages of the trailing 10 s / 60 s / 300 s window spent stalled
 * waiting for memory; `totalUs` is cumulative microseconds. `some` = at least one task
 * stalled, `full` = all non-idle tasks stalled. This is the evidence source for direct-reclaim
 * and streaming-freeze claims, which v1 could not make. Null when the kernel does not expose
 * PSI to the app-process; the sampler records zeroes in that case rather than failing.
 */
data class PsiPressure(
    val someAvg10: Double,
    val someAvg60: Double,
    val someAvg300: Double,
    val someTotalUs: Long,
    val fullAvg10: Double,
    val fullAvg60: Double,
    val fullAvg300: Double,
    val fullTotalUs: Long,
) {
    companion object {
        val ABSENT = PsiPressure(0.0, 0.0, 0.0, 0L, 0.0, 0.0, 0.0, 0L)

        fun parse(text: String): PsiPressure? {
            var some: PsiPressureLine? = null
            var full: PsiPressureLine? = null
            for (line in text.lineSequence()) {
                val tokens = line.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
                if (tokens.size < 5) continue
                val values = HashMap<String, String>(4)
                for (token in tokens.drop(1)) {
                    val eq = token.indexOf('=')
                    if (eq > 0) values[token.substring(0, eq)] = token.substring(eq + 1)
                }
                val parsed = PsiPressureLine(
                    avg10 = values["avg10"]?.toDoubleOrNull() ?: continue,
                    avg60 = values["avg60"]?.toDoubleOrNull() ?: continue,
                    avg300 = values["avg300"]?.toDoubleOrNull() ?: continue,
                    totalUs = values["total"]?.toLongOrNull() ?: continue,
                )
                when (tokens[0]) {
                    "some" -> some = parsed
                    "full" -> full = parsed
                }
            }
            val s = some ?: return null
            val f = full ?: return null
            return PsiPressure(s.avg10, s.avg60, s.avg300, s.totalUs, f.avg10, f.avg60, f.avg300, f.totalUs)
        }

        private data class PsiPressureLine(
            val avg10: Double,
            val avg60: Double,
            val avg300: Double,
            val totalUs: Long,
        )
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

    /**
     * MemAvailable change over this window (bytes, negative under pressure). This is the
     * pressure signal an app can actually read on Android 16: the kernel pressure files
     * under `/proc/pressure` and `/proc/vmstat` are both permission-denied for the app
     * UID (verified on RMX3990).
     */
    val memAvailableDeltaBytes: Long = 0L,

    /**
     * PSI memory pressure (percent / cumulative µs). [psiMemoryReadable] is false when the
     * kernel denied `/proc/pressure/memory`, in which case the values are 0 and must not be
     * read as "no pressure".
     */
    val psiMemoryReadable: Boolean = false,
    val psiMemorySomeAvg10: Double = 0.0,
    val psiMemorySomeAvg60: Double = 0.0,
    val psiMemorySomeTotalUs: Long = 0L,
    val psiMemoryFullAvg10: Double = 0.0,
    val psiMemoryFullAvg60: Double = 0.0,
    val psiMemoryFullTotalUs: Long = 0L,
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
        "memAvailableDeltaBytes" to memAvailableDeltaBytes,
        "psiMemoryReadable" to psiMemoryReadable,
        "psiMemorySomeAvg10" to psiMemorySomeAvg10,
        "psiMemorySomeAvg60" to psiMemorySomeAvg60,
        "psiMemorySomeTotalUs" to psiMemorySomeTotalUs,
        "psiMemoryFullAvg10" to psiMemoryFullAvg10,
        "psiMemoryFullAvg60" to psiMemoryFullAvg60,
        "psiMemoryFullTotalUs" to psiMemoryFullTotalUs,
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
        val memAvailableBytes: Long,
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
        val psiParsed = PsiPressure.parse(proc.read("/proc/pressure/memory") ?: "")
        val psi = psiParsed ?: PsiPressure.ABSENT
        val memAvailable = mem?.availableBytes ?: 0L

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

        previous = Sample(
            now, counters.minflt, counters.majflt, counters.cpuTicks, counters.readBytes,
            tokensGenerated, memAvailable,
        )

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
            memAvailableDeltaBytes = if (before != null && memAvailable > 0L && before.memAvailableBytes > 0L) {
                memAvailable - before.memAvailableBytes
            } else {
                0L
            },
            psiMemoryReadable = psiParsed != null,
            psiMemorySomeAvg10 = psi.someAvg10,
            psiMemorySomeAvg60 = psi.someAvg60,
            psiMemorySomeTotalUs = psi.someTotalUs,
            psiMemoryFullAvg10 = psi.fullAvg10,
            psiMemoryFullAvg60 = psi.fullAvg60,
            psiMemoryFullTotalUs = psi.fullTotalUs,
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
