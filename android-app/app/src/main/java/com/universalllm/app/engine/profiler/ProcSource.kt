package com.universalllm.app.engine.profiler

import java.io.File

/**
 * The only thing the profiler needs from the OS: text files and file sizes.
 *
 * Everything downstream takes this interface so the parsers can be unit tested on a host JVM,
 * where `/proc` does not exist.
 */
interface ProcSource {

    /** Returns the file's text, or null if it cannot be read. */
    fun read(path: String): String?

    /** Returns the file's length in bytes, or -1. */
    fun size(path: String): Long

    companion object {
        val real: ProcSource = object : ProcSource {
            override fun read(path: String): String? =
                runCatching { File(path).readText() }.getOrNull()

            override fun size(path: String): Long =
                runCatching { File(path).length() }.getOrDefault(-1L)
        }
    }
}

/**
 * `/proc/meminfo`, in bytes.
 *
 * `MemAvailable` is the number the planner budgets against, not `MemFree`: most of this device's
 * RAM is cache and would look "free" in an instant. It exists on every kernel this app supports
 * (minSdk 28), but the parser still degrades to `MemFree` if it is missing.
 */
data class MemInfo(
    val totalBytes: Long,
    val availableBytes: Long,
    val freeBytes: Long,
    val swapTotalBytes: Long,
    val swapFreeBytes: Long,
    val usedAvailableFromFreeFallback: Boolean,
) {
    val unavailableBytes: Long get() = (totalBytes - availableBytes).coerceAtLeast(0)

    companion object {

        /** `kB` in /proc/meminfo means KiB. */
        private const val KIB = 1024L

        fun parse(text: String): MemInfo? {
            val values = HashMap<String, Long>(16)
            for (line in text.lineSequence()) {
                val colon = line.indexOf(':')
                if (colon <= 0) continue
                val key = line.substring(0, colon).trim()
                val number = line.substring(colon + 1).trim().split(' ', '\t')
                    .firstOrNull { it.isNotEmpty() } ?: continue
                val parsed = number.toLongOrNull() ?: continue
                values[key] = parsed
            }

            val total = values["MemTotal"] ?: return null
            if (total <= 0) return null

            val available = values["MemAvailable"]
            return MemInfo(
                totalBytes = total * KIB,
                availableBytes = (available ?: values["MemFree"] ?: 0L) * KIB,
                freeBytes = (values["MemFree"] ?: 0L) * KIB,
                swapTotalBytes = (values["SwapTotal"] ?: 0L) * KIB,
                swapFreeBytes = (values["SwapFree"] ?: 0L) * KIB,
                usedAvailableFromFreeFallback = available == null,
            )
        }
    }
}

/**
 * Page size from `/proc/self/auxv` (`AT_PAGESZ`).
 *
 * `OsConstants.SC_PAGE_SIZE` and `Os.sysconf` are hidden SDK API, so they do not compile. The
 * auxv vector is public and exact, which matters now that 16 KB-page arm64 devices exist: the
 * planner and the 16 KB alignment work both want the real number, not 4096.
 */
object PageSize {

    private const val AT_PAGESZ = 6L

    /** Parses an ELF auxv blob (pairs of 8-byte values, little-endian on every ABI we ship). */
    fun fromAuxv(bytes: ByteArray): Int {
        var offset = 0
        while (offset + 16 <= bytes.size) {
            val type = readLong(bytes, offset)
            val value = readLong(bytes, offset + 8)
            if (type == 0L) break
            if (type == AT_PAGESZ && value > 0 && value <= (1L shl 20)) return value.toInt()
            offset += 16
        }
        return 0
    }

    fun read(proc: ProcSource = ProcSource.real): Int {
        val bytes = runCatching {
            java.io.File("/proc/self/auxv").readBytes()
        }.getOrNull() ?: return 4096
        return fromAuxv(bytes).takeIf { it > 0 } ?: 4096
    }

    private fun readLong(bytes: ByteArray, offset: Int): Long {
        var value = 0L
        for (i in 7 downTo 0) {
            value = (value shl 8) or (bytes[offset + i].toLong() and 0xFF)
        }
        return value
    }
}

/**
 * CPU topology (BUILD_SPEC §6.3/§6.8).
 *
 * `nproc` is the wrong number on this device class: the shell sees 6, sysfs lists 8, and the
 * threads that matter are the performance cores. Frequencies come from `cpuinfo_max_freq`, with
 * `scaling_max_freq` as the fallback — `cpuinfo_max_freq` is absent on the test phone, and
 * without the fallback the performance-core detector silently returns zero.
 */
data class CpuInfo(
    val performanceCores: Int,
    val onlineCores: Int,
    val maxFreqKHz: Long,
    val perCoreMaxFreqKHz: List<Long>,
    /** False when no frequency file could be read and the core count fell back to all cores. */
    val frequencyKnown: Boolean,
) {
    companion object {

        private val CPU_DIR = Regex("cpu\\d+")
        private const val PERF_FRACTION = 0.8

        fun read(
            proc: ProcSource = ProcSource.real,
            cap: Int = 4,
            cpuRoot: String = "/sys/devices/system/cpu",
        ): CpuInfo {
            // Prefer the kernel's own online list: it is what hotplug changes, and it does not
            // depend on being able to list a directory (which the host JVM cannot do for /sys).
            val onlineIndices = parseCpuList(proc.read("$cpuRoot/online"))
            val indices: List<Int> = onlineIndices
                ?: runCatching {
                    File(cpuRoot).listFiles { f -> f.isDirectory && CPU_DIR.matches(f.name) }
                        .orEmpty()
                        .mapNotNull { it.name.removePrefix("cpu").toIntOrNull() }
                        .sorted()
                }.getOrNull().orEmpty()

            val online = indices.size

            if (indices.isEmpty()) {
                return CpuInfo(cap, online, 0, emptyList(), frequencyKnown = false)
            }

            val freqs = indices.map { index ->
                readFreq(proc, "$cpuRoot/cpu$index/cpufreq/cpuinfo_max_freq")
                    ?: readFreq(proc, "$cpuRoot/cpu$index/cpufreq/scaling_max_freq")
                    ?: 0L
            }

            val known = freqs.any { it > 0 }
            if (!known) {
                // No cpufreq at all: use the online core count, still capped. Required fallback.
                return CpuInfo(
                    performanceCores = minOf(cap, online.coerceAtLeast(1)),
                    onlineCores = online,
                    maxFreqKHz = 0,
                    perCoreMaxFreqKHz = freqs,
                    frequencyKnown = false,
                )
            }

            val highest = freqs.max()
            val threshold = (highest * PERF_FRACTION).toLong()
            val perf = freqs.count { it > 0 && it >= threshold }
            return CpuInfo(
                performanceCores = perf.coerceIn(1, cap),
                onlineCores = online,
                maxFreqKHz = highest,
                perCoreMaxFreqKHz = freqs,
                frequencyKnown = true,
            )
        }

        private fun readFreq(proc: ProcSource, path: String): Long? =
            proc.read(path)?.trim()?.toLongOrNull()?.takeIf { it > 0 }

        /** Parses a `0-3,6-7` cpulist into indices. Returns null when unreadable or empty. */
        fun parseCpuList(text: String?): List<Int>? {
            if (text == null) return null
            val trimmed = text.trim()
            if (trimmed.isEmpty()) return null

            val indices = ArrayList<Int>(8)
            for (part in trimmed.split(',')) {
                if (part.isEmpty()) continue
                val dash = part.indexOf('-')
                if (dash < 0) {
                    indices.add(part.toIntOrNull() ?: return null)
                } else {
                    val lo = part.substring(0, dash).toIntOrNull() ?: return null
                    val hi = part.substring(dash + 1).toIntOrNull() ?: return null
                    if (hi < lo) return null
                    for (i in lo..hi) indices.add(i)
                }
            }
            return indices.takeIf { it.isNotEmpty() }
        }

        /** Parses `0-3,6-7` style cpulist. Returns null when unreadable or empty. */
        fun parseOnlineCpuList(text: String?): Int? = parseCpuList(text)?.size
    }
}
