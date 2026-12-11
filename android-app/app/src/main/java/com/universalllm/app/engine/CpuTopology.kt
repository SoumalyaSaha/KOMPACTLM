package com.universalllm.app.engine

import java.io.File
import kotlin.math.min

/**
 * CPU topology helper (BUILD_SPEC §6.3/§6.8).
 *
 * `nproc` is the wrong number on this device class: the shell sees 6, sysfs lists 8, and the
 * threads that matter are the performance cores. Frequencies come from
 * `cpufreq/scaling_max_freq` because `cpuinfo_max_freq` is absent on the test phone.
 *
 * The fallback to "all cores" is required, not optional.
 */
object CpuTopology {

    private val CPU_DIR = Regex("cpu\\d+")

    /** Performance cores (>= 80% of the highest max frequency), capped at [cap]. */
    fun performanceCoreCount(cap: Int = 4): Int {
        val dirs = runCatching {
            File("/sys/devices/system/cpu").listFiles { f -> f.isDirectory && CPU_DIR.matches(f.name) }
        }.getOrNull().orEmpty()

        if (dirs.isEmpty()) return cap

        val freqs = dirs.mapNotNull { dir ->
            runCatching {
                File(dir, "cpufreq/scaling_max_freq").readText().trim().toLongOrNull()
            }.getOrNull()
        }

        if (freqs.isEmpty()) {
            // No cpufreq at all: use the online core count, still capped.
            return min(cap, dirs.size).coerceAtLeast(1)
        }

        val highest = freqs.max()
        val performance = freqs.count { it >= (highest * 0.8).toLong() }
        return performance.coerceIn(1, cap)
    }

    /** Online cores, for logging only. Never use this as the thread count. */
    fun onlineCores(): Int = runCatching {
        val text = File("/sys/devices/system/cpu/online").readText().trim()
        text.split(',').sumOf { part ->
            val range = part.split('-')
            if (range.size == 2) {
                val lo = range[0].toInt()
                val hi = range[1].toInt()
                (hi - lo + 1).coerceAtLeast(0)
            } else {
                1
            }
        }
    }.getOrDefault(0)
}
