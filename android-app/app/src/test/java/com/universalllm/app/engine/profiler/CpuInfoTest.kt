package com.universalllm.app.engine.profiler

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CpuInfoTest {

    @Test
    fun parsesSimpleOnlineList() {
        assertEquals(8, CpuInfo.parseOnlineCpuList("0-7\n"))
        assertEquals(1, CpuInfo.parseOnlineCpuList("0\n"))
    }

    @Test
    fun parsesCommaSeparatedRanges() {
        assertEquals(6, CpuInfo.parseOnlineCpuList("0-3,6-7"))
        assertEquals(4, CpuInfo.parseOnlineCpuList("0,1,2,3"))
        assertEquals(2, CpuInfo.parseOnlineCpuList("0,2"))
    }

    @Test
    fun rejectsGarbage() {
        assertNull(CpuInfo.parseOnlineCpuList(null))
        assertNull(CpuInfo.parseOnlineCpuList(""))
        assertNull(CpuInfo.parseOnlineCpuList("   "))
        assertNull(CpuInfo.parseOnlineCpuList("a-b"))
        assertNull(CpuInfo.parseOnlineCpuList("7-3"))
    }

    /**
     * The real device: 4 A55 cores at 1.9584 GHz and 4 A78 cores at 2.4 GHz. `cpuinfo_max_freq`
     * is absent, so only `scaling_max_freq` exists — the fallback that stops the detector from
     * silently returning zero cores.
     */
    @Test
    fun findsFourPerformanceCoresFromScalingFreqOnly() {
        val files = HashMap<String, String>()
        repeat(8) { i ->
            val freq = if (i < 4) 1_958_400L else 2_400_000L
            files["/sys/devices/system/cpu/cpu$i/cpufreq/scaling_max_freq"] = "$freq\n"
        }
        files["/sys/devices/system/cpu/online"] = "0-7\n"

        val proc = FakeProc(files)
        val cpu = CpuInfo.read(proc, cap = 4)

        assertEquals(4, cpu.performanceCores)
        assertEquals(8, cpu.onlineCores)
        assertEquals(2_400_000L, cpu.maxFreqKHz)
        assertTrue(cpu.frequencyKnown)
    }

    @Test
    fun prefersCpuInfoMaxFreqOverScalingFreq() {
        val files = HashMap<String, String>()
        repeat(4) { i ->
            files["/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq"] = "2800000\n"
        }
        repeat(4) { i ->
            files["/sys/devices/system/cpu/cpu${i + 4}/cpufreq/cpuinfo_max_freq"] = "1800000\n"
        }
        // A stale scaling value that must be ignored because cpuinfo_max_freq exists.
        files["/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"] = "1000000\n"

        val cpu = CpuInfo.read(FakeProc(files), cap = 4)
        assertEquals(2_800_000L, cpu.maxFreqKHz)
        assertEquals(4, cpu.performanceCores)
    }

    /** §6.3: the fallback to all cores is required, not optional. */
    @Test
    fun fallsBackToOnlineCoresWhenNoFrequenciesExist() {
        val cpu = CpuInfo.read(FakeProc(emptyMap(), online = "0-7\n"), cap = 4)
        assertFalse(cpu.frequencyKnown)
        assertEquals(4, cpu.performanceCores)
        assertEquals(8, cpu.onlineCores)
    }

    @Test
    fun capIsRespected() {
        val files = HashMap<String, String>()
        repeat(8) { i -> files["/sys/devices/system/cpu/cpu$i/cpufreq/scaling_max_freq"] = "2400000\n" }
        val cpu = CpuInfo.read(FakeProc(files), cap = 3)
        // All eight cores are "performance"; the cap is what protects against the 4-perf-core
        // device getting slower with more threads.
        assertEquals(3, cpu.performanceCores)
    }

    @Test
    fun neverReturnsZeroCores() {
        val cpu = CpuInfo.read(FakeProc(emptyMap(), online = null), cap = 4)
        assertTrue(cpu.performanceCores >= 1)
    }

    @Test
    fun coresJustBelowEightyPercentAreNotPerformance() {
        val files = HashMap<String, String>()
        repeat(2) { i -> files["/sys/devices/system/cpu/cpu$i/cpufreq/scaling_max_freq"] = "2400000\n" }
        repeat(2) { i -> files["/sys/devices/system/cpu/cpu${i + 2}/cpufreq/scaling_max_freq"] = "1900000\n" }
        val cpu = CpuInfo.read(FakeProc(files), cap = 4)
        // 1.9 / 2.4 = 0.79 < 0.8
        assertEquals(2, cpu.performanceCores)
    }

    /** Fake /sys: the real one is not present on the host JVM. */
    private class FakeProc(
        private val files: Map<String, String>,
        private val online: String? = "0-7\n",
    ) : ProcSource {
        override fun read(path: String): String? =
            if (path.endsWith("/online")) online else files[path]
        override fun size(path: String): Long = -1L
    }
}
