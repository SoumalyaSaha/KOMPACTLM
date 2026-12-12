package com.universalllm.app.engine.telemetry

import com.universalllm.app.engine.profiler.ProcSource
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TelemetryParsersTest {

    /** `comm` may contain spaces and parentheses; the parser must resume after the last `)`. */
    @Test
    fun parsesStatWithParenthesesInTheCommandName() {
        val stat = "1234 (ullm worker (2)) S 0 0 0 0 0 0 11 0 22 0 100 50 0 0 0 0"
        val parsed = ProcessCounters.parseStat(stat)!!
        assertEquals(11L, parsed.minflt)
        assertEquals(22L, parsed.majflt)
        assertEquals(150L, parsed.cpuTicks)
    }

    @Test
    fun rejectsTruncatedStat() {
        assertNull(ProcessCounters.parseStat(""))
        assertNull(ProcessCounters.parseStat("1234"))
        assertNull(ProcessCounters.parseStat("1234 (x) S 0"))
    }

    @Test
    fun parsesIoCounters() {
        val io = """
            rchar: 123456
            wchar: 0
            syscr: 10
            syscw: 0
            read_bytes: 4096000
            write_bytes: 0
        """.trimIndent()
        val (readBytes, rchar) = ProcessCounters.parseIo(io)!!
        assertEquals(4_096_000L, readBytes)
        assertEquals(123_456L, rchar)
    }

    @Test
    fun parsesPsiMemoryPressure() {
        val text = """
            some avg10=2.50 avg60=1.25 avg300=0.50 total=123456789
            full avg10=0.75 avg60=0.25 avg300=0.10 total=9876543
        """.trimIndent()
        val psi = PsiPressure.parse(text)!!
        assertEquals(2.50, psi.someAvg10, 0.0001)
        assertEquals(1.25, psi.someAvg60, 0.0001)
        assertEquals(0.50, psi.someAvg300, 0.0001)
        assertEquals(123_456_789L, psi.someTotalUs)
        assertEquals(0.75, psi.fullAvg10, 0.0001)
        assertEquals(9_876_543L, psi.fullTotalUs)
    }

    @Test
    fun psiRejectsIncompleteOrEmptyInput() {
        assertNull(PsiPressure.parse(""))
        assertNull(PsiPressure.parse("some avg10=1.0 avg60=1.0 avg300=1.0 total=1\n"))
        assertNull(PsiPressure.parse("some avg10=x avg60=1.0 avg300=1.0 total=1\nfull avg10=1.0 avg60=1.0 avg300=1.0 total=1\n"))
    }

    @Test
    fun ioWithoutReadBytesIsNotUsable() {
        assertNull(ProcessCounters.parseIo("rchar: 1\n"))
        assertNull(ProcessCounters.parseIo(""))
    }

    @Test
    fun parsesProcessMemorySplit() {
        val status = """
            Name:	ullm
            VmRSS:	  204800 kB
            RssAnon:	  150000 kB
            RssFile:	   50000 kB
            RssShmem:	    4800 kB
        """.trimIndent()
        val mem = ProcessMemory.parse(status)!!
        assertEquals(204_800L * 1024, mem.rssBytes)
        assertEquals(150_000L * 1024, mem.rssAnonBytes)
        assertEquals(50_000L * 1024, mem.rssFileBytes)
        assertEquals(4_800L * 1024, mem.rssShmemBytes)
    }

    @Test
    fun missingRssIsRejected() {
        assertNull(ProcessMemory.parse("Name:\tullm\n"))
    }
}

class TelemetrySamplerTest {

    private val meminfo = """
        MemTotal:        7591252 kB
        MemAvailable:    2630124 kB
    """.trimIndent()

    private var uptime = 0L
    private var tokens = 0L
    private var readBytes = 4096L
    private var minflt = 100L
    private var majflt = 0L
    private var cpuTicks = 100L

    private val proc = object : ProcSource {
        override fun read(path: String): String? = when (path) {
            "/proc/meminfo" -> meminfo
            "/proc/self/status" -> "VmRSS:\t204800 kB\nRssAnon:\t150000 kB\nRssFile:\t50000 kB\n"
            "/proc/self/stat" ->
                "1234 (ullm) S 0 0 0 0 0 0 $minflt 0 $majflt 0 $cpuTicks 0 0 0 0 0 0"
            "/proc/self/io" -> "rchar: 1\nread_bytes: $readBytes\n"
            else -> null
        }

        override fun size(path: String): Long = -1L
    }

    private fun sampler() = TelemetrySampler(proc = proc, clock = { uptime })

    @Test
    fun firstSampleHasNoDeltas() {
        val snapshot = sampler().sample(tokensGenerated = 10, modelFileBytes = 491_400_032L)!!
        assertEquals(0L, snapshot.majfltDelta)
        assertEquals(0L, snapshot.tokensDelta)
        assertEquals(0.0, snapshot.cpuPercent, 0.0)
        assertEquals(204_800L * 1024, snapshot.rssBytes)
        assertEquals(150_000L * 1024, snapshot.rssAnonBytes)
    }

    @Test
    fun deltasAndRatesArePerWindow() {
        val sampler = sampler()
        sampler.sample(tokensGenerated = 0)
        uptime = 500
        tokens = 20
        majflt += 3000
        minflt += 500
        cpuTicks += 50
        readBytes += 5_000_000

        val snapshot = sampler.sample(tokensGenerated = tokens)!!
        assertEquals(3000L, snapshot.majfltDelta)
        assertEquals(500L, snapshot.minfltDelta)
        assertEquals(5_000_000L, snapshot.readBytesDelta)
        assertEquals(20L, snapshot.tokensDelta)
        assertEquals(10.0, snapshot.readMBps, 0.001)
        assertEquals(40.0, snapshot.decodeTokPerSec, 0.001)
        // 50 ticks / 100 Hz = 0.5 s of CPU over a 0.5 s window = 100 %.
        assertEquals(100.0, snapshot.cpuPercent, 0.001)
        // 3000 faults / 20 tokens = 150 per token: below the 1,000 threshold.
        assertEquals(150.0, snapshot.majfltPerToken, 0.001)
        assertFalse(snapshot.streamingFromFlash)
    }

    @Test
    fun sustainedMajorFaultsPerTokenTripsTheStreamingAlert() {
        val sampler = sampler()
        sampler.sample(tokensGenerated = 0)
        uptime = 500
        tokens = 1
        majflt += 5000
        val snapshot = sampler.sample(tokensGenerated = tokens)!!
        assertEquals(5000.0, snapshot.majfltPerToken, 0.001)
        assertTrue(snapshot.streamingFromFlash)
    }

    @Test
    fun thresholdIsStrictlyPerToken() {
        val sampler = sampler()
        sampler.sample(tokensGenerated = 0)
        uptime = 500
        tokens = 2
        majflt += 2000 // exactly 1,000 per token
        assertFalse(sampler.sample(tokensGenerated = tokens)!!.streamingFromFlash)
    }

    @Test
    fun counterResetNeverProducesNegativeDeltas() {
        val sampler = sampler()
        sampler.sample(tokensGenerated = 100)
        uptime = 500
        majflt = 10
        minflt = 10
        readBytes = 0
        tokens = 0
        cpuTicks = 10

        val snapshot = sampler.sample(tokensGenerated = 0)!!
        assertTrue(snapshot.majfltDelta >= 0L)
        assertTrue(snapshot.minfltDelta >= 0L)
        assertTrue(snapshot.readBytesDelta >= 0L)
        assertTrue(snapshot.readMBps >= 0.0)
    }

    @Test
    fun missingProcFilesYieldNoSnapshotInsteadOfThrowing() {
        val empty = object : ProcSource {
            override fun read(path: String): String? = null
            override fun size(path: String): Long = -1L
        }
        assertNull(TelemetrySampler(proc = empty).sample())
    }

    @Test
    fun jsonCarriesTheAlertAndTheNumbers() {
        val sampler = sampler()
        sampler.sample()
        uptime = 500
        tokens = 1
        majflt += 9000
        val json = com.universalllm.app.engine.Json.parse(sampler.sample(tokens)!!.toJson())
        assertEquals(1, json.int("v"))
        assertTrue(json.bool("ok"))
        assertTrue(json.bool("streamingFromFlash"))
        assertEquals(9000L, json.long("majfltDelta"))
        assertNotNull(json.field("rssAnonBytes"))
    }
}
