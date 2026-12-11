package com.universalllm.app.engine.profiler

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class BenchCacheStoreTest {

    @get:Rule
    val temp = TemporaryFolder()

    private fun entry(atMs: Long) = BenchCacheStore.Entry(
        flashSeqMBps = 1032.0,
        flashRandMBps = 1021.5,
        flashDirect = true,
        flashMeasured = true,
        ramMBps = 10_300.0,
        atMs = atMs,
    )

    @Test
    fun roundTripsAnEntry() {
        val file = File(temp.root, "bench.json")
        val now = 1_000_000L
        BenchCacheStore(file, now = { now }).write(entry(now))

        val read = BenchCacheStore(file, now = { now }).read()!!
        assertEquals(1032.0, read.flashSeqMBps, 0.001)
        assertEquals(1021.5, read.flashRandMBps, 0.001)
        assertTrue(read.flashDirect)
        assertTrue(read.flashMeasured)
        assertEquals(10_300.0, read.ramMBps, 0.001)
    }

    @Test
    fun expiresAfterTheTtl() {
        val file = File(temp.root, "bench.json")
        val written = 1_000_000L
        BenchCacheStore(file, now = { written }).write(entry(written))

        val justInside = written + BenchCacheStore.DEFAULT_TTL_MS
        val justOutside = written + BenchCacheStore.DEFAULT_TTL_MS + 1
        assertEquals(1032.0, BenchCacheStore(file, now = { justInside }).read()!!.flashSeqMBps, 0.001)
        assertNull(BenchCacheStore(file, now = { justOutside }).read())
    }

    @Test
    fun missingFileIsNotAnError() {
        assertNull(BenchCacheStore(File(temp.root, "nope.json")).read())
    }

    @Test
    fun corruptFileIsIgnored() {
        val file = File(temp.root, "bench.json")
        file.writeText("{ this is not json")
        assertNull(BenchCacheStore(file).read())
    }

    @Test
    fun unmeasuredFlashIsPreservedSoThePlannerStaysHonest() {
        val file = File(temp.root, "bench.json")
        val now = 5_000L
        BenchCacheStore(file, now = { now }).write(
            entry(now).copy(flashMeasured = false, flashSeqMBps = 0.0, flashRandMBps = 0.0),
        )
        val read = BenchCacheStore(file, now = { now }).read()!!
        assertFalse(read.flashMeasured)
        assertEquals(0.0, read.flashSeqMBps, 0.0)
    }

    @Test
    fun writeIsAtomicEnoughToLeaveNoTempFile() {
        val file = File(temp.root, "bench.json")
        BenchCacheStore(file).write(entry(1L))
        assertTrue(file.isFile)
        assertFalse(File("${file.absolutePath}.tmp").exists())
    }

    @Test
    fun zeroTimestampIsRejected() {
        val file = File(temp.root, "bench.json")
        BenchCacheStore(file).write(entry(0L))
        assertNull(BenchCacheStore(file, now = { 10L }).read())
    }
}
