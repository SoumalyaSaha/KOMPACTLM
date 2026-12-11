package com.universalllm.app.engine.profiler

import com.universalllm.app.engine.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class DeviceProfileTest {

    private fun sample() = DeviceProfile(
        memTotalBytes = 7_591_252L * 1024,
        memAvailableBytes = 2_630_124L * 1024,
        swapTotalBytes = 5_767_164L * 1024,
        swapFreeBytes = 2_951_352L * 1024,
        freeStorageBytes = 20L * 1024 * 1024 * 1024,
        totalStorageBytes = 100L * 1024 * 1024 * 1024,
        modelsDir = "/data/user/0/com.universalllm.app/files/models",
        flashSeqMBps = 1180.5,
        flashRandMBps = 640.25,
        flashDirect = true,
        flashMeasured = true,
        ramMBps = 12500.0,
        ramMeasured = true,
        performanceCores = 4,
        onlineCores = 8,
        maxFreqKHz = 2_400_000,
        topologyMeasured = true,
        abi = "arm64-v8a",
        socModel = "SM7435",
        sdkInt = 36,
        pageSizeBytes = 4096,
        measuredAtEpochMs = 1_766_000_000_000,
    )

    @Test
    fun jsonRoundTripsEveryPlannerField() {
        val original = sample()
        val text = original.toJson()
        val parsed = DeviceProfile.fromJson(Json.parse(text))!!

        assertEquals(original, parsed)
    }

    @Test
    fun jsonIsVersioned() {
        val json = Json.parse(sample().toJson())
        assertEquals(1, json.int("v"))
        assertTrue(json.bool("ok"))
    }

    @Test
    fun unmeasuredBandwidthIsFlagged() {
        val withDefaults = sample().copy(
            flashMeasured = false,
            ramMeasured = false,
            flashSeqMBps = DeviceProfile.ASSUMED_FLASH_MBPS,
            ramMBps = DeviceProfile.ASSUMED_RAM_MBPS,
        )
        assertTrue(withDefaults.bandwidthEstimated)
        val parsed = DeviceProfile.fromJson(Json.parse(withDefaults.toJson()))!!
        assertTrue(parsed.bandwidthEstimated)
    }

    @Test
    fun fromJsonRejectsFailuresAndMissingMemTotal() {
        assertEquals(null, DeviceProfile.fromJson(Json.parse("""{"v":1,"ok":false,"error":"x"}""")))
        assertEquals(null, DeviceProfile.fromJson(Json.parse("""{"v":1,"ok":true}""")))
    }

    @Test
    fun derivedUnitsUseBinarySizes() {
        val profile = sample()
        assertEquals(7591252L / 1024, profile.memTotalMiB)
        assertEquals(20.0, profile.freeStorageGiB, 0.0001)
    }

    @Test
    fun missingOptionalFieldsFallBackToAssumedValues() {
        val minimal = """{"v":1,"ok":true,"memTotalBytes":1000}"""
        val parsed = DeviceProfile.fromJson(Json.parse(minimal))!!
        assertEquals(DeviceProfile.ASSUMED_FLASH_MBPS, parsed.flashSeqMBps, 0.0001)
        assertEquals(DeviceProfile.ASSUMED_RAM_MBPS, parsed.ramMBps, 0.0001)
        assertEquals(4096, parsed.pageSizeBytes)
        assertEquals(4, parsed.performanceCores)
    }
}
