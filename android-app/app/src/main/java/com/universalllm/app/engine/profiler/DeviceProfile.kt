package com.universalllm.app.engine.profiler

import com.universalllm.app.engine.Json
import com.universalllm.app.engine.JsonValue

/**
 * What the planner is allowed to assume about the phone (BUILD_SPEC §6.3, §7 `profileDevice`).
 *
 * Memory and storage fields are *live*: they are re-read on every call because another app can
 * take 500 MB between two generations. The benchmark numbers (flash, RAM bandwidth, cores) are
 * properties of the device and are cached.
 */
data class DeviceProfile(
    // live
    val memTotalBytes: Long,
    val memAvailableBytes: Long,
    val swapTotalBytes: Long,
    val swapFreeBytes: Long,
    val freeStorageBytes: Long,
    val totalStorageBytes: Long,
    val modelsDir: String,
    // measured or estimated, cached
    val flashSeqMBps: Double,
    val flashRandMBps: Double,
    val flashDirect: Boolean,
    val flashMeasured: Boolean,
    val ramMBps: Double,
    val ramMeasured: Boolean,
    val performanceCores: Int,
    val onlineCores: Int,
    val maxFreqKHz: Long,
    val topologyMeasured: Boolean,
    // static
    val abi: String,
    val socModel: String,
    val sdkInt: Int,
    val pageSizeBytes: Int,
    val measuredAtEpochMs: Long,
) {
    val memTotalMiB: Long get() = memTotalBytes / (1L shl 20)
    val memAvailableMiB: Long get() = memAvailableBytes / (1L shl 20)
    val freeStorageGiB: Double get() = freeStorageBytes / (1024.0 * 1024.0 * 1024.0)

    /** True when nothing could be measured and the conservative spec default is in use. */
    val bandwidthEstimated: Boolean get() = !flashMeasured || !ramMeasured

    fun toJson(): String = Json.obj(
        "v" to 1,
        "ok" to true,
        "memTotalBytes" to memTotalBytes,
        "memAvailableBytes" to memAvailableBytes,
        "swapTotalBytes" to swapTotalBytes,
        "swapFreeBytes" to swapFreeBytes,
        "freeStorageBytes" to freeStorageBytes,
        "totalStorageBytes" to totalStorageBytes,
        "modelsDir" to modelsDir,
        "flashSeqMBps" to flashSeqMBps,
        "flashRandMBps" to flashRandMBps,
        "flashDirect" to flashDirect,
        "flashMeasured" to flashMeasured,
        "ramMBps" to ramMBps,
        "ramMeasured" to ramMeasured,
        "performanceCores" to performanceCores,
        "onlineCores" to onlineCores,
        "maxFreqKHz" to maxFreqKHz,
        "topologyMeasured" to topologyMeasured,
        "abi" to abi,
        "socModel" to socModel,
        "sdkInt" to sdkInt,
        "pageSizeBytes" to pageSizeBytes,
        "measuredAtEpochMs" to measuredAtEpochMs,
    )

    companion object {

        /** §6.3: until measured, assume 800 MB/s and say so. */
        const val ASSUMED_FLASH_MBPS = 800.0

        /** Conservative LPDDR4X figure; the measured value on the test phone is far higher. */
        const val ASSUMED_RAM_MBPS = 8000.0

        fun fromJson(json: JsonValue): DeviceProfile? {
            if (!json.bool("ok", false)) return null
            val memTotal = json.long("memTotalBytes")
            if (memTotal <= 0) return null
            return DeviceProfile(
                memTotalBytes = memTotal,
                memAvailableBytes = json.long("memAvailableBytes"),
                swapTotalBytes = json.long("swapTotalBytes"),
                swapFreeBytes = json.long("swapFreeBytes"),
                freeStorageBytes = json.long("freeStorageBytes"),
                totalStorageBytes = json.long("totalStorageBytes"),
                modelsDir = json.str("modelsDir"),
                flashSeqMBps = json.double("flashSeqMBps", ASSUMED_FLASH_MBPS),
                flashRandMBps = json.double("flashRandMBps", ASSUMED_FLASH_MBPS),
                flashDirect = json.bool("flashDirect"),
                flashMeasured = json.bool("flashMeasured"),
                ramMBps = json.double("ramMBps", ASSUMED_RAM_MBPS),
                ramMeasured = json.bool("ramMeasured"),
                performanceCores = json.int("performanceCores", 4),
                onlineCores = json.int("onlineCores"),
                maxFreqKHz = json.long("maxFreqKHz"),
                topologyMeasured = json.bool("topologyMeasured"),
                abi = json.str("abi"),
                socModel = json.str("socModel"),
                sdkInt = json.int("sdkInt"),
                pageSizeBytes = json.int("pageSizeBytes", 4096),
                measuredAtEpochMs = json.long("measuredAtEpochMs"),
            )
        }
    }
}
