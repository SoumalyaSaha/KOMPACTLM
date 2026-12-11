package com.universalllm.app.engine.profiler

import android.os.Build
import android.system.Os
import com.universalllm.app.Native
import com.universalllm.app.engine.Json
import java.io.File
import java.io.RandomAccessFile

/**
 * Device profiler (BUILD_SPEC §6.3). Two kinds of data:
 *
 *  * **live** — memory, free storage and topology are re-read on every call, because another app
 *    can take hundreds of MB between two generations and because cores hotplug;
 *  * **cached** — flash and RAM bandwidth are properties of the device, so they are measured once
 *    (a 128 MB read plus a 256 MB memcpy is not something to do on every screen open) and cached
 *    on disk. `force = true` re-measures.
 *
 * Nothing here is allowed to fail the caller: every measurement degrades to the conservative
 * default from §6.3 and is marked `measured = false`, which the planner surfaces as "assumed".
 */
object Profiler {

    /** §6.3 numbers, used until the device has actually been measured. */
    private const val BENCH_READ_BYTES = 128L * 1024 * 1024
    private const val BENCH_FILE_BYTES = 192L * 1024 * 1024
    private const val BENCH_BLOCK_BYTES = 1 shl 20
    private const val BENCH_RANDOM_PERCENT = 100
    private const val BENCH_FILE_NAME = ".ullm-bench.bin"

    private const val RAM_BENCH_BYTES = 256 shl 20
    private const val RAM_BENCH_ROUNDS = 3

    /** Benchmarks are device properties; a week is plenty and keeps app start cheap. */
    private const val CACHE_TTL_MS = BenchCacheStore.DEFAULT_TTL_MS

    data class FlashResult(val seqMBps: Double, val randMBps: Double, val direct: Boolean)

    // ---- public API ------------------------------------------------------------------------

    fun profile(
        modelsDir: String,
        cacheFile: File? = null,
        force: Boolean = false,
        proc: ProcSource = ProcSource.real,
    ): DeviceProfile {
        val mem = MemInfo.parse(proc.read("/proc/meminfo") ?: "")
        val cpu = CpuInfo.read(proc)
        val dir = File(modelsDir)
        val storage = storageStats(dir)

        val store = cacheFile?.let { BenchCacheStore(it, CACHE_TTL_MS) }
        val cached = if (!force) store?.read() else null
        val fresh = cached == null

        val flash: FlashResult? = if (fresh) measureFlash(dir) else if (cached.flashMeasured && cached.flashSeqMBps > 0.0) {
            FlashResult(cached.flashSeqMBps, cached.flashRandMBps, cached.flashDirect)
        } else {
            null
        }
        val ramMBps = if (fresh) measureRamBandwidthMBps() else cached.ramMBps

        if (fresh && store != null) {
            store.write(
                BenchCacheStore.Entry(
                    flashSeqMBps = flash?.seqMBps ?: 0.0,
                    flashRandMBps = flash?.randMBps ?: 0.0,
                    flashDirect = flash?.direct ?: false,
                    flashMeasured = flash != null && flash.seqMBps > 0.0,
                    ramMBps = ramMBps,
                    atMs = System.currentTimeMillis(),
                ),
            )
        }

        return DeviceProfile(
            memTotalBytes = mem?.totalBytes ?: 0L,
            memAvailableBytes = mem?.availableBytes ?: 0L,
            swapTotalBytes = mem?.swapTotalBytes ?: 0L,
            swapFreeBytes = mem?.swapFreeBytes ?: 0L,
            freeStorageBytes = storage.first,
            totalStorageBytes = storage.second,
            modelsDir = modelsDir,
            flashSeqMBps = flash?.seqMBps ?: DeviceProfile.ASSUMED_FLASH_MBPS,
            flashRandMBps = flash?.randMBps ?: DeviceProfile.ASSUMED_FLASH_MBPS,
            flashDirect = flash?.direct ?: false,
            flashMeasured = flash != null && flash.seqMBps > 0.0,
            ramMBps = if (ramMBps > 0.0) ramMBps else DeviceProfile.ASSUMED_RAM_MBPS,
            ramMeasured = ramMBps > 0.0,
            performanceCores = cpu.performanceCores,
            onlineCores = cpu.onlineCores,
            maxFreqKHz = cpu.maxFreqKHz,
            topologyMeasured = cpu.frequencyKnown,
            abi = Build.SUPPORTED_ABIS.firstOrNull() ?: "",
            socModel = if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else "",
            sdkInt = Build.VERSION.SDK_INT,
            pageSizeBytes = PageSize.read(proc),
            measuredAtEpochMs = System.currentTimeMillis(),
        )
    }

    /**
     * RAM bandwidth from a native `memcpy`, best of [rounds]. Falls back to a smaller managed
     * copy only if the native call itself fails, so the profiler still returns something.
     */
    fun measureRamBandwidthMBps(bytes: Int = RAM_BENCH_BYTES, rounds: Int = RAM_BENCH_ROUNDS): Double {
        val native = runCatching {
            Json.parse(Native.benchRamBandwidth(bytes, rounds))
        }.getOrNull()
        if (native != null && native.bool("ok", false)) {
            val mbps = native.double("mbps")
            if (mbps > 0.0) return mbps
        }
        return measureRamBandwidthManaged()
    }

    /** Small managed fallback: 32 MB, which is safely inside the ART heap. */
    private fun measureRamBandwidthManaged(): Double {
        val bytes = 32 shl 20
        return runCatching {
            val source = ByteArray(bytes)
            val destination = ByteArray(bytes)
            java.util.Arrays.fill(source, 1)
            var best = Double.MAX_VALUE
            repeat(2) {
                val start = System.nanoTime()
                System.arraycopy(source, 0, destination, 0, bytes)
                val seconds = (System.nanoTime() - start) / 1e9
                if (seconds > 0.0) best = minOf(best, (bytes * 2.0 / seconds) / 1e6)
            }
            if (best == Double.MAX_VALUE) 0.0 else best
        }.getOrDefault(0.0)
    }

    /**
     * Reads a real file with `O_DIRECT` when available, else after `POSIX_FADV_DONTNEED`, and
     * reports sequential and random throughput. Returns null when nothing could be measured.
     */
    fun measureFlash(modelsDir: File): FlashResult? {
        val readFile = findBenchSource(modelsDir)
        val (file, generated) = readFile
        if (file == null) return null
        return try {
            val reply = runCatching {
                Json.parse(Native.benchFileRead(file.absolutePath, BENCH_READ_BYTES, BENCH_BLOCK_BYTES, BENCH_RANDOM_PERCENT))
            }.getOrNull()
            if (reply == null || !reply.bool("ok", false)) {
                null
            } else {
                val seq = reply.double("seqMBps")
                if (seq <= 0.0) {
                    null
                } else {
                    FlashResult(
                        seqMBps = seq,
                        randMBps = reply.double("randMBps"),
                        direct = reply.bool("direct"),
                    )
                }
            }
        } finally {
            if (generated) file.delete()
        }
    }

    // ---- helpers ---------------------------------------------------------------------------

    /**
     * Prefer a real model file (it is what the engine will actually read), otherwise generate a
     * scratch file. Returns the file and whether we created it.
     */
    private fun findBenchSource(modelsDir: File): Pair<File?, Boolean> {
        modelsDir.mkdirs()
        val existing = modelsDir.listFiles { f -> f.isFile && f.name.endsWith(".gguf") }
            ?.filter { it.length() >= BENCH_FILE_BYTES }
            ?.maxByOrNull { it.length() }
        if (existing != null) return existing to false

        val scratch = File(modelsDir, BENCH_FILE_NAME)
        return try {
            if (scratch.length() < BENCH_FILE_BYTES) {
                RandomAccessFile(scratch, "rw").use { raf ->
                    raf.setLength(BENCH_FILE_BYTES)
                    // Allocate for real: a sparse file would benchmark as infinite.
                    val block = ByteArray(BENCH_BLOCK_BYTES) { (it and 0xFF).toByte() }
                    var written = 0L
                    while (written < BENCH_FILE_BYTES) {
                        raf.write(block)
                        written += block.size
                    }
                    // Flush to the device: a 192 MB dirty file would otherwise still be
                    // writing back while the first read pass runs, making it look slower.
                    raf.fd.sync()
                }
            }
            scratch to true
        } catch (t: Throwable) {
            runCatching { scratch.delete() }
            null to false
        }
    }

    private fun storageStats(dir: File): Pair<Long, Long> {
        val target = generateSequence(dir) { it.parentFile }.firstOrNull { it.exists() }
            ?: return 0L to 0L
        return runCatching {
            val stats = Os.statvfs(target.absolutePath)
            val blockSize = if (stats.f_frsize > 0) stats.f_frsize else stats.f_bsize
            (stats.f_bavail * blockSize) to (stats.f_blocks * blockSize)
        }.getOrDefault(0L to 0L)
    }

}
