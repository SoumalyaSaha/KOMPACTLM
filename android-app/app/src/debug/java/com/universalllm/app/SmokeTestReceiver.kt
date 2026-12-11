package com.universalllm.app

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.os.SystemClock
import android.util.Log
import com.universalllm.app.engine.profiler.CpuInfo
import com.universalllm.app.engine.profiler.Profiler
import com.universalllm.app.engine.Engine
import com.universalllm.app.engine.Json
import com.universalllm.app.engine.NativeEngine
import com.universalllm.app.engine.gguf.Classifier
import com.universalllm.app.engine.gguf.GgufInspector
import com.universalllm.app.engine.planner.KvType
import com.universalllm.app.engine.planner.Planner
import com.universalllm.app.engine.telemetry.TelemetrySampler
import java.io.File

/**
 * Debug-only smoke hook (BUILD_SPEC §10). Lets the engine be verified without any UI:
 *
 *   adb shell am broadcast -p com.universalllm.app \
 *     -a com.universalllm.app.SMOKE \
 *     --es model /sdcard/Android/data/com.universalllm.app/files/models/x.gguf \
 *     --es prompt "Say hello in five words." --ei maxTokens 32
 *
 *   adb shell am broadcast -p com.universalllm.app \
 *     -a com.universalllm.app.SMOKE_CYCLE --es model … --ei cycles 10
 *
 *   adb shell am broadcast -p com.universalllm.app \
 *     -a com.universalllm.app.SMOKE_SUSTAIN --es model … --ei seconds 120
 *
 *   adb shell am broadcast -p com.universalllm.app \
 *     -a com.universalllm.app.SMOKE_LOAD --es model … --ei runs 3
 *
 * Everything is logged with tag ULLM. This class exists only in the debug source set.
 */
class SmokeTestReceiver : BroadcastReceiver() {

    override fun onReceive(context: Context, intent: Intent) {
        val action = intent.action ?: return
        if (action == ACTION_SMOKE_CANCEL) {
            // Lock-free flag flip; safe while a generation is running on another thread.
            NativeEngine.cancel()
            Log.i(TAG, "CANCEL requested")
            return
        }
        if (action == ACTION_SMOKE_PROFILE) {
            val modelsDir = context.getExternalFilesDir("models")?.absolutePath
                ?: context.filesDir.absolutePath
            Thread({
                try {
                    val cache = File(context.cacheDir, "profile-bench.json")
                    val started = SystemClock.elapsedRealtime()
                    val profile = Profiler.profile(modelsDir, cache, force = true)
                    Log.i(
                        TAG,
                        "PROFILE ${profile.toJson()}",
                    )
                    Log.i(TAG, "PROFILE done in ${SystemClock.elapsedRealtime() - started} ms")
                } catch (t: Throwable) {
                    Log.e(TAG, "PROFILE failed: ${t.javaClass.simpleName}: ${t.message}", t)
                }
            }, "ullm-profile").start()
            return
        }
        if (action == ACTION_SMOKE_PLAN) {
            val model = intent.getStringExtra("model")
            if (model.isNullOrBlank()) {
                Log.e(TAG, "PLAN: missing --es model")
                return
            }
            val prompt = intent.getStringExtra("prompt") ?: "List the first ten prime numbers."
            val maxTokens = intent.getIntExtra("maxTokens", 32)
            Thread({
                try {
                    runPlan(context, model, prompt, maxTokens)
                } catch (t: Throwable) {
                    Log.e(TAG, "PLAN failed: ${t.javaClass.simpleName}: ${t.message}", t)
                }
            }, "ullm-plan").start()
            return
        }
        if (action != ACTION_SMOKE && action != ACTION_SMOKE_CYCLE &&
            action != ACTION_SMOKE_SUSTAIN && action != ACTION_SMOKE_LOAD
        ) {
            return
        }

        val model = intent.getStringExtra("model")
        if (model.isNullOrBlank()) {
            Log.e(TAG, "SMOKE: missing --es model")
            return
        }
        // Create the app's own external models dir. If it is created by adb instead, it is
        // owned by shell and the app cannot traverse it on this ROM.
        val external = context.getExternalFilesDir("models")
        external?.mkdirs()
        Log.i(TAG, "dirs: external=$external exists=${external?.exists()} " +
            "canRead=${external?.canRead()} internal=${context.filesDir}")

        val prompt = intent.getStringExtra("prompt") ?: "Say hello in five words."
        val maxTokens = intent.getIntExtra("maxTokens", 32)
        val cycles = intent.getIntExtra("cycles", 10)
        val seconds = intent.getIntExtra("seconds", 120)
        val runs = intent.getIntExtra("runs", 3)

        // A raw thread: the receiver returns immediately, so no 10 s broadcast deadline applies.
        Thread({
            try {
                when (action) {
                    ACTION_SMOKE -> runSmoke(context, model, prompt, maxTokens)
                    ACTION_SMOKE_CYCLE -> runCycle(context, model, cycles)
                    ACTION_SMOKE_SUSTAIN -> runSustain(context, model, seconds)
                    else -> runLoadTiming(context, model, runs)
                }
            } catch (t: Throwable) {
                Log.e(TAG, "SMOKE failed: ${t.javaClass.simpleName}: ${t.message}", t)
            }
        }, "ullm-smoke").start()
    }

    private fun resolveModel(context: Context, path: String): File {
        val direct = File(path)
        Log.i(
            TAG,
            "file: path=$path exists=${direct.exists()} isFile=${direct.isFile} " +
                "canRead=${direct.canRead()} length=${direct.length()}",
        )
        if (direct.isFile && direct.canRead()) return direct

        // If the broadcast used the emulated path but the app sees a different mount, retry
        // by filename inside its own external files dir.
        val fallback = File(context.getExternalFilesDir("models"), direct.name)
        Log.i(
            TAG,
            "file fallback: $fallback exists=${fallback.exists()} " +
                "isFile=${fallback.isFile} canRead=${fallback.canRead()}",
        )
        if (fallback.isFile && fallback.canRead()) return fallback
        throw GgufInspector.InspectException("cannot read model at $path")
    }

    private fun runSmoke(context: Context, path: String, prompt: String, maxTokens: Int) {
        val started = SystemClock.elapsedRealtime()
        val model = resolveModel(context, path)
        Log.i(TAG, "SMOKE start model=${model.absolutePath} prompt=\"$prompt\" maxTokens=$maxTokens")

        val info = GgufInspector.inspectFile(model.absolutePath)
        Log.i(
            TAG,
            "inspect: arch=${info.arch} class=${Classifier.classifyModel(info)} " +
                "blocks=${info.blockCount} embd=${info.embeddingLength} " +
                "heads=${info.headCount} kvHeads=${info.headCountKv} " +
                "ctxTrain=${info.contextLength} window=${info.slidingWindow} " +
                "tensors=${info.tensorCount} tensorBytes=${info.tensorBytes} " +
                "dataStart=${info.dataStart} total=${info.totalModelBytes} " +
                "shard=${info.shardIndex}/${info.shardCount} " +
                "chatTemplate=${info.hasChatTemplate}",
        )

        val threads = CpuInfo.read(cap = 4).performanceCores
        Log.i(TAG, "threads=$threads cores=${CpuInfo.read(cap = 4)} ${memLine()}")

        val load = NativeEngine.load(
            model.absolutePath,
            NativeEngine.Config(
                nCtx = 512,
                nBatch = 256,
                nThreads = threads,
                nThreadsBatch = threads,
                kvType = "q8_0",
            ),
        )
        Log.i(TAG, "load: ${load.loadMs} ms ctx=${load.ctx} batch=${load.nBatch} " +
            "threads=${load.nThreads} kvFallback=${load.kvFallback} ${rssLine()}")

        val text = StringBuilder()
        val stats = NativeEngine.generate(
            messages = listOf(NativeEngine.Message("user", prompt)),
            params = NativeEngine.Params(maxTokens = maxTokens, temperature = 0.0f),
        ) { piece -> text.append(piece) }

        Log.i(
            TAG,
            "generate: prompt=${stats.promptTokens} generated=${stats.generatedTokens} " +
                "prefill=${stats.prefillMs} ms decode=${stats.decodeMs} ms " +
                "tokPerSec=${stats.tokPerSec} kvReused=${stats.kvReused} " +
                "turnsDropped=${stats.turnsDropped} cancelled=${stats.cancelled} ${rssLine()} ${ioLine()}",
        )
        Log.i(TAG, "text: ${text.toString().replace("\n", "\\n")}")

        val eject = NativeEngine.eject()
        Log.i(TAG, "eject: wasLoaded=${eject.wasLoaded} ${eject.ms} ms ${rssLine()}")
        Log.i(TAG, "SMOKE done in ${SystemClock.elapsedRealtime() - started} ms")
    }

    private fun runCycle(context: Context, path: String, cycles: Int) {
        val model = resolveModel(context, path)
        val threads = CpuInfo.read(cap = 4).performanceCores
        Log.i(TAG, "CYCLE start model=${model.absolutePath} cycles=$cycles threads=$threads ${memLine()}")
        var firstAfterEject = -1L
        var maxAfterLoad = 0L

        for (i in 1..cycles) {
            val load = NativeEngine.load(
                model.absolutePath,
                NativeEngine.Config(
                    nCtx = 256,
                    nBatch = 256,
                    nThreads = threads,
                    nThreadsBatch = threads,
                ),
            )
            val rssLoaded = rssKb()
            maxAfterLoad = maxOf(maxAfterLoad, rssLoaded)
            val eject = NativeEngine.eject()
            val rssAfter = rssKb()
            if (firstAfterEject < 0) firstAfterEject = rssAfter
            Log.i(
                TAG,
                "cycle $i/$cycles load=${load.loadMs} ms eject=${eject.ms} ms " +
                    "rssAfterLoad=${rssLoaded} kB rssAfterEject=${rssAfter} kB " +
                    "growth=${rssAfter - firstAfterEject} kB",
            )
            SystemClock.sleep(400)
        }
        Log.i(
            TAG,
            "CYCLE done: maxRssAfterLoad=$maxAfterLoad kB " +
                "rssAfterEject=$firstAfterEject…${rssKb()} kB " +
                "growth=${rssKb() - firstAfterEject} kB over $cycles cycles",
        )
    }

    private fun runSustain(context: Context, path: String, seconds: Int) {
        val model = resolveModel(context, path)
        val threads = CpuInfo.read(cap = 4).performanceCores
        Log.i(TAG, "SUSTAIN start model=${model.absolutePath} seconds=$seconds threads=$threads ${memLine()}")

        val load = NativeEngine.load(
            model.absolutePath,
            NativeEngine.Config(nCtx = 8192, nBatch = 512, nThreads = threads, nThreadsBatch = threads),
        )
        Log.i(TAG, "SUSTAIN load: ${load.loadMs} ms ctx=${load.ctx} ${rssLine()}")

        // One long generation with EOS ignored: this measures decode rate, not answer length.
        // maxTokens is bounded by seconds, using the measured ~20 tok/s worst case.
        val started = SystemClock.elapsedRealtime()
        var pieces = 0
        val stats = NativeEngine.generate(
            messages = listOf(NativeEngine.Message("user", "Count upward from one, one number per line.")),
            params = NativeEngine.Params(
                maxTokens = seconds * 24,
                temperature = 0.0f,
                ignoreEos = true,
            ),
        ) { pieces++ }

        val wallMs = SystemClock.elapsedRealtime() - started
        val windows = stats.windowTokPerSec.joinToString(",") { String.format("%.1f", it) }
        Log.i(
            TAG,
            "SUSTAIN result: wall=${wallMs} ms generated=${stats.generatedTokens} " +
                "cancelled=${stats.cancelled} decode=${stats.decodeMs} ms tokPerSec=${stats.tokPerSec} " +
                "windows=[$windows] pieces=$pieces ${rssLine()}",
        )

        val eject = NativeEngine.eject()
        Log.i(TAG, "SUSTAIN eject: ${eject.ms} ms ${rssLine()}")
        Log.i(TAG, "SUSTAIN done in ${SystemClock.elapsedRealtime() - started} ms")
    }

    /**
     * §10 end-to-end engine run: inspect → profile → plan → load (verbose) → generate →
     * telemetry → eject, with no UI.
     *
     * The point of this action is evidence: it logs the planner's *estimated* KV and compute
     * buffer next to llama.cpp's own load log (`ULLM-native` tag), so the formulas can be checked
     * against reality instead of being assumed correct.
     */
    private fun runPlan(context: Context, path: String, prompt: String, maxTokens: Int) {
        val started = SystemClock.elapsedRealtime()
        val model = resolveModel(context, path)
        val modelsDir = context.getExternalFilesDir("models")?.absolutePath
            ?: context.filesDir.absolutePath

        val infoJson = Engine.inspectLocal(model.absolutePath)
        val deviceJson = Engine.profileDevice(modelsDir, force = true)
        val planJson = Engine.plan(infoJson, deviceJson, """{"preset":"Balanced"}""")
        Log.i(TAG, "PLAN device=$deviceJson")
        Log.i(TAG, "PLAN plan=$planJson")
        val plan = Json.parse(planJson)
        if (!plan.bool("ok")) {
            Log.e(TAG, "PLAN failed: ${plan.str("error")}")
            return
        }

        val info = GgufInspector.inspectFile(model.absolutePath)
        val kvPerToken = Planner.kvPerTokenBytes(info, KvType.Q8_0) ?: 0.0
        val ctx = plan.int("autoFitCtx").coerceIn(512, 4096)
        val expectedKv = (kvPerToken * ctx).toLong()
        // The comparison must use the ubatch the engine will actually load with (nBatch 256),
        // not the planner's 512 default.
        val expectedCompute = Planner.computeBufferBytes(info, ubatch = 256)
        Log.i(
            TAG,
            "PLAN expect ctx=$ctx kvPerToken=$kvPerToken expectedKvBytes=$expectedKv " +
                "computeAtUbatch256=$expectedCompute computeBufferBytes=${plan.long("computeBufferBytes")} " +
                "overheadBytes=${plan.long("overheadBytes")} " +
                "hotBytes=${plan.long("hotBytes")} estTokPerSec=${plan.double("estTokPerSec")}",
        )

        val threads = CpuInfo.read(cap = 4).performanceCores
        val load = NativeEngine.load(
            model.absolutePath,
            NativeEngine.Config(
                nCtx = ctx,
                nBatch = 256,
                nThreads = threads,
                nThreadsBatch = threads,
                kvType = "q8_0",
                verbose = true,
            ),
        )
        Log.i(TAG, "PLAN load=${load.loadMs} ms ctx=${load.ctx} ${rssLine()}")

        // Prime the sampler *after* the load so the window covers generation, not mmap faults.
        val sampler = TelemetrySampler()
        sampler.sample(modelFileBytes = model.length())

        val text = StringBuilder()
        val stats = NativeEngine.generate(
            messages = listOf(NativeEngine.Message("user", prompt)),
            params = NativeEngine.Params(maxTokens = maxTokens, temperature = 0.0f),
        ) { piece -> text.append(piece) }

        val snapshot = sampler.sample(
            tokensGenerated = stats.generatedTokens.toLong(),
            modelFileBytes = model.length(),
        )
        Log.i(
            TAG,
            "PLAN generate prompt=${stats.promptTokens} generated=${stats.generatedTokens} " +
                "decode=${stats.decodeMs} ms tokPerSec=${stats.tokPerSec} " +
                "text=\"${text.toString().replace("\n", "\\n")}\"",
        )
        if (snapshot != null) Log.i(TAG, "PLAN telemetry ${snapshot.toJson()}")

        val eject = NativeEngine.eject()
        Log.i(TAG, "PLAN eject=${eject.ms} ms ${rssLine()}")
        Log.i(TAG, "PLAN done in ${SystemClock.elapsedRealtime() - started} ms")
    }

    // ---- storage / load timing --------------------------------------------------------------

    /**
     * Cold-load timing per storage location. `posix_fadvise(DONTNEED)` evicts this file's clean
     * page-cache pages, which is the closest a non-root app can get to `drop_caches`. The
     * `read_bytes` delta from /proc/self/io is the ground truth for "came from storage".
     */
    private fun runLoadTiming(context: Context, path: String, runs: Int) {
        val model = resolveModel(context, path)
        val threads = CpuInfo.read(cap = 4).performanceCores
        Log.i(TAG, "LOAD start model=${model.absolutePath} runs=$runs threads=$threads " +
            "length=${model.length()} ${memLine()}")

        for (i in 1..runs) {
            val evicted = dropPageCache(model)
            SystemClock.sleep(500)
            val readBefore = ioReadBytes()
            val load = NativeEngine.load(
                model.absolutePath,
                NativeEngine.Config(nCtx = 512, nBatch = 512, nThreads = threads, nThreadsBatch = threads),
            )
            val readAfter = ioReadBytes()
            val eject = NativeEngine.eject()
            Log.i(
                TAG,
                "LOAD run $i/$runs evicted=$evicted loadMs=${load.loadMs} " +
                    "readBytes=${readAfter - readBefore} ejectMs=${eject.ms} ${rssLine()}",
            )
            SystemClock.sleep(500)
        }
        Log.i(TAG, "LOAD done")
    }

    /** Evicts a file's clean page-cache pages. Returns false if the platform refused. */
    private fun dropPageCache(file: File): Boolean =
        runCatching { Native.dropFileCache(file.absolutePath) }.getOrDefault(false)

    private fun ioReadBytes(): Long = runCatching {
        File("/proc/self/io").readLines()
            .firstOrNull { it.startsWith("read_bytes:") }
            ?.substringAfter(":")?.trim()?.toLongOrNull() ?: -1L
    }.getOrDefault(-1L)

    // ---- /proc helpers --------------------------------------------------------------------

    private fun rssKb(): Long = runCatching {
        File("/proc/self/status").readLines()
            .firstOrNull { it.startsWith("VmRSS:") }
            ?.split(Regex("\\s+"))?.getOrNull(1)?.toLongOrNull() ?: -1L
    }.getOrDefault(-1L)

    private fun rssLine(): String = runCatching {
        val lines = File("/proc/self/status").readLines()
        fun pick(key: String) = lines.firstOrNull { it.startsWith("$key:") }
            ?.split(Regex("\\s+"))?.getOrNull(1) ?: "?"
        val rest = File("/proc/self/stat").readText()
            .substringAfter(") ").split(' ')
        "rss=${pick("VmRSS")} kB hwm=${pick("VmHWM")} kB " +
            "majflt=${rest.getOrNull(9)} minflt=${rest.getOrNull(7)}"
    }.getOrDefault("rss=?")

    private fun ioLine(): String = runCatching {
        val lines = File("/proc/self/io").readLines()
        fun pick(key: String) = lines.firstOrNull { it.startsWith("$key:") }?.substringAfter(":")?.trim() ?: "?"
        "read_bytes=${pick("read_bytes")} rchar=${pick("rchar")}"
    }.getOrDefault("read_bytes=?")

    private fun memLine(): String = runCatching {
        val lines = File("/proc/meminfo").readLines()
        fun pick(key: String) = lines.firstOrNull { it.startsWith("$key:") }
            ?.split(Regex("\\s+"))?.getOrNull(1) ?: "?"
        "memTotal=${pick("MemTotal")} kB memAvailable=${pick("MemAvailable")} kB"
    }.getOrDefault("mem=?")

    private companion object {
        const val TAG = "ULLM"
        const val ACTION_SMOKE = "com.universalllm.app.SMOKE"
        const val ACTION_SMOKE_CYCLE = "com.universalllm.app.SMOKE_CYCLE"
        const val ACTION_SMOKE_SUSTAIN = "com.universalllm.app.SMOKE_SUSTAIN"
        const val ACTION_SMOKE_LOAD = "com.universalllm.app.SMOKE_LOAD"
        const val ACTION_SMOKE_CANCEL = "com.universalllm.app.SMOKE_CANCEL"
        const val ACTION_SMOKE_PROFILE = "com.universalllm.app.SMOKE_PROFILE"
        const val ACTION_SMOKE_PLAN = "com.universalllm.app.SMOKE_PLAN"
    }
}
