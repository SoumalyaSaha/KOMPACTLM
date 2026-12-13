package com.universalllm.app

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.os.SystemClock
import android.util.Log
import com.universalllm.app.engine.profiler.CpuInfo
import com.universalllm.app.engine.profiler.Profiler
import com.universalllm.app.engine.EngineFacade
import com.universalllm.app.engine.Json
import com.universalllm.app.engine.NativeEngine
import com.universalllm.app.engine.contract.DownloadProgress
import com.universalllm.app.engine.contract.DownloadState
import com.universalllm.app.engine.contract.ChatMessage
import com.universalllm.app.engine.contract.LoadConfig
import com.universalllm.app.engine.contract.LoadState
import com.universalllm.app.engine.contract.SamplerParams
import com.universalllm.app.engine.contract.TokenEvent
import com.universalllm.app.engine.RealEngine
import com.universalllm.app.engine.download.ModelDownloader
import com.universalllm.app.engine.gguf.Classifier
import com.universalllm.app.engine.gguf.GgufInspector
import com.universalllm.app.engine.compression.ChatTurn
import com.universalllm.app.engine.compression.CompressionRequest
import com.universalllm.app.engine.compression.CompressionResult
import com.universalllm.app.engine.compression.DeterministicContextCompressor
import com.universalllm.app.engine.compression.HeuristicTokenCounter
import com.universalllm.app.engine.compression.Role
import com.universalllm.app.engine.hf.HfClient
import com.universalllm.app.engine.hf.RemoteModels
import com.universalllm.app.engine.planner.KvType
import com.universalllm.app.engine.planner.Planner
import com.universalllm.app.engine.store.LocalModelStore
import com.universalllm.app.engine.telemetry.TelemetrySampler
import java.io.File
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking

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
        if (action == ACTION_SMOKE_PLAN) {            val model = intent.getStringExtra("model")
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
        if (action == ACTION_SMOKE_ENGINE) {
            val model = intent.getStringExtra("model")
            if (model.isNullOrBlank()) {
                Log.e(TAG, "ENGINE: missing --es model")
                return
            }
            val prompt = intent.getStringExtra("prompt") ?: "Say hello in five words."
            val maxTokens = intent.getIntExtra("maxTokens", 48)
            val soakSeconds = intent.getIntExtra("soakSeconds", 0)
            Thread({
                try {
                    runEngine(context, model, prompt, maxTokens, soakSeconds)
                } catch (t: Throwable) {
                    Log.e(TAG, "ENGINE failed: ${t.javaClass.simpleName}: ${t.message}", t)
                }
            }, "ullm-engine").start()
            return
        }
        if (action == ACTION_SMOKE_TELEMETRY) {
            val model = intent.getStringExtra("model")
            if (model.isNullOrBlank()) { Log.e(TAG, "TELEMETRY: missing model"); return }
            Thread({
                val engine = RealEngine(context)
                try {
                    runBlocking { engine.loadModel(model, LoadConfig()).toList() }
                    runBlocking {
                        engine.telemetry().take(8).collect {
                            // Bare timestamps; logcat -v epoch prints actual arrival time.
                            Log.i(TAG, "TELEMETRY-PROBE tok/s=${it.tokPerSec}")
                        }
                    }
                    runBlocking { engine.eject().first() }
                } catch (t: Throwable) { Log.e(TAG, "TELEMETRY failed: ${t.message}") }
                finally { engine.close() }
            }, "ullm-telemetry").start()
            return
        }
        if (action == ACTION_SMOKE_COMPRESS_LATENCY) {
            Thread({
                try {
                    val turns = ArrayList<ChatTurn>()
                    val turnCount = intent.getIntExtra("turns", 600)
                    val words = ("the planner keeps context within the budget and records provenance "
                        + "for each retained item while the streamer pages experts").split(" ")
                    for (i in 1..turnCount) {
                        val text = (1..30).joinToString(" ") { words[(i + it) % words.size] } +
                            " turn $i must keep detail $i and never exceed 600 tokens"
                        turns.add(
                            ChatTurn(
                                i.toLong(),
                                if (i % 2 == 0) Role.ASSISTANT else Role.USER,
                                text, i * 1000L,
                                HeuristicTokenCounter.estimate(text),
                            ),
                        )
                    }
                    val times = ArrayList<Long>()
                    var projected = 0
                    var lastStages: Map<String, Long> = emptyMap()
                    val indexTimes = ArrayList<Long>()
                    runBlocking {
                        repeat(15) { round ->
                            val c = DeterministicContextCompressor()
                            for (t in turns) {
                                val s = System.nanoTime()
                                c.indexTurn(t)
                                if (round == 0) indexTimes.add((System.nanoTime() - s) / 1000) // microseconds
                            }
                            val started = System.nanoTime()
                            val r = c.maybeCompress(
                                CompressionRequest(
                                    "bench", 1, "You are a helpful assistant.", null, turns,
                                    turns.last(), 32768, 256,
                                ),
                            )
                            times.add((System.nanoTime() - started) / 1_000_000)
                            lastStages = c.lastStageMs
                            if (r is CompressionResult.Compressed) projected = r.block.renderedTokens
                        }
                    }
                    times.sort()
                    indexTimes.sort()
                    Log.i(TAG, "INDEX perTurn us p50=${indexTimes[indexTimes.size / 2]} p95=${indexTimes[(indexTimes.size * 95) / 100]} max=${indexTimes.last()} n=${indexTimes.size}")
                    Log.i(TAG, "COMPRESS turns=$turnCount p50=${times[times.size / 2]} ms p95=${times[(times.size * 95) / 100]} ms " +
                        "max=${times.last()} ms all=$times blockTokens=$projected turns=${turns.size} lastStages=$lastStages")
                } catch (t: Throwable) {
                    Log.e(TAG, "COMPRESS failed: ${t.javaClass.simpleName}: ${t.message}", t)
                }
            }, "ullm-compress").start()
            return
        }
        if (action == ACTION_SMOKE_INSPECT) {
            val model = intent.getStringExtra("model")
            if (model.isNullOrBlank()) { Log.e(TAG, "INSPECT: missing --es model"); return }
            Thread({
                try {
                    val file = resolveModel(context, model)
                    val info = GgufInspector.inspectFile(file.absolutePath)
                    fun tn(t: Int) = GgmlTypeNames[t] ?: "type$t"
                    val exps = info.tensors.filter { it.name.contains("_exps") }
                    val rest = info.tensors.filter { !it.name.contains("_exps") }
                    Log.i(TAG, "INSPECT arch=${info.arch} tensors=${info.tensors.size} bytes=${info.tensors.sumOf { it.size }}")
                    Log.i(TAG, "INSPECT expertPool bytes=${exps.sumOf { it.size }} tensors=${exps.size} " +
                        "byType=" + exps.groupBy { tn(it.type) }.mapValues { e -> e.value.sumOf { it.size } })
                    Log.i(TAG, "INSPECT hotSet bytes=${rest.sumOf { it.size }} tensors=${rest.size} " +
                        "byType=" + rest.groupBy { tn(it.type) }.mapValues { e -> e.value.sumOf { it.size } })
                    for (blk in 6..17) {
                        val names = info.tensors.map { it.name }.filter { it.startsWith("blk.$blk.") }
                        Log.i(TAG, "INSPECT blk.$blk n=${names.size} names=${names.joinToString(",")}")
                    }
                } catch (t: Throwable) {
                    Log.e(TAG, "INSPECT failed: ${t.javaClass.simpleName}: ${t.message}", t)
                }
            }, "ullm-inspect").start()
            return
        }
        if (action == ACTION_SMOKE_EJECT) {
            // Sends the notification EJECT intent from inside the app process. Release
            // notifications hold exactly this PendingIntent; the shell cannot start a
            // non-exported service component, so this is how the harness reaches it.
            try {
                context.startService(com.universalllm.app.service.InferenceService.ejectIntent(context))
                Log.i(TAG, "EJECT intent dispatched")
            } catch (t: Throwable) {
                Log.e(TAG, "EJECT intent failed: ${t.message}")
            }
            return
        }
        if (action == ACTION_SMOKE_HF) {
            val repo = intent.getStringExtra("repo")
                ?: "bartowski/SmolLM2-135M-Instruct-GGUF"
            val file = intent.getStringExtra("file")
            val query = intent.getStringExtra("query") ?: repo.substringAfterLast('/')
            val token = intent.getStringExtra("token")
            val limit = intent.getIntExtra("limit", 5)
            val skipDownload = intent.getBooleanExtra("skipDownload", false)
            Thread({
                try {
                    runHf(context, repo, file, query, token, limit, skipDownload)
                } catch (t: Throwable) {
                    Log.e(TAG, "HF failed: ${t.javaClass.simpleName}: ${t.message}", t)
                }
            }, "ullm-hf").start()
            return
        }
        if (action == ACTION_SMOKE_SESSION) {
            // Step 0 (broken-bolt): does a later short prompt inherit an earlier turn's
            // context? B runs after A in one load; C runs the same prompt after a reload.
            val model = intent.getStringExtra("model")
            if (model.isNullOrBlank()) { Log.e(TAG, "SESSION: missing --es model"); return }
            Thread({
                try {
                    runSessionSwitch(context, model)
                } catch (t: Throwable) {
                    Log.e(TAG, "SESSION failed: ${t.javaClass.simpleName}: ${t.message}", t)
                }
            }, "ullm-session").start()
            return
        }
        if (action == ACTION_SMOKE_CANCEL_TEST) {
            // Step 0 regression: cancel during a long prefill, then generate again with the
            // original prompt on the same load. The second output must equal the first
            // (fresh-context) output exactly; a watermark that over-claims cached KV
            // positions makes it diverge.
            val model = intent.getStringExtra("model")
            if (model.isNullOrBlank()) {
                Log.e(TAG, "CANCEL_TEST: missing --es model")
                return
            }
            Thread({
                try {
                    runCancelTest(context, model)
                } catch (t: Throwable) {
                    Log.e(TAG, "CANCEL_TEST failed: ${t.javaClass.simpleName}: ${t.message}", t)
                }
            }, "ullm-cancel-test").start()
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
                    ACTION_SMOKE -> runSmoke(
                        context, model, prompt, maxTokens,
                        noRepack = intent.getBooleanExtra("noRepack", false),
                        dumpNodes = intent.getBooleanExtra("dumpNodes", false),
                        nCtx = intent.getIntExtra("nCtx", 512),
                        traceMoe = intent.getBooleanExtra("traceMoe", false),
                        reasoning = com.universalllm.app.engine.reasoning.ReasoningEffort.valueOf(
                            (intent.getStringExtra("reasoning") ?: "default").uppercase(),
                        ),
                    )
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

    private fun runSmoke(
        context: Context,
        path: String,
        prompt: String,
        maxTokens: Int,
        noRepack: Boolean = false,
        dumpNodes: Boolean = false,
        nCtx: Int = 512,
        traceMoe: Boolean = false,
        reasoning: com.universalllm.app.engine.reasoning.ReasoningEffort =
            com.universalllm.app.engine.reasoning.ReasoningEffort.DEFAULT,
    ) {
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
                nCtx = nCtx,
                nBatch = 256,
                nThreads = threads,
                nThreadsBatch = threads,
                kvType = "q8_0",
                noRepack = noRepack,
                dumpNodes = dumpNodes,
                traceMoe = traceMoe,
            ),
        )
        Log.i(TAG, "load: ${load.loadMs} ms ctx=${load.ctx} batch=${load.nBatch} " +
            "threads=${load.nThreads} kvFallback=${load.kvFallback} ${rssLine()}")

        val text = StringBuilder()
        val stats = NativeEngine.generate(
            messages = listOf(NativeEngine.Message("user", prompt)),
            params = NativeEngine.Params(
                maxTokens = maxTokens,
                temperature = 0.0f,
                reasoningEffort = reasoning,
            ),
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

    private fun runSessionSwitch(context: Context, path: String) {
        val model = resolveModel(context, path)
        val threads = CpuInfo.read(cap = 4).performanceCores
        fun gen(prompt: String, max: Int): Pair<String, NativeEngine.GenStats> {
            val text = StringBuilder()
            val stats = NativeEngine.generate(
                messages = listOf(NativeEngine.Message("user", prompt)),
                params = NativeEngine.Params(maxTokens = max, temperature = 0.0f),
            ) { piece -> text.append(piece) }
            return text.toString() to stats
        }
        val config = NativeEngine.Config(nCtx = 2048, nBatch = 256, nThreads = threads, nThreadsBatch = threads)
        Log.i(TAG, "SESSION load: ${NativeEngine.load(model.absolutePath, config).loadMs} ms")

        val (a, sa) = gen("How do I fix a broken bolt on a bicycle?", 24)
        Log.i(TAG, "SESSION A kvReused=${sa.kvReused} prompt=${sa.promptTokens} gen=${sa.generatedTokens} text=\"$a\"")
        val (b, sb) = gen("Reply OK", 16)
        Log.i(TAG, "SESSION B kvReused=${sb.kvReused} prompt=${sb.promptTokens} gen=${sb.generatedTokens} text=\"$b\"")

        Log.i(TAG, "SESSION eject: ${NativeEngine.eject().ms} ms")
        Log.i(TAG, "SESSION reload: ${NativeEngine.load(model.absolutePath, config).loadMs} ms")
        val (c, sc) = gen("Reply OK", 16)
        Log.i(TAG, "SESSION C kvReused=${sc.kvReused} prompt=${sc.promptTokens} gen=${sc.generatedTokens} text=\"$c\"")
        Log.i(TAG, "SESSION eject: ${NativeEngine.eject().ms} ms")
    }

    private fun runCancelTest(context: Context, path: String) {
        val model = resolveModel(context, path)
        val threads = CpuInfo.read(cap = 4).performanceCores
        val base = "Say hello in five words."
        val filler = StringBuilder(base).append(" ").append("The sea is wide and deep and calm. ".repeat(140)).toString()
        fun gen(prompt: String): Pair<String, NativeEngine.GenStats> {
            val text = StringBuilder()
            val stats = NativeEngine.generate(
                messages = listOf(NativeEngine.Message("user", prompt)),
                params = NativeEngine.Params(maxTokens = 32, temperature = 0.0f),
            ) { piece -> text.append(piece) }
            return text.toString() to stats
        }

        val load = NativeEngine.load(
            model.absolutePath,
            NativeEngine.Config(nCtx = 4096, nBatch = 256, nThreads = threads, nThreadsBatch = threads, kvType = "q8_0"),
        )
        Log.i(TAG, "CANCEL_TEST load: ${load.loadMs} ms ctx=${load.ctx}")

        val (first, s1) = gen(base)
        Log.i(TAG, "CANCEL_TEST gen1 prompt=${s1.promptTokens} gen=${s1.generatedTokens} text=\"$first\"")

        // Long prompt whose prefill spans several chunks; cancel shortly after it starts.
        var s2: NativeEngine.GenStats? = null
        val worker = Thread({
            val (_, stats) = gen(filler)
            s2 = stats
        }, "ullm-cancel-gen")
        worker.start()
        Thread.sleep(700)
        NativeEngine.cancel()
        worker.join(60_000)
        Log.i(TAG, "CANCEL_TEST gen2 cancelled=${s2?.cancelled} generated=${s2?.generatedTokens} kvReused=${s2?.kvReused}")

        val (third, s3) = gen(base)
        Log.i(TAG, "CANCEL_TEST gen3 prompt=${s3.promptTokens} gen=${s3.generatedTokens} kvReused=${s3.kvReused} text=\"$third\"")
        Log.i(TAG, "CANCEL_TEST ${if (third == first) "PASS identical" else "FAIL diverged"}")

        val eject = NativeEngine.eject()
        Log.i(TAG, "CANCEL_TEST eject: wasLoaded=${eject.wasLoaded} ${eject.ms} ms")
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

        val infoJson = EngineFacade.inspectLocal(model.absolutePath)
        val deviceJson = EngineFacade.profileDevice(modelsDir, force = true)
        val planJson = EngineFacade.plan(infoJson, deviceJson, """{"preset":"Balanced"}""")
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

    // ---- RealEngine (§12B) -------------------------------------------------------------------

    /**
     * Exercises the public contract end to end: defaults -> planner-gated load -> streaming
     * generation -> telemetry -> eject. `soakSeconds` repeats generation back to back for the
     * M5 soak acceptance (0 = one answer).
     */
    private fun runEngine(
        context: Context,
        path: String,
        prompt: String,
        maxTokens: Int,
        soakSeconds: Int,
    ) {
        val engine = RealEngine(context)
        try {
            val defaults = runBlocking { engine.getDefaults().first() }
            Log.i(
                TAG,
                "ENGINE defaults minCtx=${defaults.minAutoFitCtx} guardrail=${defaults.guardrail} " +
                    "kv=${defaults.kvType} threads=${defaults.threads} " +
                    "hfToken=${if (defaults.hfToken.isBlank()) "none" else "set"}",
            )

            val states = runBlocking { engine.loadModel(path, LoadConfig()).toList() }
            val loaded = states.filterIsInstance<LoadState.Loaded>().lastOrNull()
            Log.i(TAG, "ENGINE load states=${states.map { it.javaClass.simpleName }}")
            if (loaded == null) {
                val failed = states.filterIsInstance<LoadState.Failed>().lastOrNull()
                Log.e(TAG, "ENGINE load failed: ${failed?.error} explanation=${failed?.explanation}")
                return
            }
            Log.i(
                TAG,
                "ENGINE loaded ctx=${loaded.ctx} batch=${loaded.nBatch} threads=${loaded.nThreads} " +
                    "loadMs=${loaded.loadMs} kvFallback=${loaded.kvFallback} badge=${loaded.badge} " +
                    "why=\"${loaded.explanation}\"",
            )

            val started = SystemClock.elapsedRealtime()
            var rounds = 0
            var generated = 0
            var cancelled = false
            var lastText = ""
            do {
                rounds++
                val text = StringBuilder()
                var done: TokenEvent.Done? = null
                var error: String? = null
                runBlocking {
                    engine.generate(
                        listOf(ChatMessage("user", prompt)),
                        SamplerParams(maxTokens = maxTokens, temperature = 0.2f),
                    ).collect { event ->
                        when (event) {
                            is TokenEvent.Token -> text.append(event.text)
                            is TokenEvent.Done -> done = event
                            is TokenEvent.Error -> error = event.message
                        }
                    }
                }
                val err = error
                if (err != null) {
                    Log.e(TAG, "ENGINE generate error=$err")
                    break
                }
                val stats = done
                if (stats == null) {
                    Log.e(TAG, "ENGINE generate produced no terminal event")
                    break
                }
                generated += stats.stats.generatedTokens
                cancelled = cancelled || stats.stats.cancelled
                lastText = text.toString()
                if (rounds <= 3 || rounds % 50 == 0) {
                    Log.i(
                        TAG,
                        "ENGINE round $rounds generated=${stats.stats.generatedTokens} " +
                            "tokPerSec=${stats.stats.tokPerSec} cancelled=${stats.stats.cancelled} " +
                            "text=\"${lastText.take(100).replace("\n", "\\n")}\"",
                    )
                }
            } while (soakSeconds > 0 &&
                SystemClock.elapsedRealtime() - started < soakSeconds * 1000L
            )

            val wallMs = SystemClock.elapsedRealtime() - started
            Log.i(
                TAG,
                "ENGINE soak rounds=$rounds generated=$generated wall=$wallMs ms " +
                    "cancelled=$cancelled averageTokPerSec=" +
                    String.format("%.2f", if (wallMs > 0) generated * 1000.0 / wallMs else 0.0) +
                    " last=\"${lastText.take(100).replace("\n", "\\n")}\" ${rssLine()}",
            )

            runBlocking {
                engine.telemetry().take(3).collect { t ->
                    Log.i(
                        TAG,
                        "ENGINE telemetry cpu=${t.cpuName} cpuTemp=${t.cpuTempC}C " +
                            "thermal=${t.thermalStatus} memTotal=${t.memTotalMb}MiB " +
                            "os=${t.memUsedByOsMb} model=${t.memUsedByModelMb} " +
                            "free=${t.memFreeMb} resident=${t.modelResidentMb} " +
                            "mapped=${t.modelMappedMb} flash=${t.flashReadMBps}MiB/s " +
                            "majflt/s=${t.majorFaultsPerSec} cpu%=${t.processCpuPct} " +
                            "batt=${t.batteryTempC}C tok/s=${t.tokPerSec}",
                    )
                }
            }

            val eject = runBlocking { engine.eject().first() }
            Log.i(
                TAG,
                "ENGINE eject wasLoaded=${eject.wasLoaded} ${eject.ms} ms ${rssLine()}",
            )
        } finally {
            engine.close()
            Log.i(TAG, "ENGINE done ${rssLine()}")
        }
    }

    // ---- Hugging Face (§8) ------------------------------------------------------------------

    /**
     * §8 end-to-end: search → repo detail with pre-download fit badges (header peek) → download
     * with SHA-256 verification → local library listing.
     *
     * Run it twice to exercise resume: the first run leaves `.part` files when it is interrupted
     * (network off or process kill), the second sends `Range` and finishes. `skipDownload=true`
     * exercises search/detail only, which is useful while the network is offline.
     */
    private fun runHf(
        context: Context,
        repo: String,
        file: String?,
        query: String,
        token: String?,
        limit: Int,
        skipDownload: Boolean,
    ) {
        val started = SystemClock.elapsedRealtime()
        val modelsDir = File(context.filesDir, "models").apply { mkdirs() }
        val cacheFile = File(context.cacheDir, "profile-bench.json")
        Log.i(TAG, "HF start repo=$repo query=\"$query\" dir=$modelsDir ${memLine()}")

        val client = HfClient(token = token)
        try {
            val device = Profiler.profile(modelsDir.absolutePath, cacheFile, force = false)
            val remote = RemoteModels(client = client, device = { device })

            val chosen = runBlocking {
                val rows = remote.search(query, limit)
                Log.i(TAG, "HF search n=${rows.size}")
                rows.take(5).forEach { row ->
                    Log.i(
                        TAG,
                        "HF row repo=${row.repoId} downloads=${row.downloads} stars=${row.stars} " +
                            "updated=${row.updatedAgo} desc=\"${row.description.take(100)}\"",
                    )
                }

                val detail = remote.detail(repo)
                Log.i(
                    TAG,
                    "HF detail repo=${detail.summary.repoId} downloads=${detail.summary.downloads} " +
                        "params=${detail.parameters} arch=${detail.architecture} " +
                        "formats=${detail.formats} caps=${detail.capabilities} " +
                        "readme=${detail.readme.length} chars",
                )
                detail.files.forEach { f ->
                    Log.i(
                        TAG,
                        "HF file name=${f.name} quant=${f.quant} size=${f.sizeBytes} " +
                            "shards=${f.shardCount} badge=${f.badge ?: "unknown"} " +
                            "ram=${f.ramPinnedBytes} flash=${f.flashStreamedBytes} " +
                            "rec=${f.recommended} sha=${f.sha256?.take(12) ?: "none"}",
                    )
                }
                detail.files.firstOrNull { it.name == file }?.name
                    ?: detail.files.firstOrNull { it.recommended }?.name
                    ?: detail.files.firstOrNull()?.name
            }

            if (chosen == null) {
                Log.e(TAG, "HF no GGUF file to download")
                return
            }
            if (skipDownload) {
                Log.i(TAG, "HF skipDownload=true chosen=$chosen")
                return
            }

            val store = LocalModelStore(modelsDir)
            val downloader = ModelDownloader(client, store)
            var lastBucket = -1
            var last: DownloadProgress? = null
            runBlocking {
                downloader.download(repo, chosen).collect { p ->
                    val bucket = (p.percent / 10.0).toInt()
                    if (p.state != DownloadState.Downloading || bucket != lastBucket) {
                        Log.i(
                            TAG,
                            "HF progress state=${p.state} file=${p.file} " +
                                "bytes=${p.bytesDownloaded}/${p.totalBytes} " +
                                "pct=${String.format("%.1f", p.percent)} " +
                                "speed=${String.format("%.2f", p.bytesPerSecond / 1_048_576.0)} MiB/s " +
                                "files=${p.filesDone}/${p.filesTotal} err=${p.error ?: "-"}",
                        )
                        lastBucket = bucket
                    }
                    last = p
                }
            }

            val final = last
            Log.i(
                TAG,
                "HF download final state=${final?.state} bytes=${final?.bytesDownloaded}/" +
                    "${final?.totalBytes} %=${final?.percent?.let { String.format("%.1f", it) }} " +
                    "err=${final?.error ?: "-"}",
            )

            // Independent verification: hash the file as it sits on disk.
            val onDisk = File(modelsDir, chosen.substringAfterLast('/'))
            val actual = if (onDisk.isFile) client.sha256File(onDisk) else "-"
            Log.i(
                TAG,
                "HF onDisk exists=${onDisk.isFile} name=${onDisk.name} len=${onDisk.length()} " +
                    "sha256=$actual sizeMatches=${onDisk.length() == final?.totalBytes}",
            )
            store.list().forEach { model ->
                Log.i(
                    TAG,
                    "HF local name=${model.name} size=${model.sizeBytes} quant=${model.quant} " +
                        "format=${model.format} lastUsed=${model.lastUsedAgo} path=${model.path}",
                )
            }
        } finally {
            client.close()
            Log.i(TAG, "HF done in ${SystemClock.elapsedRealtime() - started} ms ${memLine()}")
        }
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
            "anon=${pick("RssAnon")} kB file=${pick("RssFile")} kB " +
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
        const val ACTION_SMOKE_HF = "com.universalllm.app.SMOKE_HF"
        const val ACTION_SMOKE_ENGINE = "com.universalllm.app.SMOKE_ENGINE"
        const val ACTION_SMOKE_EJECT = "com.universalllm.app.SMOKE_EJECT"
const val ACTION_SMOKE_INSPECT = "com.universalllm.app.SMOKE_INSPECT"
const val ACTION_SMOKE_COMPRESS_LATENCY = "com.universalllm.app.SMOKE_COMPRESS_LATENCY"

/** GGML type ids -> names for the debug inspect dump (only the ones common in GGUFs). */
private val GgmlTypeNames = mapOf(
    0 to "F32", 1 to "F16", 2 to "Q4_0", 3 to "Q4_1", 6 to "Q5_0", 7 to "Q5_1", 8 to "Q8_0",
    10 to "Q2_K", 11 to "Q3_K", 12 to "Q4_K", 13 to "Q5_K", 14 to "Q6_K",
    16 to "IQ2_XXS", 17 to "IQ2_XS", 18 to "IQ3_XXS", 19 to "IQ1_S", 20 to "IQ4_NL",
    21 to "IQ3_S", 22 to "IQ2_S", 23 to "IQ4_XS", 29 to "IQ1_M", 30 to "BF16", 34 to "MXFP4",
)
        const val ACTION_SMOKE_TELEMETRY = "com.universalllm.app.SMOKE_TELEMETRY"
const val ACTION_SMOKE_CANCEL_TEST = "com.universalllm.app.SMOKE_CANCEL_TEST"
const val ACTION_SMOKE_SESSION = "com.universalllm.app.SMOKE_SESSION"
    }
}
