package com.universalllm.app.engine

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import com.universalllm.app.engine.contract.ChatMessage
import com.universalllm.app.engine.contract.DownloadProgress
import com.universalllm.app.engine.contract.EjectResult
import com.universalllm.app.engine.contract.Engine
import com.universalllm.app.engine.contract.GenerationStats
import com.universalllm.app.engine.contract.LoadConfig
import com.universalllm.app.engine.contract.LoadState
import com.universalllm.app.engine.contract.LocalModel
import com.universalllm.app.engine.contract.ModelDefaults
import com.universalllm.app.engine.contract.ModelDetail
import com.universalllm.app.engine.contract.ModelSummary
import com.universalllm.app.engine.contract.SamplerParams
import com.universalllm.app.engine.contract.TelemetrySnapshot
import com.universalllm.app.engine.contract.TokenEvent
import com.universalllm.app.engine.download.ModelDownloader
import com.universalllm.app.engine.gguf.GgufInspector
import com.universalllm.app.engine.hf.DiskPeekCache
import com.universalllm.app.engine.hf.HfClient
import com.universalllm.app.engine.hf.RemoteModels
import com.universalllm.app.engine.planner.Guardrail
import com.universalllm.app.engine.planner.GuardrailPreset
import com.universalllm.app.engine.planner.KvType
import com.universalllm.app.engine.reasoning.ReasoningCapability
import com.universalllm.app.engine.reasoning.ReasoningCapabilityDetector
import com.universalllm.app.engine.planner.Planner
import com.universalllm.app.engine.profiler.CpuInfo
import com.universalllm.app.engine.profiler.DeviceProfile
import com.universalllm.app.engine.profiler.Profiler
import com.universalllm.app.engine.store.LocalModelStore
import com.universalllm.app.engine.telemetry.TelemetrySampler
import com.universalllm.app.engine.util.DefaultsCodec
import com.universalllm.app.service.InferenceService
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.trySendBlocking
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.onCompletion
import kotlinx.coroutines.flow.onStart
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * The engine-track implementation of §12B. `FakeEngine` -> `RealEngine` is the one-line swap.
 *
 * Responsibilities split cleanly: this class owns *policy* (planner-gated loads, default
 * resolution, event mapping and service lifetime), while the heavy lifting stays in the M1-M4
 * components (native engine, planner, profiler, HF client, downloader, store).
 *
 * All entry points return flows and never throw to the UI: failures become `LoadState.Failed`,
 * `TokenEvent.Error` or `DownloadProgress(state = Failed)`.
 */
class RealEngine(
    private val context: Context,
    private val externalModelsDir: File? = null,
) : Engine, AutoCloseable {

    private val appContext = context.applicationContext
    private val modelsDir = File(appContext.filesDir, MODELS_DIR).apply { mkdirs() }
    private val store = LocalModelStore(modelsDir)
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    private val prefs = appContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
    private val defaultsState = MutableStateFlow(loadDefaults())

    private val localModels = MutableStateFlow<List<LocalModel>>(emptyList())

    private val peekCache by lazy { DiskPeekCache(File(appContext.cacheDir, "peek-cache.json")) }
    private val benchCache = File(appContext.cacheDir, "profile-bench.json")

    @Volatile private var client: HfClient? = null
    @Volatile private var clientToken: String? = null

    @Volatile private var tokensGenerated: Long = 0L

    // ---- Explore ---------------------------------------------------------------------------

    override fun searchModels(query: String): Flow<List<ModelSummary>> = flow {
        emit(remote().search(query))
    }.flowOn(Dispatchers.IO)

    override fun modelDetail(repoId: String): Flow<ModelDetail> = flow {
        emit(remote().detail(repoId))
    }.flowOn(Dispatchers.IO)

    override fun downloadModel(repoId: String, file: String): Flow<DownloadProgress> =
        ModelDownloader(client(), store).download(repoId, file)
            .onCompletion { refreshLocalAsync() }

    // ---- Library ---------------------------------------------------------------------------

    override fun listLocalModels(): Flow<List<LocalModel>> =
        localModels.onStart { refreshLocalNow() }.flowOn(Dispatchers.IO)

    override fun deleteModel(path: String) {
        store.delete(path)
        refreshLocalAsync()
    }

    // ---- Loaded Instances ------------------------------------------------------------------

    override fun loadModel(path: String, config: LoadConfig): Flow<LoadState> = flow {
        emit(LoadState.Loading(path))
        val result = withContext(Dispatchers.IO) { loadBlocking(path, config) }
        emit(result)
    }

    private fun loadBlocking(path: String, config: LoadConfig): LoadState {
        return try {
            val file = File(path)
            if (!file.isFile || !file.canRead()) {
                return LoadState.Failed("Cannot read $path")
            }
            val defaults = defaultsState.value
            val guardrail = guardrailOf(config.guardrail.ifBlank { defaults.guardrail })
            val kvType = DefaultsCodec.kvTypeOrNull(
                config.kvType.ifBlank { defaults.kvType },
            ) ?: KvType.Q8_0
            val info = GgufInspector.withShards(GgufInspector.inspectFile(path), file)
            val device = Profiler.profile(modelsDir.absolutePath, benchCache, force = false)
            val plan = Planner.plan(
                info = info,
                device = device,
                guardrail = guardrail,
                kvType = kvType,
                minCtx = defaults.minAutoFitCtx.coerceIn(512, 32_768),
                ubatch = LOAD_UBATCH,
            )
            if (!plan.canLoad) {
                return LoadState.Failed(plan.userLabel, plan.explanation)
            }
            // Streamed tier needs explicit consent. Return before touching native state so
            // a cancel keeps the previous model exactly as it was.
            if (plan.requiresConfirmation && !config.allowStreamed) {
                return LoadState.NeedsConfirmation(
                    path = path,
                    label = plan.userLabel,
                    speedClass = plan.speedClass,
                    streamedMarginBytes = plan.streamedMarginBytes,
                    explanation = plan.explanation,
                )
            }
            val requested = config.nCtx
            if (requested != null && requested > plan.autoFitCtx) {
                return LoadState.Failed(
                    "Requested context $requested exceeds the ${plan.autoFitCtx}-token AutoFit limit",
                    plan.explanation,
                )
            }
            val ctx = (requested ?: plan.autoFitCtx).coerceIn(512, plan.autoFitCtx)
            val threads = (config.nThreads
                ?: defaults.threads.takeIf { it > 0 }
                ?: CpuInfo.read(cap = 4).performanceCores)
                .coerceIn(1, 16)

            // Native load frees the previous engine first, so any failure after this point
            // means nothing is loaded; keep the holder honest even on failure.
            LoadedModel.clear()
            val loaded = NativeEngine.load(
                path,
                NativeEngine.Config(
                    nCtx = ctx,
                    nBatch = LOAD_UBATCH,
                    nThreads = threads,
                    nThreadsBatch = threads,
                    kvType = kvType.wireName,
                ),
            )
            cachedReasoning = null
            LoadedModel.path = path
            LoadedModel.bytes = file.length()
            LoadedModel.ctx = loaded.ctx
            tokensGenerated = 0L
            store.recordUse(path)
            InferenceService.start(appContext)
            LoadState.Loaded(
                path = path,
                ctx = loaded.ctx,
                nBatch = loaded.nBatch,
                nThreads = loaded.nThreads,
                loadMs = loaded.loadMs,
                kvFallback = loaded.kvFallback,
                badge = plan.badge,
                explanation = plan.explanation,
            )
        } catch (t: Throwable) {
            LoadState.Failed(t.message ?: t.javaClass.simpleName)
        }
    }

    @Volatile private var cachedReasoning: ReasoningCapability? = null

    override fun reasoningCapability(): ReasoningCapability? {
        if (LoadedModel.path == null) return null
        cachedReasoning?.let { return it }
        val capability = ReasoningCapabilityDetector.detect(NativeEngine.chatTemplate())
        cachedReasoning = capability
        return capability
    }

    override fun eject(): Flow<EjectResult> = flow {
        val result = NativeEngine.eject()
        LoadedModel.clear()
        cachedReasoning = null
        tokensGenerated = 0L
        InferenceService.stop(appContext)
        emit(EjectResult(result.wasLoaded, result.ms))
    }.flowOn(Dispatchers.IO)

    // ---- Chat ------------------------------------------------------------------------------

    override fun generate(messages: List<ChatMessage>, params: SamplerParams): Flow<TokenEvent> =
        channelFlow {
            if (LoadedModel.path == null) {
                trySend(TokenEvent.Error("No model is loaded"))
                return@channelFlow
            }
            if (messages.none { it.role.equals("user", true) }) {
                trySend(TokenEvent.Error("At least one user message is required"))
                return@channelFlow
            }
            val originalMessages = messages.map { NativeEngine.Message(it.role, it.content) }
            val nCtx = LoadedModel.ctx.takeIf { it > 1 } ?: 4096
            val outputReserve = params.maxTokens
                .coerceIn(1, 32_768)
                .coerceAtMost((nCtx - 1).coerceAtLeast(1))
            val nativeParams = NativeEngine.Params(
                maxTokens = outputReserve,
                temperature = params.temperature.coerceIn(0.0f, 2.0f),
                topK = params.topK.coerceIn(1, 200),
                topP = params.topP.coerceIn(0.01f, 1.0f),
                minP = params.minP.coerceIn(0.0f, 1.0f),
                repeatPenalty = params.repeatPenalty.coerceIn(0.5f, 2.0f),
                seed = params.seed,
                reasoningEffort = params.reasoningEffort,
            )

            val compressionCancelled = java.util.concurrent.atomic.AtomicBoolean(false)
            val summarizeContext: suspend (String, Int) -> String = { content, maxTokens ->
                try {
                    val summary = StringBuilder()
                    val stats = NativeEngine.generate(
                        listOf(
                            NativeEngine.Message("system", CONTEXT_SUMMARY_SYSTEM_PROMPT),
                            NativeEngine.Message("user", content),
                        ),
                        NativeEngine.Params(
                            maxTokens = maxTokens.coerceIn(1, (nCtx - 1).coerceAtLeast(1)),
                            temperature = 0.0f,
                            topK = 1,
                            topP = 1.0f,
                            minP = 0.0f,
                            repeatPenalty = 1.0f,
                            seed = 1,
                        ),
                    ) { piece -> summary.append(piece) }
                    if (stats.cancelled) { compressionCancelled.set(true); "" } else summary.toString()
                } catch (cancelled: CancellationException) { throw cancelled }
                catch (_: Throwable) { "" } // Native trim-to-fit remains the backstop.
            }
            val compressor = ContextCompressor(
                nCtx = nCtx,
                countTokens = { value ->
                    NativeEngine.countPromptTokens(value).also { count ->
                        check(count >= 0) { "Could not count context tokens" }
                    }
                },
                summarize = summarizeContext,
            )

            try {
                // Model-independent automatic compaction happens before native llama.cpp receives
                // anything. Native trimToFit is still a backstop; it alone would drop old turns.
                val nativeMessages = withContext(Dispatchers.Default) {
                    compressor.compress(originalMessages, outputReserve)
                }
                if (compressionCancelled.get()) {
                    trySend(cancelledDone())
                    return@channelFlow
                }
                val tokensBefore = tokensGenerated
                var pieces = 0L
                var sinkStalled = false
                val stats = withContext(Dispatchers.Default) {
                    NativeEngine.generate(nativeMessages, nativeParams) { piece ->
                        // Count live so the Task Manager gauge moves during the answer, then
                        // reconcile with the engine's own token count below.
                        pieces++
                        tokensGenerated = tokensBefore + pieces
                        // trySendBlocking keeps per-token ordering even if the collector is on
                        // another dispatcher. If the collector is gone or stalled past the
                        // timeout, do not drop tokens silently: stop the engine, and never let
                        // the failure escape into JNI as an ambiguous cancel.
                        val delivered = try {
                            trySendBlocking(TokenEvent.Token(piece)).isSuccess
                        } catch (_: Throwable) {
                            false
                        }
                        if (!delivered && !sinkStalled) {
                            sinkStalled = true
                            cancelGeneration()
                        }
                    }
                }
                tokensGenerated = tokensBefore + stats.generatedTokens
                if (sinkStalled) {
                    trySend(TokenEvent.Error("Token stream was not consumed; generation stopped"))
                    return@channelFlow
                }
                trySend(
                    TokenEvent.Done(
                        GenerationStats(
                            promptTokens = stats.promptTokens,
                            generatedTokens = stats.generatedTokens,
                            prefillMs = stats.prefillMs,
                            decodeMs = stats.decodeMs,
                            tokPerSec = stats.tokPerSec,
                            cancelled = stats.cancelled,
                            hitOutputLimit = stats.hitOutputLimit,
                        ),
                    ),
                )
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (t: Throwable) {
                trySend(TokenEvent.Error(t.message ?: t.javaClass.simpleName))
            }
        }

    override fun cancelGeneration() {
        NativeEngine.cancel()
    }

    // ---- Task Manager ----------------------------------------------------------------------

    override fun telemetry(): Flow<TelemetrySnapshot> = flow {
        val sampler = TelemetrySampler()
        sampler.sample(tokensGenerated, LoadedModel.bytes) // prime the deltas
        var previousTs = 0L
        var previousMajflt = 0L
        while (true) {
            val startedAt = SystemClock.elapsedRealtime()
            val snapshot = sampler.sample(tokensGenerated, LoadedModel.bytes)
            if (snapshot != null) {
                emit(toContract(snapshot, previousTs, previousMajflt))
                previousTs = snapshot.tsMs
                previousMajflt = snapshot.majfltTotal
            }
            // /proc reads take tens of ms; sleep only the remainder so the Task Manager
            // actually updates at ~500 ms instead of 560-610 ms.
            val spent = SystemClock.elapsedRealtime() - startedAt
            delay((TelemetrySampler.SAMPLE_INTERVAL_MS - spent).coerceAtLeast(0L))
        }
    }.flowOn(Dispatchers.IO)

    private fun toContract(
        snapshot: com.universalllm.app.engine.telemetry.TelemetrySnapshot,
        previousTs: Long,
        previousMajflt: Long,
    ): TelemetrySnapshot {
        val anonMiB = snapshot.rssAnonBytes / MIB
        val fileMiB = snapshot.rssFileBytes / MIB
        val totalMiB = snapshot.memTotalBytes / MIB
        val freeMiB = snapshot.memAvailableBytes / MIB
        // UMA (Step 0 #6): GPU-pinned bytes live outside RssAnon but in the same RAM.
        val modelMiB = if (LoadedModel.path != null) {
            anonMiB + (LoadedModel.pinnedGpuBytes.coerceAtLeast(0L) / MIB)
        } else {
            0L
        }
        val osMiB = (totalMiB - freeMiB - modelMiB).coerceAtLeast(0L)
        val seconds = if (previousTs > 0L) (snapshot.tsMs - previousTs) / 1000.0 else 0.0
        val majfltPerSec = if (seconds > 0.0) {
            ((snapshot.majfltTotal - previousMajflt).coerceAtLeast(0L) / seconds).toFloat()
        } else {
            0f
        }
        return TelemetrySnapshot(
            cpuName = cpuName(),
            cpuTempC = cpuTemperatureC(),
            thermalStatus = thermalStatus(),
            memTotalMb = totalMiB,
            memUsedByOsMb = osMiB,
            memUsedByModelMb = modelMiB,
            memFreeMb = freeMiB,
            modelResidentMb = anonMiB,
            modelMappedMb = fileMiB,
            flashReadMBps = snapshot.readMBps.toFloat(),
            majorFaultsPerSec = majfltPerSec,
            processCpuPct = snapshot.cpuPercent.toFloat(),
            batteryTempC = batteryTemperatureC(),
            tokPerSec = snapshot.decodeTokPerSec.toFloat(),
        )
    }

    // ---- Defaults --------------------------------------------------------------------------

    override fun getDefaults(): Flow<ModelDefaults> = defaultsState.asStateFlow()

    override fun setDefaults(defaults: ModelDefaults) {
        val encoded = DefaultsCodec.encode(defaults)
        prefs.edit().putString(KEY_DEFAULTS, encoded).apply()
        // Re-decode so the value the engine uses is exactly the sanitised, persisted one.
        defaultsState.value = DefaultsCodec.decode(encoded)
        // A token change must rebuild the HTTP client.
        if (defaultsState.value.hfToken != clientToken) closeClient()
    }

    // ---- helpers ---------------------------------------------------------------------------

    private fun loadDefaults(): ModelDefaults =
        DefaultsCodec.decode(prefs.getString(KEY_DEFAULTS, null) ?: "")

    private fun guardrailOf(name: String): Guardrail {
        val preset = GuardrailPreset.entries.firstOrNull { it.name.equals(name, true) }
            ?: GuardrailPreset.default
        return Guardrail(preset)
    }

    private fun device(): DeviceProfile =
        Profiler.profile(modelsDir.absolutePath, benchCache, force = false)

    private fun remote(): RemoteModels = RemoteModels(
        client = client(),
        device = { device() },
        guardrail = { guardrailOf(defaultsState.value.guardrail) },
        kvType = DefaultsCodec.kvTypeOrNull(defaultsState.value.kvType) ?: KvType.Q8_0,
        peekCache = peekCache,
    )

    @Synchronized
    private fun client(): HfClient {
        val token = defaultsState.value.hfToken
        val current = client
        if (current != null && token == clientToken) return current
        current?.close()
        val fresh = HfClient(token = token.ifBlank { null })
        client = fresh
        clientToken = token
        return fresh
    }

    @Synchronized
    private fun closeClient() {
        client?.close()
        client = null
        clientToken = null
    }

    private fun refreshLocalNow() {
        localModels.value = store.list()
    }

    private fun refreshLocalAsync() {
        scope.launch { refreshLocalNow() }
    }

    /** Tab 4/5 helper: the folder the Library tab shows. */
    fun modelsDirectory(): File = modelsDir

    /** Optional external dir stays available for dev/import without changing download policy. */
    fun externalDirectory(): File? = externalModelsDir

    override fun close() {
        scope.cancel()
        closeClient()
    }

    private fun cpuName(): String = when {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && Build.SOC_MODEL.isNotBlank() ->
            Build.SOC_MODEL
        Build.HARDWARE.isNotBlank() -> Build.HARDWARE
        else -> "Unknown"
    }

    /** First readable CPU/SOC thermal zone, in degrees C. 0 when the ROM hides them. */
    private fun cpuTemperatureC(): Float {
        val zones = File("/sys/class/thermal").listFiles() ?: return 0f
        for (zone in zones.sortedBy { it.name }) {
            val type = runCatching { File(zone, "type").readText().trim().lowercase() }
                .getOrDefault("")
            if (type.isEmpty()) continue
            if (!(type.contains("cpu") || type.contains("soc") || type.contains("apc") ||
                    type.contains("big") || type.contains("cluster"))
            ) {
                continue
            }
            val raw = runCatching { File(zone, "temp").readText().trim().toFloat() }
                .getOrNull() ?: continue
            return if (raw > 1000f) raw / 1000f else raw
        }
        return 0f
    }

    private fun batteryTemperatureC(): Float {
        val intent = try {
            appContext.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        } catch (_: Exception) {
            null
        } ?: return 0f
        val tenths = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1)
        return if (tenths > 0) tenths / 10f else 0f
    }

    private fun thermalStatus(): String {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return "Unknown"
        val power = appContext.getSystemService(Context.POWER_SERVICE) as? PowerManager
            ?: return "Unknown"
        return when (power.currentThermalStatus) {
            PowerManager.THERMAL_STATUS_NONE -> "None"
            PowerManager.THERMAL_STATUS_LIGHT -> "Light"
            PowerManager.THERMAL_STATUS_MODERATE -> "Moderate"
            PowerManager.THERMAL_STATUS_SEVERE -> "Severe"
            PowerManager.THERMAL_STATUS_CRITICAL -> "Critical"
            PowerManager.THERMAL_STATUS_EMERGENCY -> "Emergency"
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "Shutdown"
            else -> "Unknown"
        }
    }

    private fun cancelledDone(): TokenEvent.Done = TokenEvent.Done(
        GenerationStats(
            promptTokens = 0,
            generatedTokens = 0,
            prefillMs = 0.0,
            decodeMs = 0.0,
            tokPerSec = 0.0,
            cancelled = true,
        ),
    )

    private companion object {
        const val MODELS_DIR = "models"
        const val PREFS = "ullm-engine"
        const val KEY_DEFAULTS = "defaults"
        const val LOAD_UBATCH = 256
        val CONTEXT_SUMMARY_SYSTEM_PROMPT = """
You are a context compressor. Summarize earlier conversation or document chunks for a model that must answer the user's latest request.
Preserve facts, names, numbers, constraints, user preferences, decisions, corrections, unresolved tasks, and relevant tool/results details.
Drop repetition and filler. Do not answer the latest request; output only a faithful concise summary. Mark uncertainty instead of inventing.
""".trimIndent()
        val MIB = 1024L * 1024L
    }
}
