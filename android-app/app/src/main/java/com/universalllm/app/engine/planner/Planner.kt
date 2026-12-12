package com.universalllm.app.engine.planner

import com.universalllm.app.engine.Json
import com.universalllm.app.engine.gguf.Classifier
import com.universalllm.app.engine.gguf.GgufInfo
import com.universalllm.app.engine.gguf.ModelClass
import com.universalllm.app.engine.gguf.TensorClass
import com.universalllm.app.engine.profiler.DeviceProfileLike

/** Which KV cache datatype a plan assumes. Mirrors the engine's `kvType` strings. */
enum class KvType(val wireName: String, val factor: Double) {
    /** 34 bytes per 32 values = 1.0625 B/value = 0.53125 × f16. */
    Q8_0("q8_0", 0.53125),

    /** 18 bytes per 32 values = 0.5625 B/value = 0.28125 × f16. */
    Q4_0("q4_0", 0.28125),

    F16("f16", 1.0),
    ;

    /** Bytes actually stored per element, including block scales. */
    val bytesPerElement: Double get() = 2.0 * factor
}

/**
 * Internal badge (§6.4). The user never sees this string; see [Plan.userLabel].
 */
enum class FitBadge { FullRamFit, PartialOffload, HeavyOffload, LoadsButStreams, TooLarge }

/** Where a number came from. The UI must show "measured" or "assumed" next to estimates. */
enum class Provenance { Measured, Estimated }

/**
 * The planner's answer for one GGUF on one device (BUILD_SPEC §6.4, §7 `plan`).
 *
 * All sizes are bytes. [explanation] is the "why not bigger" sentence the detail panel shows.
 */
data class Plan(
    val modelClass: ModelClass,
    val badge: FitBadge,
    val userLabel: String,
    val splitText: String,

    val guardrail: GuardrailPreset,
    val budgetBytes: Long,
    val memAvailableBytes: Long,

    val fileBytes: Long,
    val weightsBytes: Long,
    /** Non-streaming weights: embeddings, output, norms, attention, routers. */
    val fixedBytes: Long,
    /** Dense FFN weights — the part that streams when RAM runs out. */
    val layerBytes: Long,
    val hotBytes: Long,

    val kvType: KvType,
    val kvPerTokenBytes: Double,
    val kvBytes: Long,
    val overheadBytes: Long,
    val overheadProvenance: Provenance,
    val computeBufferBytes: Long,
    val appOverheadBytes: Long,

    val autoFitCtx: Int,
    val minCtx: Int,
    val ctxTrain: Int,
    val slidingWindow: Int?,

    val minWorkingBytes: Long,
    val streamedBytesPerToken: Double,
    val activeBytesPerToken: Double,
    val estTokPerSec: Double,
    val estTokPerSecProvenance: Provenance,
    val flashMBps: Double,
    val ramMBps: Double,

    val residentFraction: Double,
    val canLoad: Boolean,
    val explanation: String,
    val warnings: List<String>,

    /** Streamed tier: working set fits MemAvailable with the watchdog floor as margin. */
    val streamedFit: Boolean = false,
    /** MemAvailable minus the streamed working set (before the floor). */
    val streamedMarginBytes: Long = 0,
    /** e.g. "slow (1-2 tok/s)"; empty when the model is resident. */
    val speedClass: String = "",
    /** The UI must ask before loading a streamed model. */
    val requiresConfirmation: Boolean = false,
) {
    val fitsFully: Boolean get() = badge == FitBadge.FullRamFit
    val isExperiment: Boolean get() = badge == FitBadge.LoadsButStreams
    val blocked: Boolean get() = !canLoad

    /**
     * §7 `plan` wire format. Every field the Explore screen and the detail panel need, plus the
     * intermediate parts so a wrong verdict can be explained rather than just displayed.
     */
    fun toJson(): String = Json.obj(
        "v" to 1,
        "ok" to true,
        "modelClass" to modelClass.name,
        "badge" to badge.name,
        "userLabel" to userLabel,
        "splitText" to splitText,
        "explanation" to explanation,
        "warnings" to warnings,
        "canLoad" to canLoad,
        "fitsFully" to fitsFully,
        "isExperiment" to isExperiment,
        "guardrail" to guardrail.name,
        "budgetBytes" to budgetBytes,
        "memAvailableBytes" to memAvailableBytes,
        "fileBytes" to fileBytes,
        "weightsBytes" to weightsBytes,
        "fixedBytes" to fixedBytes,
        "layerBytes" to layerBytes,
        "hotBytes" to hotBytes,
        "kvType" to kvType.wireName,
        "kvPerTokenBytes" to kvPerTokenBytes,
        "kvBytes" to kvBytes,
        "overheadBytes" to overheadBytes,
        "overheadProvenance" to overheadProvenance.name,
        "computeBufferBytes" to computeBufferBytes,
        "appOverheadBytes" to appOverheadBytes,
        "autoFitCtx" to autoFitCtx,
        "minCtx" to minCtx,
        "ctxTrain" to ctxTrain,
        "slidingWindow" to slidingWindow,
        "minWorkingBytes" to minWorkingBytes,
        "streamedBytesPerToken" to streamedBytesPerToken,
        "activeBytesPerToken" to activeBytesPerToken,
        "estTokPerSec" to estTokPerSec,
        "estTokPerSecProvenance" to estTokPerSecProvenance.name,
        "flashMBps" to flashMBps,
        "ramMBps" to ramMBps,
        "residentFraction" to residentFraction,
        "streamedFit" to streamedFit,
        "streamedMarginBytes" to streamedMarginBytes,
        "speedClass" to speedClass,
        "requiresConfirmation" to requiresConfirmation,
    )
}

/**
 * Planner math (BUILD_SPEC §6.4). Pure: takes a [GgufInfo] and a [DeviceProfileLike] and returns
 * a [Plan]. No Android APIs, so every rule is unit tested on the host.
 *
 * The accounting model, which is what keeps the numbers honest:
 *
 *  * **fixed** — embeddings, output, norms, attention and routers. Always resident; they are
 *    touched by every token and are small relative to the FFN stack.
 *  * **stream** — dense FFN weights. Resident while the budget allows; the overflow is what
 *    [`streamedBytesPerToken`] measures.
 *  * **experts** — routed MoE tensors. Only the active ones are touched per token; the rest are
 *    a cache decided by the same budget.
 *
 * `hot_bytes` is *fixed plus the top two stream blocks*, matching the spec's intent that a
 * partially-offloaded model keeps a warm working set. `layerBytes` is the whole stream, so
 * `hotBytes` and `layerBytes` never overlap.
 */
object Planner {

    const val MIN_CTX = 512
    const val MAX_CTX_CAP = 32768
    const val CTX_STEP = 256

    /** App-side overhead the spec calls "~200 MB". */
    const val APP_OVERHEAD_BYTES = 200L * 1024 * 1024

    /**
     * The resident-fraction cliff: above this share of MemAvailable a model is an experiment,
     * not a supported tier (§6.4, measured on the test phone).
     */
    const val RESIDENT_CAP_FRACTION = 0.60

    /** Margin the streamed tier must leave free: the InferenceService watchdog floor. */
    const val STREAMED_FLOOR_BYTES = 320L * 1024 * 1024

    /** §6.4 floor. A floor, not a usability gate — see the resident-fraction rule. */
    const val MIN_TOK_PER_SEC = 0.2

    /** At or above this, partial offload is tolerable. */
    const val PARTIAL_TOK_PER_SEC = 2.0

    /** Free storage that must remain after a download. */
    const val STORAGE_HEADROOM_BYTES = 3L * 1024 * 1024 * 1024

    /**
     * Compute-buffer estimate (BUILD_SPEC §6.4).
     *
     * Calibrated against a real load log, not guessed:
     *
     *     llama_context: CPU compute buffer size is 154.7598 MiB   (0.5B, ubatch 256)
     *
     * Decomposed with the same terms below:
     *
     *     vocab 151,936 × ubatch 256 × 4 B            = 155.58 MB = 148.37 MiB   (f32 logits)
     *   + (n_embd 896 + n_ff 4,864) × 256 × 4 × 1.14  =   6.72 MB =   6.41 MiB
     *                                                 = 154.76 MiB  (measured: 154.7598)
     *
     * The logits term dominates and is why a 7B model's buffer is *not* 5× larger: the
     * vocabulary, not the FFN width, sets the scale. [ACTIVATION_UBATCH_FACTOR] is the small
     * per-layer activation term, back-solved from that one measurement (1.136, rounded to 1.14).
     * The spec's "317 MiB at ubatch 512" is consistent with the same formula (309.6 MiB here,
     * −2 %); see HANDOFF §M3 for both numbers. Still [Provenance.Estimated] for other models.
     */
    const val ACTIVATION_UBATCH_FACTOR = 1.14

    /** Default ubatch used for the estimate; matches the engine's `n_ubatch` cap. */
    const val DEFAULT_UBATCH = 512

    // ---- sizing pieces ----------------------------------------------------------------------

    /**
     * Compute buffer estimate from the logits buffer plus the widest activation.
     *
     * Returns 0 when the GGUF does not say how wide the model is, which the caller treats as
     * "cannot estimate" rather than "free".
     */
    fun computeBufferBytes(info: GgufInfo, ubatch: Int = DEFAULT_UBATCH): Long {
        val nEmbd = info.embeddingLength?.toLong() ?: return 0L
        val vocab = info.vocabSize() ?: return 0L
        val nFfn = estimateFfnWidth(info) ?: (nEmbd * 4)

        // f32 logits for a whole ubatch, plus the widest activation in both directions.
        // ACTIVATION_UBATCH_FACTOR is fractional (1.14), so the product is done in Double and
        // rounded once; multiplying a Long by `factor.toLong()` would truncate it to 1.
        val logits = vocab * ubatch * 4L
        val activation = kotlin.math.round((nEmbd + nFfn) * ubatch * 4.0 * ACTIVATION_UBATCH_FACTOR).toLong()
        return logits + activation
    }

    /**
     * Feed-forward width from a dense `ffn_*` tensor of block 0.
     *
     * Routed experts are skipped: `ffn_*_exps` has an extra expert dimension and would make the
     * estimate several times too large for a MoE model.
     */
    private fun estimateFfnWidth(info: GgufInfo): Long? {
        val candidates = info.tensors.filter { tensor ->
            tensor.name.startsWith("blk.0.") &&
                tensor.name.contains(".ffn_") &&
                !tensor.name.contains("_exps") &&
                Classifier.classifyTensor(tensor.name) == TensorClass.LayerStream
        }
        return candidates.maxOfOrNull { tensor -> tensor.dims.getOrNull(1) ?: 0L }?.takeIf { it > 0 }
    }

    /** `head_count_kv` with the llama.cpp MHA default: fall back to `head_count`. */
    fun headsKvForLayer(info: GgufInfo, layer: Int): Int? =
        info.headCountKvForLayer(layer)?.takeIf { it > 0 }
            ?: info.headCount?.takeIf { it > 0 }

    /**
     * KV bytes per token, summed over layers.
     *
     * Note on sliding windows: the spec says to cap windowed layers at `window` tokens.
     * llama.cpp allocates a *uniform* KV cache sized by `n_ctx` for every layer — the on-device
     * slope in HANDOFF §M3 confirms it — so capping here would under-reserve RAM and the model
     * would OOM. The window is reported in [Plan.slidingWindow] but does not shrink the estimate.
     */
    fun kvPerTokenBytes(info: GgufInfo, kvType: KvType): Double? {
        val layers = info.blockCount?.takeIf { it > 0 } ?: return null
        val keyLen = info.effectiveKeyLength()?.takeIf { it > 0 } ?: return null
        val valueLen = info.effectiveValueLength()?.takeIf { it > 0 } ?: keyLen
        val bytesPerElement = kvType.bytesPerElement

        var sum = 0.0
        for (layer in 0 until layers) {
            val heads = headsKvForLayer(info, layer) ?: return null
            sum += heads.toDouble() * (keyLen + valueLen) * bytesPerElement
        }
        return sum
    }

    fun kvBytes(info: GgufInfo, kvType: KvType, ctx: Int): Long {
        val perToken = kvPerTokenBytes(info, kvType) ?: return 0L
        return (perToken * ctx).toLong()
    }

    /** Sizes the plan is built from. Split out so the tests can assert the parts. */
    data class Weights(
        val fixedBytes: Long,
        val streamBytes: Long,
        /** Stream bytes per block index, so the hot set can be the two largest blocks. */
        val streamByBlock: Map<Int, Long>,
        val expertBytes: Long,
        val lookupBytes: Long,
        val totalBytes: Long,
    )

    fun weights(info: GgufInfo): Weights {
        val byClass = Classifier.bytesByClass(info)
        val fixed = byClass[TensorClass.Hot] ?: 0L
        val experts = byClass[TensorClass.ExpertCold] ?: 0L
        val lookup = byClass[TensorClass.LookupCold] ?: 0L

        val streamByBlock = LinkedHashMap<Int, Long>()
        var streamTotal = 0L
        for (tensor in info.tensors) {
            if (Classifier.classifyTensor(tensor.name) != TensorClass.LayerStream) continue
            streamTotal += tensor.size
            val index = blockIndexOf(tensor.name) ?: continue
            streamByBlock[index] = (streamByBlock[index] ?: 0L) + tensor.size
        }

        val total = fixed + streamTotal + experts + lookup
        return Weights(fixed, streamTotal, streamByBlock, experts, lookup, total)
    }

    private fun blockIndexOf(name: String): Int? {
        if (!name.startsWith("blk.")) return null
        val dot = name.indexOf('.', 4)
        if (dot <= 4) return null
        return name.substring(4, dot).toIntOrNull()
    }

    /** §6.4 `hot_bytes` by model class. */
    fun hotBytes(
        info: GgufInfo,
        weights: Weights = weights(info),
        modelClass: ModelClass = Classifier.classifyModel(info),
    ): Long = when (modelClass) {
        // Embeddings + output + norms + attention, plus the two largest dense FFN blocks.
        ModelClass.Dense ->
            weights.fixedBytes + weights.streamByBlock.values.sortedDescending().take(2).sum()

        // All Hot tensors plus one layer's worth of active experts.
        ModelClass.SparseMoE -> {
            val total = (info.expertCount ?: 1).coerceAtLeast(1).toLong()
            val active = (info.expertUsedCount ?: total).toLong().coerceIn(1L, total)
            weights.fixedBytes + (weights.expertBytes / total) * active
        }

        // Everything except the cold lookup tables.
        ModelClass.Lookup -> weights.totalBytes - weights.lookupBytes
    }

    // ---- main entry point -------------------------------------------------------------------

    fun plan(
        info: GgufInfo,
        device: DeviceProfileLike,
        guardrail: Guardrail = Guardrail.balanced,
        kvType: KvType = KvType.Q8_0,
        minCtx: Int = MIN_CTX,
        ubatch: Int = DEFAULT_UBATCH,
        downloading: Boolean = false,
    ): Plan {
        val warnings = ArrayList<String>(4)
        val modelClass = Classifier.classifyModel(info)
        val w = weights(info)

        val fileBytes = info.totalModelBytes.coerceAtLeast(info.fileSize)
        val budget = guardrail.budgetBytes(device.memAvailableBytes)
        val ctxTrain = (info.contextLength ?: 4096).coerceAtLeast(MIN_CTX)
        val ctxCeiling = minOf(MAX_CTX_CAP, ctxTrain)
        val effectiveMinCtx = minCtx.coerceIn(MIN_CTX, ctxCeiling)

        val computeBuffer = computeBufferBytes(info, ubatch)
        val overhead = computeBuffer + APP_OVERHEAD_BYTES
        // The compute buffer is a formula estimate, not a device measurement; it stays
        // `Estimated` until a load log is fed back into the planner. (The old expression was
        // `if (computeBuffer > 0) Estimated else Estimated`, which could never be Measured.)
        val overheadProvenance = Provenance.Estimated

        val kvPerToken = kvPerTokenBytes(info, kvType)
        if (kvPerToken == null) {
            warnings += "GGUF omits head_count_kv or the key length, so KV cost cannot be computed."
        }

        val hot = hotBytes(info, w, modelClass)
        val kvAtMin = kvPerToken?.let { (it * effectiveMinCtx).toLong() } ?: 0L
        // hot already contains the two largest stream blocks, so this is not double counting.
        val minWorking = hot + kvAtMin + overhead

        // ---- streamed tier (separate from resident fit) ----------------------------------
        // While streaming, only the pinned weights + KV + overhead must be resident; the
        // rest pages from flash. Judged against MemAvailable minus the watchdog floor, NOT
        // the guardrail budget (the guardrail governs resident models). Evaluated before
        // AutoFit because a streamed model may run at the minimum context even when the
        // resident budget has no room left.
        val streamedWorking = w.fixedBytes + kvAtMin + overhead
        val streamedFit = streamedWorking + STREAMED_FLOOR_BYTES <= device.memAvailableBytes
        val streamedMargin = device.memAvailableBytes - streamedWorking

        // ---- AutoFit (§6.4), rounded down to a multiple of 256 and clamped --------------------
        val autoFit = if (kvPerToken == null || kvPerToken <= 0.0) {
            effectiveMinCtx
        } else {
            val room = budget - hot - overhead
            val computed = if (room <= 0L) 0 else (room / kvPerToken).toInt()
            val clamped = clampCtx(computed, effectiveMinCtx, ctxCeiling)
            // Streamed tier: the minimum context is viable even if the resident budget is full.
            if (streamedFit && clamped < effectiveMinCtx) effectiveMinCtx else clamped
        }

        val ctxForBudget = if (autoFit >= effectiveMinCtx) autoFit else effectiveMinCtx
        val kvBytes = kvPerToken?.let { (it * ctxForBudget).toLong() } ?: 0L

        // ---- streaming / active bytes per token (§6.4) --------------------------------------
        val flashBps = device.flashSeqMBps * 1e6
        val ramBps = device.ramMBps * 1e6
        val usable = (budget - hot - kvBytes).coerceAtLeast(0L)

        val (streamed, active) = when {
            flashBps <= 0.0 || ramBps <= 0.0 -> 0.0 to 0.0
            modelClass == ModelClass.Lookup -> lookupTraffic(info, w)
            modelClass == ModelClass.SparseMoE -> moeTraffic(info, w, usable)
            else -> denseTraffic(w, usable)
        }

        val estTokPerSec = if (streamed <= 0.0 && active <= 0.0) {
            0.0
        } else {
            val seconds = streamed / flashBps + active / ramBps
            if (seconds > 0.0) 1.0 / seconds else 0.0
        }

        val residentOfAvailable = if (device.memAvailableBytes > 0) {
            fileBytes.toDouble() / device.memAvailableBytes
        } else {
            1.0
        }

        // ---- badge, ordered so an honest reason always wins ---------------------------------
        val storageTooSmall = downloading &&
            device.freeStorageBytes > 0 &&
            fileBytes > (device.freeStorageBytes - STORAGE_HEADROOM_BYTES)
        val archUnsupported = info.arch.isNullOrBlank()

        val tooLargeReason = when {
            archUnsupported -> {
                warnings += "The GGUF does not declare an architecture."
                "The GGUF does not declare an architecture."
            }

            storageTooSmall -> {
                val text = "Not enough free storage: the file plus 3 GB of headroom does not fit."
                warnings += text
                text
            }

            minWorking > budget && !streamedFit -> {
                val text = "Even the streamed working set (pinned ${gib(w.fixedBytes)} + KV ${gib(kvAtMin)} + " +
                    "overhead ${gib(overhead)} + ${gib(STREAMED_FLOOR_BYTES)} floor) exceeds the " +
                    "${gib(device.memAvailableBytes)} available RAM."
                warnings += text
                text
            }

            // The streamed tier does not gate on the speed estimate: "TooLarge only when
            // streamed fit also fails" (the estimate is also pessimistic for a model whose
            // pages are largely in page cache - Inkling measured 1.228 tok/s).
            estTokPerSec < MIN_TOK_PER_SEC && !streamedFit -> {
                val text = "Estimated ${rate(estTokPerSec)} tok/s is below the usable floor."
                warnings += text
                text
            }

            else -> null
        }

        val badge = when {
            tooLargeReason != null -> FitBadge.TooLarge
            // Genuinely resident in RAM: weights, KV and overhead all inside the budget, and
            // the file is under the §6.4 resident-fraction cliff.
            residentOfAvailable <= RESIDENT_CAP_FRACTION &&
                fileBytes + kvAtMin + overhead <= budget -> FitBadge.FullRamFit
            residentOfAvailable <= RESIDENT_CAP_FRACTION &&
                estTokPerSec >= PARTIAL_TOK_PER_SEC -> FitBadge.PartialOffload
            // Streamed tier: the working set fits MemAvailable with the floor margin, the
            // rest pages from flash. Requires confirmation; speed class below.
            else -> FitBadge.HeavyOffload
        }

        val isStreamedTier = badge == FitBadge.HeavyOffload
        val speedClass = when {
            !isStreamedTier -> ""
            estTokPerSec >= PARTIAL_TOK_PER_SEC -> "usable (>= 2 tok/s)"
            estTokPerSec >= 1.0 -> "slow (1-2 tok/s)"
            estTokPerSec >= MIN_TOK_PER_SEC -> "very slow (< 1 tok/s)"
            else -> "below the usable floor"
        }
        if (isStreamedTier) {
            warnings += "Streamed from storage: keep prompts short (prefill touches the whole expert pool)."
        }

        if (kvPerToken == null) {
            return Plan(
                modelClass = modelClass,
                badge = FitBadge.TooLarge,
                userLabel = labelFor(FitBadge.TooLarge),
                splitText = "",
                guardrail = guardrail.preset,
                budgetBytes = budget,
                memAvailableBytes = device.memAvailableBytes,
                fileBytes = fileBytes,
                weightsBytes = w.totalBytes,
                fixedBytes = w.fixedBytes,
                layerBytes = w.streamBytes,
                hotBytes = hot,
                kvType = kvType,
                kvPerTokenBytes = 0.0,
                kvBytes = 0L,
                overheadBytes = overhead,
                overheadProvenance = overheadProvenance,
                computeBufferBytes = computeBuffer,
                appOverheadBytes = APP_OVERHEAD_BYTES,
                autoFitCtx = effectiveMinCtx,
                minCtx = effectiveMinCtx,
                ctxTrain = ctxTrain,
                slidingWindow = info.slidingWindow,
                minWorkingBytes = minWorking,
                streamedBytesPerToken = 0.0,
                activeBytesPerToken = 0.0,
                estTokPerSec = 0.0,
                estTokPerSecProvenance = Provenance.Estimated,
                flashMBps = device.flashSeqMBps,
                ramMBps = device.ramMBps,
                residentFraction = residentOfAvailable,
                canLoad = false,
                explanation = "KV cost is unknown for this file, so it cannot be planned safely.",
                warnings = warnings,
            )
        }

        val canLoad = badge != FitBadge.TooLarge && autoFit >= effectiveMinCtx

        if (!device.flashMeasured) warnings += "Flash bandwidth not measured yet; 800 MB/s assumed."
        if (!device.ramMeasured) warnings += "RAM bandwidth not measured yet; 8000 MB/s assumed."
        if (info.slidingWindow != null) {
            warnings += "Model declares a ${info.slidingWindow}-token sliding window; llama.cpp " +
                "still allocates KV for the full context, so it is budgeted at full size."
        }
        if (canLoad && autoFit < ctxCeiling) {
            warnings += "Context capped at $autoFit of $ctxCeiling tokens."
        }

        return Plan(
            modelClass = modelClass,
            badge = badge,
            userLabel = labelFor(badge),
            splitText = splitFor(badge, fileBytes, active, streamed),
            guardrail = guardrail.preset,
            budgetBytes = budget,
            memAvailableBytes = device.memAvailableBytes,
            fileBytes = fileBytes,
            weightsBytes = w.totalBytes,
            fixedBytes = w.fixedBytes,
            layerBytes = w.streamBytes,
            hotBytes = hot,
            kvType = kvType,
            kvPerTokenBytes = kvPerToken,
            kvBytes = kvBytes,
            overheadBytes = overhead,
            overheadProvenance = overheadProvenance,
            computeBufferBytes = computeBuffer,
            appOverheadBytes = APP_OVERHEAD_BYTES,
            autoFitCtx = autoFit,
            minCtx = effectiveMinCtx,
            ctxTrain = ctxTrain,
            slidingWindow = info.slidingWindow,
            minWorkingBytes = minWorking,
            streamedBytesPerToken = streamed,
            activeBytesPerToken = active,
            estTokPerSec = estTokPerSec,
            // A projection, never a measurement: even with measured bandwidth it is a model.
            estTokPerSecProvenance = Provenance.Estimated,
            flashMBps = device.flashSeqMBps,
            ramMBps = device.ramMBps,
            residentFraction = residentOfAvailable,
            canLoad = canLoad,
            streamedFit = streamedFit,
            streamedMarginBytes = streamedMargin,
            speedClass = speedClass,
            requiresConfirmation = isStreamedTier,
            explanation = explain(
                badge, modelClass, fileBytes, budget, hot, kvBytes, overhead,
                autoFit, effectiveMinCtx, ctxCeiling, estTokPerSec, residentOfAvailable, device,
            ),
            warnings = warnings,
        )
    }

    // ---- internals --------------------------------------------------------------------------

    private fun denseTraffic(w: Weights, usable: Long): Pair<Double, Double> {
        val resident = minOf(w.streamBytes, usable)
        val streamed = (w.streamBytes - resident).coerceAtLeast(0L)
        // Every weight is touched per token; the streamed part also crosses RAM on its way in.
        val active = w.fixedBytes + w.streamBytes
        return streamed.toDouble() to active.toDouble()
    }

    private fun moeTraffic(info: GgufInfo, w: Weights, usable: Long): Pair<Double, Double> {
        val totalExperts = (info.expertCount ?: 1).coerceAtLeast(1).toLong()
        val activeExperts = (info.expertUsedCount ?: totalExperts).toLong()
            .coerceIn(1L, totalExperts)
        val perExpert = w.expertBytes / totalExperts
        val activeExpertBytes = perExpert * activeExperts
        val coldExpertBytes = (w.expertBytes - activeExpertBytes).coerceAtLeast(0L)

        // The active experts are already "hot"; the budget may cache some cold ones.
        val coldCached = minOf(coldExpertBytes, usable)
        val coldStreamed = coldExpertBytes - coldCached

        val denseRoom = (usable - coldCached).coerceAtLeast(0L)
        val denseResident = minOf(w.streamBytes, denseRoom)
        val denseStreamed = w.streamBytes - denseResident

        val streamed = coldStreamed + denseStreamed
        val active = w.fixedBytes + w.streamBytes + activeExpertBytes
        return streamed.toDouble() to active.toDouble()
    }

    private fun lookupTraffic(info: GgufInfo, w: Weights): Pair<Double, Double> {
        // One row of the lookup table is read per layer per token (Gemma 3n / PLE). When the
        // tensor holds every layer's rows stacked, `size / vocab` is already that per-token slice.
        val rowBytes = lookupRowBytes(info)
        val streamed = rowBytes
        val active = w.fixedBytes + w.streamBytes + streamed
        return streamed.toDouble() to active.toDouble()
    }

    private fun lookupRowBytes(info: GgufInfo): Long {
        val tensor = info.tensors.firstOrNull {
            Classifier.classifyTensor(it.name) == TensorClass.LookupCold
        } ?: info.tensors.firstOrNull { it.name.startsWith("token_embd") } ?: return 0L

        val vocab = tensor.dims.getOrNull(1) ?: return 0L
        return if (vocab > 0) tensor.size / vocab else 0L
    }

    private fun clampCtx(computed: Int, minCtx: Int, ceiling: Int): Int {
        val rounded = (computed / CTX_STEP) * CTX_STEP
        return rounded.coerceIn(MIN_CTX.coerceAtMost(ceiling), ceiling.coerceAtLeast(minCtx))
    }

    private fun labelFor(badge: FitBadge): String = when (badge) {
        FitBadge.FullRamFit -> "Fully offloadable on RAM"
        FitBadge.PartialOffload -> "Partially offloadable (RAM + storage)"
        FitBadge.HeavyOffload -> "Partially offloadable (RAM + storage) — slow"
        FitBadge.LoadsButStreams -> "Loads but streams from storage"
        FitBadge.TooLarge -> "Likely too large for this phone"
    }

    private fun splitFor(badge: FitBadge, fileBytes: Long, active: Double, streamed: Double): String {
        if (fileBytes <= 0L) return ""
        val total = fileBytes / GIB
        if (badge == FitBadge.FullRamFit) return "${gib(fileBytes)} model — all in RAM"
        val ram = ((active - streamed) / GIB).coerceIn(0.0, total)
        val flash = (streamed / GIB).coerceIn(0.0, total)
        return "${gib(fileBytes)} model — ~${fmt(ram)} in RAM, ~${fmt(flash)} streamed"
    }

    private fun explain(
        badge: FitBadge,
        modelClass: ModelClass,
        fileBytes: Long,
        budget: Long,
        hot: Long,
        kv: Long,
        overhead: Long,
        autoFit: Int,
        minCtx: Int,
        ceiling: Int,
        estTokPerSec: Double,
        residentFraction: Double,
        device: DeviceProfileLike,
    ): String {
        val parts = ArrayList<String>(5)
        val percent = (budget.toDouble() / device.memAvailableBytes.coerceAtLeast(1) * 100).toInt()
        parts += "${gib(fileBytes)} model, ${gib(budget)} budget ($percent% of " +
            "${gib(device.memAvailableBytes)} available)"
        parts += "hot ${gib(hot)} + KV ${gib(kv)} + overhead ${gib(overhead)}"

        parts += when (badge) {
            FitBadge.FullRamFit -> "weights, KV and overhead all fit in the budget"
            FitBadge.PartialOffload ->
                "the hot set fits; layers stream from flash at ~${rate(estTokPerSec)} tok/s"
            FitBadge.HeavyOffload ->
                "streamed tier: the working set fits RAM with the ${gib(STREAMED_FLOOR_BYTES)} " +
                    "floor, the rest pages from flash at ~${rate(estTokPerSec)} tok/s; keep " +
                    "prompts short (prefill touches the whole expert pool)"
            FitBadge.LoadsButStreams ->
                "the file is ${(residentFraction * 100).toInt()}% of available RAM, above the " +
                    "${(RESIDENT_CAP_FRACTION * 100).toInt()}% supported cap, so it streams from " +
                    "storage; expect ~${rate(estTokPerSec)} tok/s and a real OOM risk if another " +
                    "app wakes up"
            FitBadge.TooLarge ->
                "the working set does not fit the budget, so the process would be killed or thrash"
        }

        parts += when {
            autoFit <= minCtx -> "context stays at the $minCtx minimum"
            autoFit >= ceiling -> "context uses the full training length"
            else -> "AutoFit settles at $autoFit tokens"
        }
        if (modelClass != ModelClass.Dense) parts += "${modelClass.name} model"
        return parts.joinToString("; ") + "."
    }

    private const val GIB = 1024.0 * 1024.0 * 1024.0

    private fun gib(bytes: Long): String = fmt(bytes / GIB)

    private fun fmt(value: Double): String = String.format("%.1f GB", value)

    private fun rate(value: Double): String = when {
        value <= 0.0 -> "0"
        value < 1.0 -> String.format("%.2f", value)
        value < 10.0 -> String.format("%.1f", value)
        else -> String.format("%.0f", value)
    }
}
