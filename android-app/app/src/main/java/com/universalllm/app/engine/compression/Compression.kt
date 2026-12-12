package com.universalllm.app.engine.compression

import java.util.Locale
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

// =========================================================================================
// Public models and interfaces - KOMPACTLM v2 Pillar 3 spec section 10.1
// =========================================================================================

enum class Role { USER, ASSISTANT }

data class ChatTurn(
    val id: Long,
    val role: Role,
    val text: String,
    val createdAtMs: Long,
    val tokenCount: Int,
)

enum class MemorySection { CONSTRAINTS, DECISIONS, FACTS, CODE, OPEN }

data class MemoryItem(
    val id: Long,
    val section: MemorySection,
    val text: String,
    val sourceTurnIds: List<Long>,
    val firstSeenTurnId: Long,
    val lastSeenTurnId: Long,
    val introducedGeneration: Int,
    val lastConfirmedGeneration: Int,
    val supersededByItemId: Long?,
    val score: Double,
)

data class MemoryBlock(
    val version: Int,
    val generation: Int,
    val renderedText: String,
    val renderedTokens: Int,
    val items: List<MemoryItem>,
    val evictedTurnRange: LongRange?,
    val retainedFromTurnId: Long?,
)

data class CompressionConfig(
    val triggerFraction: Double = 0.82,
    val postTargetFraction: Double = 0.58,
    val memoryTokenBudget: Int = 600,
    val retainedTurnsMin: Int = 4,
    val tailBudgetTokens: Int = 4096,
    val candidateCap: Int = 2048,
    val safetyTokens: Int = 128,
)

data class CompressionRequest(
    val conversationId: String,
    val conversationVersion: Long,
    val systemPrompt: String,
    val previousBlock: MemoryBlock?,
    val turns: List<ChatTurn>,
    val newUserTurn: ChatTurn,
    val nCtx: Int,
    val maxGeneratedTokens: Int,
    val config: CompressionConfig = CompressionConfig(),
)

sealed interface CompressionResult {
    data class NotNeeded(val projectedTokens: Int, val triggerTokens: Int) : CompressionResult
    data class Compressed(
        val block: MemoryBlock,
        val retainedTurns: List<ChatTurn>,
        val evictedTurnIds: List<Long>,
        val diagnostics: CompressionDiagnostics,
    ) : CompressionResult
    data class Failed(val reason: CompressionFailure, val diagnostics: CompressionDiagnostics) :
        CompressionResult
}

enum class CompressionFailure { SMALL_CONTEXT_DISABLED, NO_EVICTABLE_TURNS, NO_CANDIDATES, TOKENISER_ERROR }

data class CompressionDiagnostics(
    val candidateCount: Int = 0,
    val excludedByCap: Int = 0,
    val sectionTokens: Map<MemorySection, Int> = emptyMap(),
    val selectionMs: Long = 0L,
    val indexingMs: Long = 0L,
    val supersededCount: Int = 0,
    val duplicateCount: Int = 0,
    val tokenCountMethod: String = "heuristic",
    val warnings: List<String> = emptyList(),
)

interface TokenCounter {
    suspend fun count(text: String): Int
    val exact: Boolean
}

interface ContextCompressor {
    suspend fun indexTurn(turn: ChatTurn)
    suspend fun maybeCompress(request: CompressionRequest): CompressionResult
    suspend fun restore(state: PersistedCompressionState)
    suspend fun snapshot(): PersistedCompressionState
}

data class PersistedCompressionState(
    val version: Int,
    val generation: Int,
    val block: MemoryBlock?,
    val retainedFromTurnId: Long?,
    val evictedRanges: List<LongRange>,
    val compressorVersion: Int,
    val cueTableVersion: Int,
    val hashSeed: Long,
    val dictionary: List<String>,
    val documentFrequencies: List<Int>,
    val indexedUnits: Int,
    val tokeniserId: String?,
    val cacheInvalid: Boolean,
)

/** Spec 6.3 fallback estimator. Deterministic and dependency-free. */
class HeuristicTokenCounter : TokenCounter {
    override val exact: Boolean = false

    override suspend fun count(text: String): Int = estimate(text)

    companion object {
        private val CODE_SYMBOL = Regex("[{}()\\[\\];:=<>+\\-*/\\\\|&!?.,\"'`#@$%^~]")

        fun estimate(text: String): Int {
            if (text.isEmpty()) return 0
            val utf8 = text.toByteArray(Charsets.UTF_8).size
            val words = text.split(Regex("\\s+")).count { it.isNotEmpty() }
            val symbols = CODE_SYMBOL.findAll(text).count()
            val raw = maxOf(utf8 / 3.2, words * 1.35, symbols * 1.80)
            return ceil(raw * 1.12).toInt()
        }
    }
}

// =========================================================================================
// Deterministic compressor - Pillar 3 sections 2-6
// =========================================================================================

enum class HardKind { CODE, URL, PATH, NUMBER_UNIT, ERROR, IDENTIFIER }

/**
 * All stages are deterministic: regex extraction, TF-IDF + cue scoring, Jaccard dedup.
 * No model is ever invoked. Same input + same config => byte-identical block (I7).
 *
 * Known deviations from the spec (recorded in the task report): the retained-tail
 * "never split a user/assistant pair" rule is not enforced; superseded items are counted
 * but only current items are persisted in the block; cue matching uses compiled
 * word-boundary regexes instead of an Aho-Corasick automaton (same result, simpler).
 */
class DeterministicContextCompressor(
    private val counter: TokenCounter = HeuristicTokenCounter(),
) : ContextCompressor {

    private data class Candidate(
        val id: Long,
        val turnId: Long,
        val role: Role,
        val text: String,
        val tokens: Int,
        val hard: Set<HardKind>,
        val cueSets: Set<CueSet>,
        val termIds: IntArray,
        val termCounts: IntArray,
        val shingles: LongArray,
        val anchors: Set<String>,
        val entityCount: Int,
        val sourceTurnIds: List<Long>,
        var supersededBy: Long = 0L,
        val score: Double = 0.0,
        val section: MemorySection = MemorySection.FACTS,
    )

    private enum class CueSet(val weight: Double) {
        CONSTRAINT(2.40), DECISION(1.80), FACT(1.10), OPEN(1.60), NEGATION(0.70)
    }

    // ---- incremental index state ---------------------------------------------------------
    private val dictionary = LinkedHashMap<String, Int>()
    private val docFreq = ArrayList<Int>()
    private var indexedUnits = 0
    private val indexed = ArrayList<Candidate>()
    private val indexedTurnIds = HashSet<Long>()
    private var generation = 0
    private var block: MemoryBlock? = null
    private var retainedFrom: Long? = null
    private val evictedRanges = ArrayList<LongRange>()
    private var nextItemId = 1L

    /** Test/debug only: per-candidate outcome of the last selection (no conversation text). */
    var lastSelectionDebug: List<String> = emptyList()
        private set

    /** Test/debug only: per-stage timings in ms for the last maybeCompress call. */
    var lastStageMs: Map<String, Long> = emptyMap()
        private set

    override suspend fun indexTurn(turn: ChatTurn) {
        if (!indexedTurnIds.add(turn.id)) return
        for (unit in unitise(turn)) indexed.add(buildCandidate(turn, unit, indexed.size.toLong()))
    }

    override suspend fun maybeCompress(request: CompressionRequest): CompressionResult {
        val cfg = request.config
        val warnings = ArrayList<String>()
        if (request.nCtx < 2048) {
            warnings += "n_ctx ${request.nCtx} < 2048: rolling compression disabled; use oldest-turn eviction"
            return CompressionResult.Failed(
                CompressionFailure.SMALL_CONTEXT_DISABLED,
                CompressionDiagnostics(warnings = warnings, tokenCountMethod = method()),
            )
        }

        for (t in request.turns) indexTurn(t)
        indexTurn(request.newUserTurn)

        val reserve = request.maxGeneratedTokens + cfg.safetyTokens
        val trigger = min((cfg.triggerFraction * request.nCtx).toInt(), request.nCtx - reserve)
        if (trigger <= 0) {
            warnings += "generation reserve ${reserve} leaves no room in n_ctx ${request.nCtx}"
            return CompressionResult.Failed(
                CompressionFailure.SMALL_CONTEXT_DISABLED,
                CompressionDiagnostics(warnings = warnings, tokenCountMethod = method()),
            )
        }

        val previous = request.previousBlock ?: block
        val systemTokens = counter.count(request.systemPrompt)
        val userTokens = counter.count(request.newUserTurn.text)
        val historyTokens = request.turns.sumOf { it.tokenCount }
        val blockTokens = previous?.renderedTokens ?: 0
        val projected = systemTokens + blockTokens + historyTokens + userTokens + reserve
        if (projected <= trigger) return CompressionResult.NotNeeded(projected, trigger)

        // ---- retained tail (1.4) ----------------------------------------------------------
        val hardTailCeiling = (0.45 * request.nCtx).toInt()
        val tailBudget = tailBudgetFor(request.nCtx, cfg)
        val (retained, evicted) = splitTail(request.turns, cfg.retainedTurnsMin, tailBudget, hardTailCeiling)
        if (evicted.isEmpty() && previous == null) {
            return CompressionResult.Failed(
                CompressionFailure.NO_EVICTABLE_TURNS,
                CompressionDiagnostics(warnings = warnings, tokenCountMethod = method()),
            )
        }

        // ---- candidate pool from evicted turns + previous block --------------------------
        val indexStart = System.nanoTime()
        val evictedIds = evicted.map { it.id }.toHashSet()
        val pool = ArrayList<Candidate>()
        for (c in indexed) if (c.turnId in evictedIds) pool.add(c)
        previous?.items?.forEach { item ->
            val cand = buildCandidate(
                ChatTurn(item.lastSeenTurnId, Role.USER, item.text, 0L, 0),
                item.text,
                (request.turns.size + pool.size).toLong(),
            )
            pool.add(
                cand.copy(
                    id = item.id,
                    sourceTurnIds = item.sourceTurnIds,
                    section = item.section,
                ),
            )
        }
        val indexingMs = (System.nanoTime() - indexStart) / 1_000_000

        if (pool.isEmpty()) {
            return CompressionResult.Failed(
                CompressionFailure.NO_CANDIDATES,
                CompressionDiagnostics(warnings = warnings, tokenCountMethod = method()),
            )
        }

        val capped = capCandidates(pool, cfg.candidateCap)
        val excluded = pool.size - capped.size

        // ---- scoring, supersession, sections ---------------------------------------------
        val stage = LinkedHashMap<String, Long>()
        val selectStart = System.nanoTime()
        var mark = System.nanoTime()
        val scored = scoreAll(capped, request.newUserTurn.id)
        stage["score"] = (System.nanoTime() - mark) / 1_000_000; mark = System.nanoTime()
        val supersededCount = applySupersession(scored)
        stage["supersede"] = (System.nanoTime() - mark) / 1_000_000; mark = System.nanoTime()
        val withSections = scored.map { assignSection(it) }
        stage["sections"] = (System.nanoTime() - mark) / 1_000_000; mark = System.nanoTime()
        val survivors = withSections.filter { it.supersededBy == 0L }

        // ---- dedup + greedy selection (4.7, 5) -------------------------------------------
        val (selected, duplicates) = select(survivors, cfg.memoryTokenBudget)
        stage["select"] = (System.nanoTime() - mark) / 1_000_000; mark = System.nanoTime()
        val selectionMs = (System.nanoTime() - selectStart) / 1_000_000
        val selectedIds = selected.map { it.id }.toHashSet()
        lastSelectionDebug = withSections.sortedBy { it.id }.map {
            "t${it.turnId} ${it.section} score=${"%.3f".format(it.score)} sup=${it.supersededBy} sel=${it.id in selectedIds} tok=${it.tokens}"
        }

        // ---- render (6.1) with a hard token cap ------------------------------------------
        generation += 1
        val range = if (evicted.isNotEmpty()) evicted.first().id..evicted.last().id else null
        var keep = selected
        var rendered: MemoryBlock
        while (true) {
            rendered = renderBlock(keep, generation, range, retained.firstOrNull()?.id)
            val tokens = counter.count(rendered.renderedText)
            if (tokens <= cfg.memoryTokenBudget || keep.isEmpty()) {
                rendered = rendered.copy(renderedTokens = tokens)
                break
            }
            // Batch-drop instead of one item per re-render: selection order is density
            // order, so the tail is the weakest. Estimate from the average cost per item.
            val over = (tokens - cfg.memoryTokenBudget).toDouble()
            val average = tokens.toDouble() / keep.size.coerceAtLeast(1)
            val dropCount = max(1, ceil(over / average).toInt()).coerceAtMost(keep.size)
            keep = keep.dropLast(dropCount)
        }
        stage["render"] = (System.nanoTime() - mark) / 1_000_000
        lastStageMs = stage
        if (range != null) evictedRanges.add(range)
        retainedFrom = retained.firstOrNull()?.id
        block = rendered

        // ---- no-loop check (9.5) ---------------------------------------------------------
        val post = systemTokens + rendered.renderedTokens + retained.sumOf { it.tokenCount } +
            userTokens + reserve
        if (post > (cfg.postTargetFraction * request.nCtx).toInt() &&
            rendered.renderedTokens < cfg.memoryTokenBudget
        ) {
            warnings += "post-compression projected $post exceeds the 58% target"
        }

        val sectionTokens = rendered.items.groupingBy { it.section }.fold(0) { acc, i ->
            acc + HeuristicTokenCounter.estimate(i.text)
        }
        val diag = CompressionDiagnostics(
            candidateCount = capped.size,
            excludedByCap = excluded,
            sectionTokens = sectionTokens,
            selectionMs = selectionMs,
            indexingMs = indexingMs,
            supersededCount = supersededCount,
            duplicateCount = duplicates,
            tokenCountMethod = method(),
            warnings = warnings,
        )
        return CompressionResult.Compressed(rendered, retained, evicted.map { it.id }, diag)
    }

    override suspend fun restore(state: PersistedCompressionState) {
        generation = state.generation
        block = state.block
        retainedFrom = state.retainedFromTurnId
        evictedRanges.clear()
        evictedRanges.addAll(state.evictedRanges)
        dictionary.clear()
        state.dictionary.forEachIndexed { i, term -> dictionary[term] = i }
        docFreq.clear()
        docFreq.addAll(state.documentFrequencies)
        indexedUnits = state.indexedUnits
        indexed.clear()
        indexedTurnIds.clear()
    }

    override suspend fun snapshot(): PersistedCompressionState = PersistedCompressionState(
        version = STATE_VERSION,
        generation = generation,
        block = block,
        retainedFromTurnId = retainedFrom,
        evictedRanges = evictedRanges.toList(),
        compressorVersion = COMPRESSOR_VERSION,
        cueTableVersion = CUE_TABLE_VERSION,
        hashSeed = HASH_SEED,
        dictionary = dictionary.keys.toList(),
        documentFrequencies = docFreq.toList(),
        indexedUnits = indexedUnits,
        tokeniserId = if (counter.exact) "exact" else null,
        cacheInvalid = false,
    )

    // ---- internals -----------------------------------------------------------------------

    private fun method(): String = if (counter.exact) "exact" else "heuristic"

    private fun unitise(turn: ChatTurn): List<String> {
        val out = ArrayList<String>()
        for (rawLine in turn.text.split('\n')) {
            val line = rawLine.trim()
            if (line.isEmpty()) continue
            if (looksStructural(line)) {
                out.add(line)
                continue
            }
            for (sentence in splitSentences(line)) {
                val trimmed = sentence.trim()
                if (trimmed.isEmpty()) continue
                if (countWords(trimmed) < 3 && detectHard(trimmed).isEmpty()) continue
                out.addAll(splitLongUnit(trimmed))
            }
        }
        return out
    }

    private fun looksStructural(line: String): Boolean =
        line.startsWith("```") || line.startsWith("#") || line.startsWith("- ") ||
            line.startsWith("* ") || line.startsWith("|") || line.contains("://") ||
            CODE_LIKE.containsMatchIn(line)

    private fun splitSentences(line: String): List<String> {
        var protected = line
        val saved = ArrayList<String>()
        for (p in SENTENCE_PROTECTORS) {
            protected = p.replace(protected) { m ->
                saved.add(m.value)
                "\u0000${saved.size - 1}\u0000"
            }
        }
        val parts = ArrayList<String>()
        var start = 0
        for (i in protected.indices) {
            val ch = protected[i]
            if (ch in ".!?\u0964\u061F\u3002\uFF01\uFF1F" &&
                (i + 1 == protected.length || protected[i + 1].isWhitespace())
            ) {
                parts.add(protected.substring(start, i + 1))
                start = i + 1
            }
        }
        if (start < protected.length) parts.add(protected.substring(start))
        return parts.map { s -> SAVED_TOKEN.replace(s) { m -> saved[m.groupValues[1].toInt()] } }
    }

    private fun splitLongUnit(unit: String): List<String> {
        if (countWords(unit) <= 80) return listOf(unit)
        val out = ArrayList<String>()
        var rest = unit
        for (sep in listOf("; ", " - ", ", but ", ", and ")) {
            val idx = rest.indexOf(sep)
            if (idx > 0) {
                out.add(rest.substring(0, idx + sep.length).trim())
                rest = rest.substring(idx + sep.length)
            }
        }
        if (rest.isNotBlank()) out.add(rest.trim())
        return out.filter { it.isNotEmpty() }
    }

    private fun countWords(s: String): Int = s.split(Regex("\\s+")).count { it.isNotEmpty() }

    private fun buildCandidate(turn: ChatTurn, text: String, ordinal: Long): Candidate {
        val hard = detectHard(text)
        val cueSets = detectCues(text)
        val terms = contentTerms(text)
        val counts = HashMap<Int, Int>()
        for (t in terms) {
            val id = dictionary.getOrPut(t) {
                docFreq.add(0)
                dictionary.size
            }
            while (docFreq.size <= id) docFreq.add(0)
            counts[id] = (counts[id] ?: 0) + 1
        }
        val unique = counts.keys.sorted()
        for (id in unique) docFreq[id] = docFreq[id] + 1
        indexedUnits++
        return Candidate(
            id = (turn.id shl 20) or (ordinal and 0xFFFFF),
            turnId = turn.id,
            role = turn.role,
            text = text,
            tokens = HeuristicTokenCounter.estimate(text),
            hard = hard,
            cueSets = cueSets,
            termIds = IntArray(unique.size) { unique[it] },
            termCounts = IntArray(unique.size) { counts[unique[it]] ?: 0 },
            shingles = shingles(terms),
            anchors = anchors(text),
            entityCount = entityCount(text),
            sourceTurnIds = listOf(turn.id),
        )
    }

    private fun contentTerms(text: String): List<String> {
        val normalised = text
            .replace('\u2019', '\'')
            .replace('\u2018', '\'')
            .replace('\u2013', '-')
            .replace('\u2014', '-')
            .lowercase(Locale.ROOT)
        val out = ArrayList<String>()
        var last = 0
        for (m in PROTECTED_TOKEN.findAll(normalised)) {
            if (m.range.first > last) out.addAll(splitWords(normalised.substring(last, m.range.first)))
            out.add(m.value)
            last = m.range.last + 1
        }
        if (last < normalised.length) out.addAll(splitWords(normalised.substring(last)))
        return out.filter { it.isNotEmpty() && it !in STOPWORDS }.map { pluralNormalise(it) }
    }

    private fun splitWords(s: String): List<String> =
        s.split(Regex("[^\\p{L}\\p{N}]+")).filter { it.isNotEmpty() }

    private fun pluralNormalise(w: String): String =
        if (w.length > 4 && w.endsWith("s") && !w.endsWith("ss") && !w.endsWith("us") &&
            !w.endsWith("is") && w.all { it.isLetter() }
        ) {
            w.dropLast(1)
        } else {
            w
        }

    private fun shingles(terms: List<String>): LongArray {
        if (terms.isEmpty()) return LongArray(0)
        val hashes = HashSet<Long>()
        when {
            terms.size >= 5 -> for (i in 0..terms.size - 5) hashes.add(hashTerms(terms.subList(i, i + 5)))
            terms.size >= 2 -> {
                hashes.add(hashTerms(terms))
                for (i in 0 until terms.size - 1) hashes.add(hashTerms(terms.subList(i, i + 2)))
            }
            else -> hashes.add(hashTerms(terms))
        }
        return hashes.sorted().toLongArray()
    }

    private fun hashTerms(terms: List<String>): Long {
        var h = HASH_SEED
        for (t in terms) for (ch in t) {
            h = h xor ch.code.toLong()
            h *= FNV_PRIME
        }
        return h xor terms.size.toLong()
    }

    private fun detectCues(text: String): Set<CueSet> {
        val out = HashSet<CueSet>()
        for ((set, regexes) in CUE_REGEXES) if (regexes.any { it.containsMatchIn(text) }) out.add(set)
        return out
    }

    private fun detectHard(text: String): Set<HardKind> {
        val out = HashSet<HardKind>()
        for ((kind, regex) in HARD_PATTERNS) if (regex.containsMatchIn(text)) out.add(kind)
        return out
    }

    private fun capCandidates(pool: List<Candidate>, cap: Int): List<Candidate> {
        if (pool.size <= cap) return pool.sortedBy { it.id }
        return pool.sortedWith(
            compareByDescending<Candidate> { it.hard.isNotEmpty() }
                .thenByDescending { it.cueSets.isNotEmpty() }
                .thenByDescending { it.turnId }
                .thenBy { it.id },
        ).take(cap).sortedBy { it.id }
    }

    private fun idf(termId: Int): Double {
        val n = indexedUnits.coerceAtLeast(1)
        val df = docFreq.getOrElse(termId) { 0 }
        return ln(1.0 + (n - df + 0.5) / (df + 0.5)) + 1.0
    }

    private fun tfidf(c: Candidate): Double {
        if (c.termIds.isEmpty()) return 0.0
        var sum = 0.0
        for (i in c.termIds.indices) sum += (1.0 + ln(c.termCounts[i].toDouble())) * idf(c.termIds[i])
        return sum / sqrt(max(1, c.termIds.size).toDouble())
    }

    private fun scoreAll(pool: List<Candidate>, currentTurnId: Long): MutableList<Candidate> {
        // idf is constant for a given (N, df) - cache it once instead of one ln() per term
        // per candidate, and evaluate tfidf exactly once per candidate.
        val idfCache = DoubleArray(docFreq.size) { idf(it) }
        fun tfidfFast(c: Candidate): Double {
            if (c.termIds.isEmpty()) return 0.0
            var sum = 0.0
            for (i in c.termIds.indices) {
                sum += (1.0 + ln(c.termCounts[i].toDouble())) * idfCache.getOrElse(c.termIds[i]) { 1.0 }
            }
            return sum / sqrt(max(1, c.termIds.size).toDouble())
        }
        val raw = DoubleArray(pool.size) { tfidfFast(pool[it]) }
        val maxTfidf = raw.maxOrNull() ?: 0.0
        return pool.mapIndexed { i, c ->
            val normalised = if (maxTfidf > 0.0) raw[i] / maxTfidf else 0.0
            val cue = cueWeight(c)
            val role = if (c.role == Role.USER) 0.55 else 0.0
            val hard = hardWeight(c)
            val entity = 0.08 * min(5, c.entityCount)
            val recency = 0.35 * exp(-max(0.0, (currentTurnId - c.turnId).toDouble()) / 64.0)
            val length = 0.012 * max(0, c.tokens - 32)
            val verbose = if (c.role == Role.ASSISTANT && c.tokens > 48 && c.hard.isEmpty()) 0.25 else 0.0
            c.copy(score = normalised + cue + role + hard + entity + recency - length - verbose)
        }.toMutableList()
    }

    private fun cueWeight(c: Candidate): Double {
        if (c.cueSets.isEmpty()) return 0.0
        var first = 0.0
        for (set in c.cueSets) if (set.weight > first) first = set.weight
        return first + 0.15 * min(3, c.cueSets.size - 1)
    }

    private fun hardWeight(c: Candidate): Double {
        var best = 0.0
        if (HardKind.CODE in c.hard) best = max(best, 1.20)
        if (HardKind.ERROR in c.hard) best = max(best, 1.00)
        if (HardKind.NUMBER_UNIT in c.hard && CueSet.CONSTRAINT in c.cueSets) best = max(best, 0.85)
        if (HardKind.URL in c.hard || HardKind.PATH in c.hard) best = max(best, 0.70)
        if (HardKind.IDENTIFIER in c.hard) best = max(best, 0.45)
        return best
    }

    private fun entityCount(text: String): Int =
        ENTITY.findAll(text).map { it.value }.toHashSet().size

    /**
     * Returns the number of superseded units; mutates [pool] in place.
     *
     * Anchors are precomputed per candidate and inverted-indexed, so a correction only
     * compares against units that share an anchor - not O(n^2) over the whole pool.
     */
    private fun applySupersession(pool: MutableList<Candidate>): Int {
        val anchorIndex = HashMap<String, ArrayList<Int>>()
        for (i in pool.indices) for (a in pool[i].anchors) anchorIndex.getOrPut(a) { ArrayList() }.add(i)

        var count = 0
        val order = pool.indices.sortedBy { pool[it].turnId }
        for (j in order) {
            val later = pool[j]
            // 4.6: an edge requires an explicit correction cue on the later unit. A plain
            // later decision ("use X") does not supersede an unrelated earlier constraint.
            if (!CORRECTION.containsMatchIn(later.text)) continue
            val shared = HashSet<Int>()
            for (a in later.anchors) anchorIndex[a]?.let { shared.addAll(it) }
            for (i in shared.sortedBy { pool[it].turnId }) {
                val earlier = pool[i]
                if (i == j || earlier.supersededBy != 0L || earlier.turnId >= later.turnId) continue
                val sameKey = numericKey(earlier.text) != null && numericKey(earlier.text) == numericKey(later.text)
                val polarityDiff = earlier.cueSets.contains(CueSet.NEGATION) !=
                    later.cueSets.contains(CueSet.NEGATION)
                val numericDiff = NUMERIC.find(earlier.text)?.value != NUMERIC.find(later.text)?.value
                // Sharing an anchor alone is not enough: the later unit must also differ in
                // polarity, or give a different value for the same named quantity.
                if (polarityDiff || (numericDiff && sameKey)) {
                    // No break: a correction supersedes every conflicting earlier item of
                    // the same subject (A -> B -> C must leave only C rendered).
                    pool[i] = earlier.copy(supersededBy = later.id)
                    count++
                }
            }
        }
        return count
    }

    private fun numericKey(text: String): String? =
        NUM_KEY.find(text)?.groupValues?.get(1)?.lowercase(Locale.ROOT)

    private fun anchors(text: String): Set<String> =
        (ENTITY.findAll(text).map { it.value.lowercase(Locale.ROOT) } +
            NUMERIC.findAll(text).map { it.value } +
            SUBJECT.findAll(text).map { it.groupValues[1].lowercase(Locale.ROOT) }).toSet()

    private fun assignSection(c: Candidate): Candidate {
        val section = when {
            HardKind.CODE in c.hard -> MemorySection.CODE
            CueSet.CONSTRAINT in c.cueSets -> MemorySection.CONSTRAINTS
            CueSet.DECISION in c.cueSets || CORRECTION.containsMatchIn(c.text) -> MemorySection.DECISIONS
            CueSet.OPEN in c.cueSets -> MemorySection.OPEN
            else -> MemorySection.FACTS
        }
        return c.copy(section = section)
    }

    private fun select(pool: List<Candidate>, budget: Int): Pair<List<Candidate>, Int> {
        val selected = ArrayList<Candidate>()
        val selectedIds = HashSet<Long>()
        val postings = HashMap<Long, ArrayList<Int>>()
        val touched = ArrayList<Int>()
        val shared = HashMap<Int, Int>()
        var duplicates = 0
        var totalTokens = HEADER_FOOTER_TOKENS
        val sectionUsed = HashMap<MemorySection, Int>()
        val sectionBudget = SECTION_BUDGETS.toMutableMap()

        val order = pool.sortedWith(
            compareByDescending<Candidate> { density(it) }
                .thenByDescending { it.score }
                .thenBy { it.turnId }
                .thenBy { it.id },
        )
        // Two passes: the second one runs after 6.2's fill pass moves unused section budget
        // to sections that still have fitting candidates.
        for (pass in 0..1) {
            for (c in order) {
                if (c.id in selectedIds) continue
                val cost = c.tokens + PROVENANCE_TOKENS
                if (totalTokens + cost > budget) continue
                if (c.tokens > MAX_ITEM_TOKENS) continue
                if ((sectionUsed[c.section] ?: 0) + cost > (sectionBudget[c.section] ?: 0)) continue

                touched.clear()
                for (s in c.shingles) {
                    val list = postings[s] ?: continue
                    if (list.size > 256) continue
                    for (idx in list) {
                        if ((shared[idx] ?: 0) == 0) touched.add(idx)
                        shared[idx] = (shared[idx] ?: 0) + 1
                    }
                }
                var duplicate = false
                for (idx in touched) if (isDuplicate(c, selected[idx], shared[idx] ?: 0)) { duplicate = true; break }
                for (idx in touched) shared[idx] = 0
                if (duplicate) {
                    duplicates++
                    continue
                }
                val idx = selected.size
                selected.add(c)
                selectedIds.add(c.id)
                for (s in c.shingles) postings.getOrPut(s) { ArrayList() }.add(idx)
                totalTokens += cost
                sectionUsed[c.section] = (sectionUsed[c.section] ?: 0) + cost
            }
            if (pass == 0) {
                var unused = budget - totalTokens
                if (unused <= 0) continue
                // 6.2 fill pass: only sections that still have unselected candidates
                // compete for the unused tokens; an empty section must not hoard them.
                val demand = MemorySection.entries.filter { s ->
                    order.any { it.section == s && it.id !in selectedIds }
                }
                while (unused > 0) {
                    var progressed = false
                    for (s in demand) {
                        if (unused <= 0) break
                        val headroom = (SECTION_MAX[s] ?: 0) - (sectionUsed[s] ?: 0) -
                            ((sectionBudget[s] ?: 0) - SECTION_BUDGETS.getValue(s))
                        if (headroom <= 0) continue
                        sectionBudget[s] = (sectionBudget[s] ?: 0) + 1
                        unused--
                        progressed = true
                    }
                    if (!progressed) break
                }
            }
        }
        return selected to duplicates
    }

    private fun density(c: Candidate): Double = c.score / max(1, c.tokens + PROVENANCE_TOKENS).toDouble()

    private fun isDuplicate(a: Candidate, b: Candidate, shared: Int): Boolean {
        if (a.cueSets.contains(CueSet.NEGATION) != b.cueSets.contains(CueSet.NEGATION)) return false
        val aNums = NUMERIC.findAll(a.text).map { it.value }.toSet()
        val bNums = NUMERIC.findAll(b.text).map { it.value }.toSet()
        if (aNums.isNotEmpty() && bNums.isNotEmpty() && aNums != bNums) return false
        val union = a.shingles.size + b.shingles.size - shared
        if (union <= 0) return false
        val jaccard = shared.toDouble() / union
        val containment = shared.toDouble() / max(1, min(a.shingles.size, b.shingles.size))
        val ratio = min(a.shingles.size, b.shingles.size).toDouble() /
            max(1, max(a.shingles.size, b.shingles.size))
        return jaccard >= 0.72 || (containment >= 0.88 && ratio >= 0.65)
    }

    private fun renderBlock(
        selected: List<Candidate>,
        generation: Int,
        range: LongRange?,
        retainedFromTurn: Long?,
    ): MemoryBlock {
        val header = "[Conversation memory v1 gen=$generation turns=${range?.first ?: 0}-${range?.last ?: 0}]"
        val sb = StringBuilder(header).append('\n')
        val items = ArrayList<MemoryItem>()
        for (section in MemorySection.entries) {
            val inSection = selected.filter { it.section == section }
            if (inSection.isEmpty()) continue
            sb.append(SECTION_LABEL.getValue(section)).append(":\n")
            for (c in inSection) {
                sb.append("- ").append(c.text).append(' ').append(renderProvenance(c.sourceTurnIds)).append('\n')
                items.add(
                    MemoryItem(
                        id = nextItemId++,
                        section = section,
                        text = c.text,
                        sourceTurnIds = c.sourceTurnIds.distinct().sorted(),
                        firstSeenTurnId = c.sourceTurnIds.min(),
                        lastSeenTurnId = c.sourceTurnIds.max(),
                        introducedGeneration = generation,
                        lastConfirmedGeneration = generation,
                        supersededByItemId = null,
                        score = c.score,
                    ),
                )
            }
        }
        sb.append("[/Conversation memory]")
        val text = sb.toString()
        return MemoryBlock(
            version = 1,
            generation = generation,
            renderedText = text,
            renderedTokens = HeuristicTokenCounter.estimate(text),
            items = items,
            evictedTurnRange = range,
            retainedFromTurnId = retainedFromTurn,
        )
    }

    private fun renderProvenance(turnIds: List<Long>): String {
        val unique = turnIds.distinct().sorted()
        return if (unique.size <= 8) {
            "[" + unique.joinToString(",") { "t$it" } + "]"
        } else {
            "[" + unique.take(7).joinToString(",") { "t$it" } + ",+${unique.size - 7}]"
        }
    }

    private fun splitTail(
        turns: List<ChatTurn>,
        minTurns: Int,
        tailBudget: Int,
        hardCeiling: Int,
    ): Pair<List<ChatTurn>, List<ChatTurn>> {
        if (turns.isEmpty()) return emptyList<ChatTurn>() to emptyList()
        var n = 0
        var tokens = 0
        for (i in turns.indices.reversed()) {
            val t = turns[i]
            if (n >= minTurns && tokens + t.tokenCount > tailBudget) break
            if (n >= minTurns && tokens + t.tokenCount > hardCeiling) break
            tokens += t.tokenCount
            n++
        }
        val split = turns.size - n
        return turns.subList(split, turns.size).toList() to turns.subList(0, split).toList()
    }

    private fun tailBudgetFor(nCtx: Int, cfg: CompressionConfig): Int {
        val base = min(4096, nCtx / 4)
        return base.coerceIn(1024, max(1024, min(cfg.tailBudgetTokens, 4096)))
    }

    companion object {
        const val STATE_VERSION = 1
        const val COMPRESSOR_VERSION = 1
        const val CUE_TABLE_VERSION = 1
        const val HASH_SEED = -0x61c8864680b583ebL
        private const val FNV_PRIME = 0x100000001b3L
        private const val HEADER_FOOTER_TOKENS = 40
        private const val PROVENANCE_TOKENS = 4
        private const val MAX_ITEM_TOKENS = 96

        val SECTION_LABEL = mapOf(
            MemorySection.CONSTRAINTS to "Constraints",
            MemorySection.DECISIONS to "Decisions",
            MemorySection.FACTS to "Facts",
            MemorySection.CODE to "Code",
            MemorySection.OPEN to "Open",
        )

        private val SECTION_BUDGETS = mapOf(
            MemorySection.CONSTRAINTS to 170,
            MemorySection.DECISIONS to 110,
            MemorySection.FACTS to 130,
            MemorySection.CODE to 100,
            MemorySection.OPEN to 50,
        )

        /** 6.2 redistribution ceilings (constraints may reach 320 by borrowing). */
        private val SECTION_MAX = mapOf(
            MemorySection.CONSTRAINTS to 320,
            MemorySection.DECISIONS to 180,
            MemorySection.FACTS to 220,
            MemorySection.CODE to 260,
            MemorySection.OPEN to 100,
        )

        private val SENTENCE_PROTECTORS = listOf(
            Regex("(?i)\\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|e\\.g|i\\.e|approx|fig|no)\\."),
            Regex("\\b\\d+\\.\\d+\\b"),
            Regex("\\b[\\w.-]+\\.(?:kt|java|c|cpp|h|hpp|py|js|ts|json|xml|md|txt|gguf)\\b"),
            Regex("https?://\\S+"),
        )
        private val SAVED_TOKEN = Regex("\u0000(\\d+)\u0000")

        private val PROTECTED_TOKEN = Regex(
            "https?://\\S+|\\bwww\\.[^\\s<>()\\[\\]{}\"']+|\\b[A-Za-z]:\\\\[^\\s]+|" +
                "\\b[\\w.-]+/[\\w./-]*[\\w.-]+\\.(?:kt|java|c|cc|cpp|h|hpp|py|js|ts|tsx|json|xml|gradle|kts|md|txt|gguf|so|a|toml|yaml|yml)\\b|" +
                "\\b\\d+(?:\\.\\d+)+\\b|\\b[A-Za-z_][A-Za-z0-9_]*(?:[._-][A-Za-z0-9_]+)+\\b",
        )

        private val STOPWORDS = setOf(
            "the", "a", "an", "of", "to", "in", "on", "for", "with", "and", "or", "as", "by", "from",
            "this", "that", "these", "those", "it", "its", "be", "been", "being", "we", "you", "they",
            "he", "she", "them", "our", "your", "their", "at", "into", "than", "then", "there", "here",
            "which", "who", "whom", "whose", "what", "when", "where", "why", "how", "all", "any",
            "both", "each", "few", "more", "most", "other", "some", "such", "own", "same", "so",
            "too", "very", "can", "will", "would", "could", "may", "might", "shall", "do", "does",
            "did", "done", "has", "had", "having", "was", "were", "is", "are", "am", "but", "if",
            "because", "while", "about", "up", "down", "out", "off", "over", "under", "again",
            "further", "once", "also",
        )

        private val CUE_PHRASES: Map<CueSet, List<String>> = mapOf(
            CueSet.CONSTRAINT to listOf(
                "must", "must not", "do not", "don't", "never", "always", "only", "exactly", "at most",
                "at least", "no more than", "no less than", "required", "requirement", "constraint",
                "limit", "budget", "deadline", "before", "after", "without", "cannot", "can't",
                "forbidden", "avoid", "ensure", "make sure", "remember", "note that", "important",
                "critical", "offline", "on-device", "no network", "no cloud", "unrooted", "arm64",
            ),
            CueSet.DECISION to listOf(
                "decided", "decision", "we will", "we'll", "use", "using", "chosen", "choose",
                "selected", "approved", "rejected", "instead", "rather than", "switch to", "keep",
                "drop", "remove", "final", "agreed", "plan is", "architecture is",
            ),
            CueSet.FACT to listOf(
                "is", "are", "was", "were", "has", "have", "contains", "supports", "fails", "works",
                "measured", "recorded", "version", "located", "stored", "named", "called",
            ),
            CueSet.OPEN to listOf(
                "?", "unknown", "not measured", "unverified", "todo", "tbd", "open question",
                "need to check", "not tested", "pending", "blocked", "unclear", "investigate",
                "measure", "verify",
            ),
            CueSet.NEGATION to listOf(
                "no", "not", "never", "without", "cannot", "can't", "don't", "doesn't", "isn't",
                "aren't", "unsupported", "disabled", "unavailable", "fails", "refused",
            ),
        )

        private val CUE_REGEXES: Map<CueSet, List<Regex>> = CUE_PHRASES.mapValues { (_, phrases) ->
            phrases.map { p ->
                if (p.all { !it.isLetterOrDigit() }) Regex(Regex.escape(p))
                else Regex("(?i)(?<![\\p{L}\\p{N}])" + Regex.escape(p) + "(?![\\p{L}\\p{N}])")
            }
        }

        private val CORRECTION = Regex(
            "(?i)\\b(actually|correction|corrected|instead of|no longer|changed to|update:|supersedes|replaces|ignore previous|forget that|rather)\\b",
        )

        private val CODE_LIKE = Regex(
            "^\\s*(fun|func|def|fn|class|interface|object|enum|struct|trait|import|#include|use|const|val|var|let|#define)\\b",
        )

        // A list, not a map: CODE has several independent patterns.
        private val HARD_PATTERNS: List<Pair<HardKind, Regex>> = listOf(
            HardKind.CODE to Regex(
                "(?m)^\\s*(?:(?:public|private|protected|internal|static|final|abstract|override|suspend|inline|constexpr|virtual|async|export|pub)\\s+)*" +
                    "(?:fun|func|def|fn)\\s+([A-Za-z_]\\w*)\\s*(?:<[^>\\n]{1,80}>)?\\s*\\(([^)\\n]{0,240})\\)",
            ),
            HardKind.CODE to Regex(
                "(?m)^\\s*(?:(?:public|private|protected|internal|abstract|final|sealed|data|open|export|pub)\\s+)*" +
                    "(?:class|interface|object|enum|struct|trait|type|record)\\s+([A-Za-z_]\\w*)",
            ),
            HardKind.CODE to Regex(
                "(?m)^\\s*(?:import\\s+(?:static\\s+)?[\\w.*]+|from\\s+[\\w.]+\\s+import\\s+[^\\n]{1,160}|#include\\s*[<\"][^>\"\\n]{1,160}[>\"]|use\\s+[\\w:]+)",
            ),
            HardKind.CODE to Regex(
                "(?m)^\\s*(?:const\\s+val|val|var|let|const|#define|static\\s+constexpr\\s+[\\w:<>]+)\\s+([A-Z][A-Z0-9_]{2,}|[a-z][A-Za-z0-9_]*)\\s*(?::\\s*[^=\\n]{1,60})?\\s*=",
            ),
            HardKind.URL to Regex("https?://[^\\s<>()\\[\\]{}\"']+"),
            HardKind.PATH to Regex(
                "\\b[\\w.-]+/(?:[\\w.-]+/)*[\\w.-]+\\.(?:kt|java|c|cc|cpp|h|hpp|py|js|ts|tsx|json|xml|gradle|kts|md|txt|gguf|so|a|toml|yaml|yml)\\b",
            ),
            HardKind.NUMBER_UNIT to Regex(
                "(?i)(?<![\\w.])[-+]?\\d{1,3}(?:,\\d{3})*(?:\\.\\d+)?\\s*(?:B|KB|MB|GB|TB|KiB|MiB|GiB|TiB|ms|s|sec|seconds?|min|minutes?|h|hours?|Hz|kHz|MHz|GHz|tok/s|tokens?|%|°C|W|mW|V|mV|A|mA|px|dp|sp|fps|MB/s|GB/s|MiB/s|GiB/s)\\b",
            ),
            HardKind.ERROR to Regex(
                "(?i)\\b(?:error|exception|fatal|failed|failure|crash|segfault|sigsegv|abort|oom|out of memory|timeout|denied|not found|invalid|unsupported)\\b[^\\n]{0,240}",
            ),
            HardKind.IDENTIFIER to Regex("\\b[A-Za-z_][A-Za-z0-9_]*(?:\\.[A-Za-z_][A-Za-z0-9_]*){2,}\\b"),
        )

        private val ENTITY = Regex(
            "\\b(?:[A-Z][a-zA-Z0-9]+|[A-Za-z_]*\\d[A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+)\\b",
        )
        private val NUM_KEY = Regex("\\b([A-Za-z_][\\w.]*)\\s*(?:=|<=|>=|≤|≥|<|>)\\s*[-+]?\\d")
        /** Assignment subject: "guardrail is Off", "budget = 600" -> guardrail, budget. */
        private val SUBJECT = Regex("\\b([A-Za-z_][\\w.]*)\\s+(?:is|are|was|were|=|<=|>=|≤|≥|<|>)\\s+")
        private val NUMERIC = Regex("\\b\\d+(?:\\.\\d+)?\\b")
    }
}
