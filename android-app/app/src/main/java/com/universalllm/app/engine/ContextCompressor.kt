package com.universalllm.app.engine

/**
 * Lossy, model-independent context compaction for llama.cpp's fixed-size KV cache.
 *
 * It preserves system messages, recent turns, and the current request verbatim when possible.
 * Older history is replaced by hierarchical summaries. An oversized current message is split
 * into token-budgeted chunks and recursively reduced. It does not increase [nCtx], KV memory,
 * model quality, or total recall; it only reduces prompt length.
 */
class ContextCompressor(
    private val nCtx: Int,
    private val countTokens: suspend (List<NativeEngine.Message>) -> Int,
    private val summarize: suspend (content: String, maxTokens: Int) -> String,
) {
    suspend fun compress(
        messages: List<NativeEngine.Message>,
        outputReserve: Int,
    ): List<NativeEngine.Message> {
        if (messages.isEmpty() || nCtx <= 1) return messages
        val reserve = outputReserve.coerceIn(1, nCtx - 1)
        if (fits(messages, reserve)) return messages

        val system = messages.filter { it.role.equals("system", true) }
        val nonSystem = messages.filterNot { it.role.equals("system", true) }
        if (nonSystem.isEmpty()) return compressSystemOnly(system, reserve)
        val current = nonSystem.last()
        val prior = nonSystem.dropLast(1)
        val promptBudget = (nCtx - reserve).coerceAtLeast(1)
        val summaryBudget = (promptBudget / 4).coerceIn(64, 2048).coerceAtMost(promptBudget)

        if (prior.isNotEmpty()) {
            val recentCount = RECENT_PRIOR_MESSAGES.coerceAtMost(prior.size)
            val recent = prior.takeLast(recentCount)
            val old = prior.dropLast(recentCount)

            if (old.isNotEmpty()) {
                val summary = summaryMessage(
                    summarizeConversation(old, summaryBudget),
                )
                val candidate = system + summary + recent + current
                if (fits(candidate, reserve)) return candidate
            }

            val summary = summaryMessage(summarizeConversation(prior, summaryBudget))
            val candidate = system + summary + current
            if (fits(candidate, reserve)) return candidate
        }

        // The current request itself is too large. Summarize/reduce its content rather than
        // rejecting, but be explicit that arbitrary "recall every detail" requests can't
        // reconstruct text that was never kept in context.
        val currentWithoutContent = current.copy(content = "")
        val room = (promptBudget - count(system + currentWithoutContent)).coerceAtLeast(1)
        val compressedCurrent = current.copy(
            content = summarizeLongText(current.content, room, summaryBudget.coerceAtMost(room)),
        )
        val candidate = system + compressedCurrent
        if (fits(candidate, reserve)) return candidate

        // Deterministic final backstop. Native trimToFit would otherwise drop content or
        // reject; hard-truncate only after hierarchical compression could not make it fit.
        return hardCompressCurrent(system, current, reserve).ifEmpty { listOf(current) }
    }

    private suspend fun compressSystemOnly(
        system: List<NativeEngine.Message>,
        reserve: Int,
    ): List<NativeEngine.Message> {
        val promptBudget = (nCtx - reserve).coerceAtLeast(1)
        val rendered = system.joinToString("\n\n") { it.content }
        val target = promptBudget.coerceAtMost(2048)
        val content = summarizeLongText(rendered, target, target.coerceAtMost(512))
        val candidate = listOf(NativeEngine.Message("system", content))
        return if (fits(candidate, reserve)) candidate else hardCompressSystem(system, reserve)
    }

    private suspend fun summarizeConversation(
        messages: List<NativeEngine.Message>,
        targetTokens: Int,
    ): String {
        if (messages.isEmpty()) return ""
        val serialized = messages.joinToString("\n\n") { message ->
            val role = message.role.ifBlank { "unknown" }
            "$role: ${message.content}"
        }
        return summarizeLongText(serialized, targetTokens, targetTokens)
    }

    /** Hierarchical map-reduce for content that itself cannot fit in one summarizer call. */
    private suspend fun summarizeLongText(
        content: String,
        targetTokens: Int,
        perPartTokens: Int,
    ): String {
        if (content.isBlank()) return ""
        val target = targetTokens.coerceAtLeast(1)
        val promptBudget = (nCtx - target - SUMMARY_OVERHEAD_RESERVE).coerceAtLeast(64)
        val chunks = splitTextIntoChunks(content, promptBudget)
        if (chunks.size == 1) return summarize(content, target).trim()
        val perChunk = (perPartTokens.coerceAtLeast(1) / chunks.size)
            .coerceIn(16, perPartTokens.coerceAtLeast(16))
        val partials = chunks.map { chunk -> summarize(chunk, perChunk).trim() }
            .filter { it.isNotEmpty() }
        if (partials.isEmpty()) return ""
        val combined = partials.joinToString("\n\n")
        return if (count(listOf(NativeEngine.Message("user", combined))) <= target + SUMMARY_OVERHEAD_RESERVE) {
            combined
        } else {
            summarize(combined, target).trim()
        }
    }

    /** Binary-search the longest prefix fitting a summarizer call, split at whitespace if possible. */
    private suspend fun splitTextIntoChunks(text: String, maxPromptTokens: Int): List<String> {
        if (text.isBlank()) return emptyList()
        if (count(listOf(NativeEngine.Message("user", text))) <= maxPromptTokens) return listOf(text)
        val out = mutableListOf<String>()
        var rest = text
        val budget = maxPromptTokens.coerceAtLeast(64)
        while (rest.isNotBlank()) {
            val trimmed = rest.trimStart()
            if (trimmed.isEmpty()) break
            if (count(listOf(NativeEngine.Message("user", trimmed))) <= budget) { out += trimmed; break }
            var lo = 0
            var hi = trimmed.length
            var best = 0
            while (lo <= hi) {
                val mid = (lo + hi) / 2
                if (count(listOf(NativeEngine.Message("user", trimmed.take(mid)))) <= budget) {
                    best = mid
                    lo = mid + 1
                } else { hi = mid - 1 }
            }
            var take = best.coerceIn(1, trimmed.length)
            val breakAt = trimmed.take(take).lastIndexOfAny(charArrayOf('\n', ' ', '\t'))
            if (breakAt > take / 2) take = breakAt
            val chunk = trimmed.take(take).trimEnd()
            out += chunk
            rest = trimmed.drop(take).trimStart()
        }
        return out
    }

    private suspend fun fits(messages: List<NativeEngine.Message>, reserve: Int): Boolean =
        count(messages) + reserve <= nCtx

    private suspend fun count(messages: List<NativeEngine.Message>): Int {
        if (messages.isEmpty()) return 0
        return countTokens(messages).coerceAtLeast(0)
    }

    /** Character-level hard clipping, retaining head + tail, as an always-terminating fallback. */
    private suspend fun hardCompressCurrent(
        system: List<NativeEngine.Message>,
        current: NativeEngine.Message,
        reserve: Int,
    ): List<NativeEngine.Message> {
        val emptyCandidate = system + current.copy(content = "")
        if (!fits(emptyCandidate, reserve)) {
            // The system part alone is over budget. Keep the (best-effort) system message and
            // the current turn: returning an empty list would hand the engine nothing to run.
            val base = hardCompressSystem(system, reserve)
            val msg = current.copy(content = truncateMiddle(current.content, 1))
            return if (fits(base + msg, reserve)) base + msg else listOf(msg)
        }
        var lo = 0
        var hi = current.content.length
        var best = 0
        while (lo <= hi) {
            val mid = (lo + hi) / 2
            val candidate = system + current.copy(content = truncateMiddle(current.content, mid))
            if (fits(candidate, reserve)) { best = mid; lo = mid + 1 } else { hi = mid - 1 }
        }
        val result = system + current.copy(content = truncateMiddle(current.content, best))
        return if (fits(result, reserve)) result else listOf(current.copy(content = truncateMiddle(current.content, 0)))
    }

    private suspend fun hardCompressSystem(
        system: List<NativeEngine.Message>,
        reserve: Int,
    ): List<NativeEngine.Message> {
        val content = system.joinToString("\n") { it.content }
        var lo = 0
        var hi = content.length
        var best = 0
        while (lo <= hi) {
            val mid = (lo + hi) / 2
            val candidate = listOf(NativeEngine.Message("system", truncateMiddle(content, mid)))
            if (fits(candidate, reserve)) { best = mid; lo = mid + 1 } else { hi = mid - 1 }
        }
        val result = listOf(NativeEngine.Message("system", truncateMiddle(content, best)))
        // Never empty: if even the shortest system message does not fit, the native
        // trim-to-fit is the backstop, not a silent empty prompt.
        return if (fits(result, reserve)) result else listOf(NativeEngine.Message("system", ""))
    }

    private fun truncateMiddle(text: String, maxChars: Int): String {
        if (maxChars >= text.length) return text
        if (maxChars <= 0) return ""
        if (maxChars < 16) return text.take(maxChars)
        val marker = "\n...[compressed]...\n"
        if (maxChars <= marker.length + 4) return text.take(maxChars)
        val body = maxChars - marker.length
        val head = body * 2 / 3
        val tail = body - head
        return text.take(head) + marker + text.takeLast(tail)
    }

    private fun summaryMessage(content: String): NativeEngine.Message =
        NativeEngine.Message(
            "system",
            "Summary of earlier conversation (lossy; older verbatim turns removed):\n${content.trim()}",
        )

    private companion object {
        const val RECENT_PRIOR_MESSAGES = 4
        const val SUMMARY_OVERHEAD_RESERVE = 256
    }
}
