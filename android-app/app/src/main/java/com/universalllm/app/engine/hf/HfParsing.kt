package com.universalllm.app.engine.hf

import com.universalllm.app.engine.JsonValue
import com.universalllm.app.engine.contract.ModelSummary
import com.universalllm.app.engine.util.Quant
import com.universalllm.app.engine.util.RelativeTime

/**
 * Pure parsing of the three Hugging Face JSON shapes this app uses (BUILD_SPEC §8):
 *
 *   * `GET /api/models?search=…` → search rows,
 *   * `GET /api/models/{id}`      → repo metadata,
 *   * `GET /api/models/{id}/tree/main?recursive=true` → files, sizes, LFS hashes.
 *
 * Everything here is a pure function over [JsonValue] so it is covered by host tests with
 * recorded payloads; [HfClient] only adds HTTP and error mapping.
 */

/** One file from the tree API. [sha256] is `lfs.oid` and is null for non-LFS files. */
data class HfTreeFile(
    val path: String,
    val sizeBytes: Long,
    val sha256: String?,
)

/** The subset of `/api/models/{id}` the detail panel needs. */
data class HfRepoInfo(
    val repoId: String,
    val description: String,
    val tags: List<String>,
    val pipelineTag: String?,
    val gated: Boolean,
    val parametersHint: String?,
    val downloads: Long,
    val likes: Int,
    val updatedIso: String?,
    val license: String?,
)

data class HfSearchItem(
    val repoId: String,
    val downloads: Long,
    val likes: Int,
    val updatedIso: String?,
    val description: String,
    val tags: List<String> = emptyList(),
    val pipelineTag: String? = null,
)

object HfParsing {

    /** Quants worth recommending first, best general-purpose trade-off at the front. */
    private val RECOMMENDED_QUANTS = listOf(
        "Q4_K_M", "IQ4_XS", "Q4_K_S", "Q5_K_M", "Q3_K_M", "Q8_0", "Q6_K", "F16",
    )

    private val PARAMETERS = Regex("""(?i)(\d+(?:\.\d+)?)([bm])(?![A-Za-z0-9])""")

    private val KNOWN_ARCHES = listOf(
        "qwen3", "qwen2", "llama", "mistral", "gemma", "phi3", "phi", "deepseek2",
        "starcoder2", "command-r", "falcon", "mamba", "rwkv",
    )

    /** Tag aliases → the one-line capability subtitle used when the card has no description. */
    private val CAPABILITY_LABELS = listOf(
        "text-generation" to "Text generation",
        "conversational" to "Chat",
        "chat" to "Chat",
        "tool-use" to "Tool use",
        "function-calling" to "Tool use",
        "code" to "Code",
        "math" to "Math",
        "reasoning" to "Reasoning",
        "multilingual" to "Multilingual",
        "vision" to "Vision",
        "image-text-to-text" to "Vision",
    )

    fun parseSearch(json: JsonValue): List<HfSearchItem> {
        // The search endpoint returns an array; tolerate an object wrapper as well so a proxy
        // that adds pagination metadata does not break the Explore tab.
        val items = when (json) {
            is JsonValue.Arr -> json.items
            else -> json.arr("models")
        }
        return items.mapNotNull { entry ->
            val id = entry.str("id").ifEmpty { entry.str("modelId") }
            if (id.isBlank()) return@mapNotNull null
            HfSearchItem(
                repoId = id,
                downloads = entry.long("downloads"),
                likes = entry.int("likes"),
                updatedIso = entry.str("lastModified").ifEmpty { entry.str("updatedAt") }
                    .ifEmpty { null },
                description = cleanDescription(entry),
                tags = entry.arr("tags").mapNotNull { it.stringOrNull() },
                pipelineTag = entry.str("pipeline_tag").ifEmpty { null },
            )
        }
    }

    fun parseRepo(json: JsonValue, repoId: String): HfRepoInfo? {
        val id = json.str("id").ifEmpty { json.str("modelId") }.ifEmpty { repoId }
        if (id.isBlank()) return null
        val card = json.field("cardData")
        val tags = json.arr("tags").mapNotNull { it.stringOrNull() }
        val safetensorsTotal = json.field("safetensors")?.field("total")?.longOrNull()

        return HfRepoInfo(
            repoId = id,
            description = cleanDescription(json).ifEmpty { card?.str("description").orEmpty() },
            tags = tags,
            pipelineTag = json.str("pipeline_tag").ifEmpty { null },
            gated = when (val gated = json.field("gated")) {
                is JsonValue.Bool -> gated.value
                is JsonValue.Str -> gated.value.isNotEmpty() && gated.value != "false"
                else -> false
            },
            parametersHint = card?.str("parameters")?.ifEmpty { null }
                ?: safetensorsTotal?.let { formatParameterCount(it) },
            downloads = json.long("downloads"),
            likes = json.int("likes"),
            updatedIso = json.str("lastModified").ifEmpty { json.str("updatedAt") }.ifEmpty { null },
            license = card?.str("license")?.ifEmpty { null }
                ?: tags.firstOrNull { it.startsWith("license:") }?.removePrefix("license:"),
        )
    }

    /** Tree entries that are actual files, with the LFS SHA-256 when the repo provides one. */
    fun parseTree(json: JsonValue): List<HfTreeFile> =
        json.arr("files").ifEmpty { if (json is JsonValue.Arr) json.items else emptyList() }
            .mapNotNull { entry ->
                if (entry.str("type") != "file") return@mapNotNull null
                val path = entry.str("path")
                if (path.isBlank()) return@mapNotNull null
                val sha = entry.field("lfs")?.field("oid")?.stringOrNull()
                    ?.takeIf { it.length == 64 }
                HfTreeFile(path = path, sizeBytes = entry.long("size"), sha256 = sha)
            }

    fun toSummary(item: HfSearchItem, nowEpochMs: Long = System.currentTimeMillis()): ModelSummary =
        ModelSummary(
            repoId = item.repoId,
            name = item.repoId.substringAfterLast('/'),
            description = item.description.ifEmpty { describe(item) },
            downloads = item.downloads,
            stars = item.likes,
            updatedAgo = item.updatedIso
                ?.let { RelativeTime.parseIsoToEpochMs(it) }
                ?.let { RelativeTime.ago(it, nowEpochMs) }
                ?: "unknown",
            staffPick = StaffPicks.isStaffPick(item.repoId),
            capabilities = capabilityLabels(item.tags + listOfNotNull(item.pipelineTag)),
        )

    /**
     * The search endpoint does not return `cardData`, so most rows have no description even
     * with `full=true` (verified against the live API). Rather than show a blank line, derive
     * a short honest subtitle from the capability tags the API does return.
     */
    /** Capability labels for a set of tags, e.g. ["Vision", "Reasoning"]. */
    fun capabilityLabels(tags: List<String>): List<String> {
        val haystack = tags.map { it.lowercase() }.toSet()
        val labels = LinkedHashSet<String>()
        CAPABILITY_LABELS.forEach { (tag, label) -> if (tag in haystack) labels += label }
        return labels.toList()
    }

    fun describe(item: HfSearchItem): String {
        val haystack = (item.tags + listOfNotNull(item.pipelineTag))
            .map { it.lowercase() }
            .toSet()
        val labels = LinkedHashSet<String>()
        CAPABILITY_LABELS.forEach { (tag, label) -> if (tag in haystack) labels += label }
        return if (labels.isEmpty()) "GGUF model" else labels.joinToString(" · ")
    }

    /**
     * "135M params", "7B params", or "unknown".
     *
     * GGUF carries no parameter count, so this comes from the card's `parameters` hint, the
     * safetensors total when the repo also ships safetensors, or a filename token. It is a
     * display hint, not a planner input.
     */
    fun parametersLabel(repoId: String, info: HfRepoInfo, fileNames: List<String>): String {
        info.parametersHint?.let { return it }
        val haystack = (listOf(repoId) + fileNames).joinToString(" ")
        val match = PARAMETERS.findAll(haystack).lastOrNull() ?: return "unknown"
        val value = match.groupValues[1]
        val unit = match.groupValues[2].uppercase()
        return "$value$unit params"
    }

    /** From the GGUF header when one was peeked, otherwise from repo tags. */
    fun architecture(peekedArch: String?, info: HfRepoInfo, repoId: String): String {
        if (!peekedArch.isNullOrBlank()) return peekedArch
        val haystack = (info.tags + repoId).joinToString(" ").lowercase()
        return KNOWN_ARCHES.firstOrNull { haystack.contains(it) } ?: "unknown"
    }

    fun capabilities(info: HfRepoInfo, repoId: String): List<String> {
        val tags = (info.tags + repoId).joinToString(" ").lowercase()
        val out = LinkedHashSet<String>()
        if ("conversational" in tags || "chat" in tags) out += "Chat"
        if (info.pipelineTag == "text-generation" || "text-generation" in tags) out += "Text generation"
        if ("tool-use" in tags || "function-calling" in tags || "tool_calling" in tags) out += "Tool use"
        if ("image-text-to-text" in tags || "vision" in tags) out += "Vision"
        if ("reasoning" in tags) out += "Reasoning"
        if ("coder" in tags || "code" in tags) out += "Code"
        return out.toList()
    }

    fun formats(files: List<HfTreeFile>): List<String> {
        val out = LinkedHashSet<String>()
        if (files.any { it.path.endsWith(".gguf", true) }) out += "GGUF"
        if (files.any { it.path.endsWith(".safetensors", true) }) out += "Safetensors"
        if (files.any { it.path.endsWith(".onnx", true) }) out += "ONNX"
        return out.toList()
    }

    /** Prism ML / organization avatar from a Hugging Face org page; `cdn-avatars`, not model `og:image`. */
    fun companyImageUrl(html: String): String? {
        val avatar = Regex(
            """(?is)<img\b[^>]*\bsrc="(https://cdn-avatars\.huggingface\.co/[^"]+)"[^>]*>""",
        ).find(html)?.groupValues?.get(1)
        if (avatar != null) return avatar
        return Regex(
            """(?is)<img\b[^>]*\bsrc="(https://cdn-thumbnails\.huggingface\.co/[^"]+)"[^>]*>""",
        ).find(html)?.groupValues?.get(1)
    }

    /**
     * The recommended option: the first available quant in preference order.
     *
     * Device-independent on purpose - the *fit* badge is the device-specific signal, while the
     * recommendation is the standard quality/size trade-off users expect.
     */
    fun recommendedQuant(quants: List<String>): String? =
        RECOMMENDED_QUANTS.firstOrNull { want -> quants.any { it.equals(want, true) } }

    /**
     * Given the tree and a chosen file, returns the shard set in order, starting at shard 1.
     *
     * `*-00001-of-00003.gguf` cannot be loaded alone, so choosing any shard downloads the whole
     * set sequentially (§8). A single-file choice returns just that file.
     */
    fun shardSet(tree: List<HfTreeFile>, chosenPath: String): List<HfTreeFile> {
        val chosen = tree.firstOrNull { it.path == chosenPath } ?: return emptyList()
        val shard = Quant.shardInfo(chosenPath.removePrefix("/")) ?: return listOf(chosen)
        val (base, _, count) = shard
        val set = tree.filter { candidate ->
            val info = Quant.shardInfo(candidate.path) ?: return@filter false
            info.first == base && info.third == count
        }.sortedBy { Quant.shardInfo(it.path)?.second ?: 0 }
        return if (set.size == count) set else listOf(chosen)
    }

    /** A display row: a single GGUF, or a split set represented by its first shard. */
    data class ShardGroup(
        val firstPath: String,
        val totalBytes: Long,
        val shardCount: Int,
        /** Present shards, in order. May be fewer than [shardCount] if the tree is incomplete. */
        val files: List<HfTreeFile>,
    )

    /**
     * Collapses `*-0000N-of-0000M.gguf` sets into one row so the detail panel does not list
     * three rows for one model. A set with a missing shard is still reported (with its known
     * total) so the UI can show it rather than hiding files.
     */
    fun shardGroups(ggufs: List<HfTreeFile>): List<ShardGroup> {
        val groups = LinkedHashMap<String, MutableList<HfTreeFile>>()
        for (file in ggufs) {
            val shard = Quant.shardInfo(file.path)
            val key = if (shard == null) "single:${file.path}" else "set:${shard.first}:${shard.third}"
            groups.getOrPut(key) { ArrayList() } += file
        }

        return groups.values.map { files ->
            val shard = Quant.shardInfo(files.first().path)
            if (shard == null) {
                ShardGroup(
                    firstPath = files.first().path,
                    totalBytes = files.first().sizeBytes,
                    shardCount = 1,
                    files = files,
                )
            } else {
                val ordered = files.sortedBy { Quant.shardInfo(it.path)?.second ?: 0 }
                val first = ordered.firstOrNull { Quant.shardInfo(it.path)?.second == 1 }
                    ?: ordered.first()
                ShardGroup(
                    firstPath = first.path,
                    totalBytes = ordered.sumOf { it.sizeBytes },
                    shardCount = shard.third,
                    files = ordered,
                )
            }
        }
    }

    private fun cleanDescription(entry: JsonValue): String {
        val raw = entry.field("cardData")?.str("description").orEmpty()
        return raw
            .replace("\r", " ")
            .replace("\n", " ")
            .trim()
            .take(280)
    }

    private fun formatParameterCount(total: Long): String {
        val billions = total / 1_000_000_000.0
        if (billions >= 1.0) {
            val rounded = if (billions >= 10) String.format("%.0f", billions) else String.format("%.1f", billions)
            return "${rounded.removeSuffix(".0")}B params"
        }
        val millions = total / 1_000_000.0
        val rounded = if (millions >= 10) String.format("%.0f", millions) else String.format("%.1f", millions)
        return "${rounded.removeSuffix(".0")}M params"
    }
}

/**
 * Staff-pick curation is app content, not engine logic; it lives here so the search rows can
 * carry the flag without the UI track touching the engine. The set is intentionally empty until
 * that list is supplied — a fabricated list would be worse than no badge.
 */
object StaffPicks {
    val repoIds: Set<String> = emptySet()
    fun isStaffPick(repoId: String): Boolean = repoId in repoIds
}
