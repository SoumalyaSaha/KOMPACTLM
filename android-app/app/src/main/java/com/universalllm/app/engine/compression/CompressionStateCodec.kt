package com.universalllm.app.engine.compression

import java.util.Base64

/**
 * Text codec for [PersistedCompressionState] (Pillar 3 spec 10.3).
 *
 * Line-oriented, Base64 for every free-form string, numbers as decimal text. The caller
 * writes it atomically (temp file, fsync, rename) next to the conversation. Decoding is
 * total: a malformed line yields [CompressionFailure]-free defaults only where a default is
 * safe, and a missing required header throws [IllegalArgumentException] so a corrupt file is
 * never silently mistaken for an empty memory.
 */
object CompressionStateCodec {

    private fun b64(s: String): String = Base64.getEncoder().encodeToString(s.toByteArray(Charsets.UTF_8))
    private fun unb64(s: String): String = String(Base64.getDecoder().decode(s), Charsets.UTF_8)

    fun encode(state: PersistedCompressionState): String {
        val sb = StringBuilder()
        sb.append("format=ullm-compression-state-v1\n")
        sb.append("version=${state.version}\n")
        sb.append("generation=${state.generation}\n")
        sb.append("compressorVersion=${state.compressorVersion}\n")
        sb.append("cueTableVersion=${state.cueTableVersion}\n")
        sb.append("hashSeed=${state.hashSeed}\n")
        sb.append("indexedUnits=${state.indexedUnits}\n")
        sb.append("retainedFrom=${state.retainedFromTurnId ?: -1}\n")
        sb.append("tokeniserId=${state.tokeniserId?.let { b64(it) } ?: "-"}\n")
        sb.append("cacheInvalid=${state.cacheInvalid}\n")
        sb.append("evicted=${state.evictedRanges.joinToString(";") { "${it.first}-${it.last}" }}\n")

        val block = state.block
        if (block != null) {
            sb.append("block.version=${block.version}\n")
            sb.append("block.generation=${block.generation}\n")
            sb.append("block.renderedTokens=${block.renderedTokens}\n")
            sb.append("block.rendered=${b64(block.renderedText)}\n")
            sb.append("block.retainedFrom=${block.retainedFromTurnId ?: -1}\n")
            sb.append("block.evicted=${block.evictedTurnRange?.let { "${it.first}-${it.last}" } ?: "-"}\n")
            for (item in block.items) {
                sb.append("item=")
                    .append(item.id).append('|')
                    .append(item.section.name).append('|')
                    .append(b64(item.text)).append('|')
                    .append(item.sourceTurnIds.joinToString(",")).append('|')
                    .append(item.firstSeenTurnId).append('|')
                    .append(item.lastSeenTurnId).append('|')
                    .append(item.introducedGeneration).append('|')
                    .append(item.lastConfirmedGeneration).append('|')
                    .append(item.supersededByItemId ?: -1).append('|')
                    .append(item.score).append('\n')
            }
        }
        sb.append("dict=${b64(state.dictionary.joinToString("\n"))}\n")
        sb.append("df=${state.documentFrequencies.joinToString(",")}\n")
        return sb.toString()
    }

    fun decode(text: String): PersistedCompressionState {
        val map = LinkedHashMap<String, String>()
        val items = ArrayList<MemoryItem>()
        for (line in text.lineSequence()) {
            if (line.isBlank()) continue
            if (line.startsWith("item=")) {
                val p = line.removePrefix("item=").split('|')
                require(p.size == 10) { "malformed memory item" }
                items.add(
                    MemoryItem(
                        id = p[0].toLong(),
                        section = MemorySection.valueOf(p[1]),
                        text = unb64(p[2]),
                        sourceTurnIds = p[3].split(',').filter { it.isNotEmpty() }.map { it.toLong() },
                        firstSeenTurnId = p[4].toLong(),
                        lastSeenTurnId = p[5].toLong(),
                        introducedGeneration = p[6].toInt(),
                        lastConfirmedGeneration = p[7].toInt(),
                        supersededByItemId = p[8].toLong().takeIf { it >= 0 },
                        score = p[9].toDouble(),
                    ),
                )
                continue
            }
            val eq = line.indexOf('=')
            if (eq > 0) map[line.substring(0, eq)] = line.substring(eq + 1)
        }
        require(map["format"] == "ullm-compression-state-v1") { "not a compression state file" }

        fun long(key: String, def: Long = -1L) = map[key]?.toLongOrNull() ?: def
        fun int(key: String, def: Int = 0) = map[key]?.toIntOrNull() ?: def
        fun bool(key: String) = map[key] == "true"

        val block = if (map.containsKey("block.rendered")) {
            MemoryBlock(
                version = int("block.version", 1),
                generation = int("block.generation"),
                renderedText = unb64(map.getValue("block.rendered")),
                renderedTokens = int("block.renderedTokens"),
                items = items,
                evictedTurnRange = parseRange(map["block.evicted"]),
                retainedFromTurnId = long("block.retainedFrom").takeIf { it >= 0 },
            )
        } else {
            items.clear()
            null
        }
        return PersistedCompressionState(
            version = int("version", 1),
            generation = int("generation"),
            block = block,
            retainedFromTurnId = long("retainedFrom").takeIf { it >= 0 },
            evictedRanges = map["evicted"].orEmpty().split(';').mapNotNull { parseRange(it) },
            compressorVersion = int("compressorVersion"),
            cueTableVersion = int("cueTableVersion"),
            hashSeed = long("hashSeed"),
            dictionary = unb64(map["dict"].orEmpty()).split('\n').filter { it.isNotEmpty() },
            documentFrequencies = map["df"].orEmpty().split(',').filter { it.isNotEmpty() }.map { it.toInt() },
            indexedUnits = int("indexedUnits"),
            tokeniserId = map["tokeniserId"]?.takeIf { it != "-" }?.let { unb64(it) },
            cacheInvalid = bool("cacheInvalid"),
        )
    }

    private fun parseRange(text: String?): LongRange? {
        if (text == null || text == "-") return null
        val dash = text.indexOf('-', 1)
        if (dash <= 0) return null
        val a = text.substring(0, dash).toLongOrNull() ?: return null
        val b = text.substring(dash + 1).toLongOrNull() ?: return null
        return a..b
    }
}
