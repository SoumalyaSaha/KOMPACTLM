package com.universalllm.app.engine.gguf

import com.universalllm.app.engine.Json
import com.universalllm.app.engine.JsonValue
import java.io.File
import java.io.RandomAccessFile
import kotlin.math.max
import kotlin.math.min

/**
 * Local GGUF inspection (BUILD_SPEC §6.1, §7 `inspectLocal`).
 *
 * Route B keeps this in Kotlin: it only reads bytes and never touches llama.cpp, so it can run
 * while no model is loaded and can be unit-tested with byte fixtures.
 */
object GgufInspector {

    /** The HTTP header-peek cap in §8; a header larger than this is treated as broken. */
    const val MAX_HEADER_BYTES: Long = 64L * 1024 * 1024

    private const val INITIAL_READ = 1L * 1024 * 1024
    private val SHARD_NAME = Regex("""^(.*)-(\d{5})-of-(\d{5})\.gguf$""", RegexOption.IGNORE_CASE)

    class InspectException(message: String) : RuntimeException(message)

    fun inspectFile(path: String): GgufInfo {
        val file = File(path)
        if (!file.isFile) throw InspectException("not a file: $path")
        val fileSize = file.length()
        if (fileSize < 8) throw InspectException("file too small to be GGUF: $fileSize bytes")

        RandomAccessFile(file, "r").use { raf ->
            var want = min(INITIAL_READ, fileSize)
            while (true) {
                val buffer = ByteArray(want.toInt())
                raf.seek(0)
                raf.readFully(buffer)

                when (val result = GgufParser.parsePrefix(buffer, fileSize)) {
                    is ParseResult.Ok -> return withShards(result.info, file)
                    is ParseResult.NeedMore -> {
                        if (result.atLeast > MAX_HEADER_BYTES) {
                            throw InspectException(
                                "GGUF header needs ${result.atLeast} bytes, over the " +
                                    "${MAX_HEADER_BYTES} byte cap"
                            )
                        }
                        val next = min(max(want * 2, result.atLeast), MAX_HEADER_BYTES)
                        if (next <= want) {
                            throw InspectException("parser made no progress at $want bytes")
                        }
                        want = min(next, fileSize)
                    }
                    is ParseResult.Error -> throw InspectException(
                        "not a valid GGUF header: ${result.message} (at ${result.atOffset})"
                    )
                }
            }
        }
    }

    /**
     * Detects `name-00001-of-00002.gguf` and fills [GgufInfo.totalModelBytes], [shardIndex],
     * [shardCount] by summing the sibling files.
     */
    fun withShards(info: GgufInfo, file: File): GgufInfo {
        val match = SHARD_NAME.matchEntire(file.name) ?: return info.copy(totalModelBytes = info.fileSize)
        val base = match.groupValues[1]
        val index = match.groupValues[2].toIntOrNull()?.minus(1) ?: return info
        val count = match.groupValues[3].toIntOrNull() ?: return info
        if (count <= 1 || index < 0 || index >= count) return info.copy(totalModelBytes = info.fileSize)

        val siblings = file.parentFile?.listFiles()?.filter { sibling ->
            val m = SHARD_NAME.matchEntire(sibling.name) ?: return@filter false
            m.groupValues[1] == base && m.groupValues[3] == match.groupValues[3]
        }.orEmpty()

        val total = if (siblings.size == count) siblings.sumOf { it.length() } else info.fileSize
        return info.copy(totalModelBytes = total, shardIndex = index, shardCount = count)
    }

    fun toJson(info: GgufInfo): String {
        val tensorJson = info.tensors.map { tensor ->
            mapOf(
                "name" to tensor.name,
                "type" to tensor.type,
                "offset" to tensor.offset,
                "size" to tensor.size,
                "dims" to tensor.dims,
                "cls" to Classifier.classifyTensor(tensor.name).name,
            )
        }
        val bytesByClass = Classifier.bytesByClass(info).entries.associate { it.key.name to it.value }

        return Json.obj(
            "v" to 1,
            "ok" to true,
            "version" to info.version,
            "arch" to info.arch,
            "name" to info.name,
            "fileType" to info.fileType,
            "alignment" to info.alignment,
            "dataStart" to info.dataStart,
            "fileSize" to info.fileSize,
            "totalModelBytes" to info.totalModelBytes,
            "shardIndex" to info.shardIndex,
            "shardCount" to info.shardCount,
            "tensorCount" to info.tensorCount,
            "kvCount" to info.kvCount,
            "tensorBytes" to info.tensorBytes,
            "blockCount" to info.blockCount,
            "embeddingLength" to info.embeddingLength,
            "headCount" to info.headCount,
            "headCountKv" to info.headCountKv,
            "headCountKvIsArray" to info.headCountKvIsArray,
            "keyLength" to info.effectiveKeyLength(),
            "valueLength" to info.effectiveValueLength(),
            "contextLength" to info.contextLength,
            "expertCount" to info.expertCount,
            "expertUsedCount" to info.expertUsedCount,
            "slidingWindow" to info.slidingWindow,
            "hasChatTemplate" to info.hasChatTemplate,
            "tokenizerModel" to info.tokenizerModel,
            "modelClass" to Classifier.classifyModel(info).name,
            "bytesByClass" to bytesByClass,
            "tensors" to tensorJson,
        )
    }

    /**
     * Rebuilds a [GgufInfo] from [toJson] output.
     *
     * Needed because the §7 surface is string-in/string-out: the planner is handed the JSON the
     * inspector produced, not a live object. Unknown extra fields (`modelClass`, `bytesByClass`)
     * are ignored on purpose, so an older parser can still read a newer payload.
     */
    fun fromJson(json: JsonValue): GgufInfo? {
        if (!json.bool("ok", false)) return null

        val tensors = json.arr("tensors").mapNotNull { tensor ->
            val name = tensor.str("name")
            if (name.isEmpty()) return@mapNotNull null
            GgufTensor(
                name = name,
                dims = tensor.arr("dims").map { it.longOrNull() ?: 0L },
                type = tensor.int("type"),
                offset = tensor.long("offset"),
                size = tensor.long("size"),
            )
        }

        val headCountKv = json.arr("headCountKv")
            .map { it.intOrNull() ?: 0 }
            .takeIf { it.isNotEmpty() }

        return GgufInfo(
            version = json.int("version"),
            arch = json.str("arch").takeIf { it.isNotEmpty() },
            name = json.str("name").takeIf { it.isNotEmpty() },
            fileType = json.field("fileType")?.intOrNull(),
            alignment = json.int("alignment", 32),
            dataStart = json.long("dataStart"),
            fileSize = json.long("fileSize"),
            tensorCount = json.int("tensorCount", tensors.size),
            kvCount = json.int("kvCount"),
            tensors = tensors,
            blockCount = json.field("blockCount")?.intOrNull(),
            embeddingLength = json.field("embeddingLength")?.intOrNull(),
            headCount = json.field("headCount")?.intOrNull(),
            headCountKv = headCountKv,
            headCountKvIsArray = json.bool("headCountKvIsArray", headCountKv != null),
            keyLength = json.field("keyLength")?.intOrNull(),
            valueLength = json.field("valueLength")?.intOrNull(),
            contextLength = json.field("contextLength")?.intOrNull(),
            expertCount = json.field("expertCount")?.intOrNull(),
            expertUsedCount = json.field("expertUsedCount")?.intOrNull(),
            slidingWindow = json.field("slidingWindow")?.intOrNull(),
            hasChatTemplate = json.bool("hasChatTemplate"),
            tokenizerModel = json.str("tokenizerModel").takeIf { it.isNotEmpty() },
            totalModelBytes = json.long("totalModelBytes", json.long("fileSize")),
            shardIndex = json.field("shardIndex")?.intOrNull(),
            shardCount = json.field("shardCount")?.intOrNull(),
        )
    }
}
