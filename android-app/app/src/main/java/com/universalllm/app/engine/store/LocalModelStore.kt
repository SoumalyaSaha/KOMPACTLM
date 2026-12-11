package com.universalllm.app.engine.store

import com.universalllm.app.engine.Json
import com.universalllm.app.engine.JsonValue
import com.universalllm.app.engine.contract.LocalModel
import com.universalllm.app.engine.util.Quant
import com.universalllm.app.engine.util.RelativeTime
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * The Library tab's backing store (BUILD_SPEC §9): GGUFs in one directory plus a tiny index.
 *
 * The index only remembers `lastUsed` per file. Everything else is derived from the file on
 * disk, so a model copied in by `adb` (or the SAF importer) shows up without a database.
 *
 * Split models are presented as their first shard, with the size of the whole set, and deleting
 * that row deletes every shard and any `.part` leftovers.
 */
class LocalModelStore(val dir: File) {

    private val indexFile = File(dir, INDEX_NAME)
    private val lock = Any()

    fun ensureDir(): Boolean = dir.isDirectory || dir.mkdirs()

    fun list(nowEpochMs: Long = System.currentTimeMillis()): List<LocalModel> {
        if (!ensureDir()) return emptyList()
        val files = dir.listFiles()?.filter { it.isFile && it.name.endsWith(".gguf", true) }
            ?: return emptyList()
        val index = loadIndex()

        val models = ArrayList<LocalModel>()
        for (file in files.sortedBy { it.name }) {
            if (Quant.isShardTail(file.name)) continue
            val shard = Quant.shardInfo(file.name)
            val size = if (shard == null) file.length() else {
                shardSiblings(file, shard.first, shard.third).sumOf { it.length() }
            }
            val lastUsed = index[file.name] ?: 0L
            models += LocalModel(
                name = Quant.displayName(file.name),
                path = file.absolutePath,
                sizeBytes = size,
                quant = Quant.fromFileName(file.name),
                format = "GGUF",
                lastUsedAgo = if (lastUsed <= 0L) "never" else RelativeTime.ago(lastUsed, nowEpochMs),
            )
        }
        return models.sortedWith(
            compareByDescending<LocalModel> { index[File(it.path).name] ?: 0L }
                .thenBy { it.name.lowercase() },
        )
    }

    /** Called by the engine's load path so the Library can sort by recent use. */
    fun recordUse(path: String, nowEpochMs: Long = System.currentTimeMillis()) = synchronized(lock) {
        val name = File(path).name
        if (name.isBlank()) return@synchronized
        val index = loadIndex()
        index[name] = nowEpochMs
        saveIndex(index)
    }

    /**
     * Deletes the model, all of its shards and any partial download. Returns true when at least
     * one file was removed.
     */
    fun delete(path: String): Boolean = synchronized(lock) {
        val file = File(path)
        val shard = Quant.shardInfo(file.name)
        val victims = if (shard == null) listOf(file) else shardSiblings(file, shard.first, shard.third)
        var removed = false
        for (victim in victims) {
            removed = victim.delete() || removed
            File(victim.parentFile, victim.name + ".part").delete()
        }
        if (removed) {
            val index = loadIndex()
            victims.forEach { index.remove(it.name) }
            saveIndex(index)
        }
        removed
    }

    private fun shardSiblings(file: File, base: String, count: Int): List<File> =
        (1..count).map { index ->
            File(file.parentFile, String.format("%s-%05d-of-%05d.gguf", base, index, count))
        }.filter { it.isFile }

    private fun loadIndex(): MutableMap<String, Long> {
        if (!indexFile.isFile) return LinkedHashMap()
        return try {
            val json = Json.parse(indexFile.readText())
            val out = LinkedHashMap<String, Long>()
            val files = (json.field("files") as? JsonValue.Obj)?.entries ?: return out
            for ((name, value) in files) {
                value.longOrNull()?.let { out[name] = it }
            }
            out
        } catch (_: Exception) {
            LinkedHashMap()
        }
    }

    private fun saveIndex(index: Map<String, Long>) {
        try {
            ensureDir()
            val body = index.entries.joinToString(",") { (name, at) ->
                Json.quote(name) + ":" + at
            }
            val text = "{\"v\":1,\"files\":{$body}}"
            val temp = File(dir, "$INDEX_NAME.tmp")
            temp.writeText(text)
            Files.move(
                temp.toPath(),
                indexFile.toPath(),
                StandardCopyOption.ATOMIC_MOVE,
                StandardCopyOption.REPLACE_EXISTING,
            )
        } catch (_: Exception) {
            // Losing "last used" is cosmetic; never fail a load or delete because of it.
        }
    }

    private companion object {
        const val INDEX_NAME = ".ullm-models.json"
    }
}
