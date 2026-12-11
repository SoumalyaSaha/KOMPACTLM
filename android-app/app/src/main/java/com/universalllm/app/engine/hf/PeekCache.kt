package com.universalllm.app.engine.hf

import com.universalllm.app.engine.Json
import com.universalllm.app.engine.JsonValue
import com.universalllm.app.engine.gguf.GgufInfo
import com.universalllm.app.engine.gguf.GgufInspector
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * Cache for remote GGUF headers (§8: "cache results by repo+file+etag").
 *
 * The key is the LFS SHA-256 when the repo publishes one — a content hash is a stronger cache
 * key than an ETag, because the file cannot change without the key changing. Non-LFS files fall
 * back to repo+path+size.
 */
fun peekKey(repoId: String, path: String, sha256: String?, sizeBytes: Long): String =
    "${sha256 ?: "size:$sizeBytes"}|$repoId|$path"

interface PeekCache {
    fun get(key: String): GgufInfo?
    fun put(key: String, info: GgufInfo)
}

/** Bounded LRU, enough for a browsing session. */
class MemoryPeekCache(private val maxEntries: Int = 128) : PeekCache {
    private val entries = object : LinkedHashMap<String, GgufInfo>(16, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, GgufInfo>?): Boolean =
            size > maxEntries
    }

    @Synchronized
    override fun get(key: String): GgufInfo? = entries[key]

    @Synchronized
    override fun put(key: String, info: GgufInfo) {
        entries[key] = info
    }

    @Synchronized
    fun size(): Int = entries.size

    @Synchronized
    fun snapshot(): Map<String, GgufInfo> = LinkedHashMap(entries)
}

/**
 * Survives app restarts, so reopening a model's detail panel does not re-fetch headers.
 *
 * Corrupt or unreadable files are discarded rather than crashing the Explore tab. Writes are
 * atomic (temp + rename) for the same reason the planner's bench cache is.
 */
class DiskPeekCache(private val file: File, private val maxEntries: Int = 256) : PeekCache {
    private val entries = LinkedHashMap<String, GgufInfo>()

    init {
        load()
    }

    @Synchronized
    override fun get(key: String): GgufInfo? {
        val value = entries.remove(key) ?: return null
        entries[key] = value // refresh LRU order
        return value
    }

    @Synchronized
    override fun put(key: String, info: GgufInfo) {
        entries.remove(key)
        entries[key] = info
        while (entries.size > maxEntries) {
            val eldest = entries.keys.firstOrNull() ?: break
            entries.remove(eldest)
        }
        save()
    }

    @Synchronized
    fun size(): Int = entries.size

    private fun load() {
        if (!file.isFile) return
        try {
            val json = Json.parse(file.readText())
            val map = (json.field("entries") as? JsonValue.Obj)?.entries ?: return
            for ((key, value) in map) {
                GgufInspector.fromJson(value)?.let { entries[key] = it }
            }
        } catch (_: Exception) {
            file.delete()
        }
    }

    private fun save() {
        try {
            file.parentFile?.mkdirs()
            val body = entries.entries.joinToString(",") { (key, info) ->
                Json.quote(key) + ":" + GgufInspector.toJson(info)
            }
            val text = "{\"v\":1,\"entries\":{$body}}"
            val temp = File(file.parentFile, "${file.name}.tmp")
            temp.writeText(text)
            Files.move(
                temp.toPath(),
                file.toPath(),
                StandardCopyOption.ATOMIC_MOVE,
                StandardCopyOption.REPLACE_EXISTING,
            )
        } catch (_: Exception) {
            // A cache that cannot be written is not an error; the next run re-peeks.
        }
    }
}
