package com.universalllm.app.engine.gguf

import java.nio.charset.StandardCharsets

/**
 * Incremental GGUF header parser (BUILD_SPEC §6.1).
 *
 * The caller feeds whatever prefix of the file it currently has. The parser returns either
 * [ParseResult.Ok], [ParseResult.NeedMore] (with the *total* byte count it needs next), or
 * [ParseResult.Error]. It never throws and never reads past [bytes].
 *
 * Format reference: ggml/include/gguf.h at the pinned llama.cpp commit (v1.1.1):
 *   magic "GGUF", u32 version, u64 tensor_count, u64 kv_count, KV pairs, tensor infos,
 *   padding to general.alignment, tensor data.
 *
 * Versions 2 and 3 are accepted (they share this layout).
 */
object GgufParser {

    private const val MAX_STRING_BYTES = 32L * 1024 * 1024
    private const val MAX_TENSORS = 200_000L
    private const val MAX_KV = 500_000L
    private const val MAX_ARRAY_ELEMS = 50_000_000L

    private val MAGIC = byteArrayOf(0x47, 0x47, 0x55, 0x46) // "GGUF"

    /** Architecture keys the planner needs (§6.1). Matched by suffix so the arch name can be anything. */
    private val WANTED_SUFFIXES = arrayOf(
        "block_count",
        "embedding_length",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "attention.value_length",
        "context_length",
        "expert_count",
        "expert_used_count",
        "attention.sliding_window",
    )

    fun parsePrefix(bytes: ByteArray, fileSize: Long): ParseResult {
        val r = Reader(bytes, fileSize)
        return try {
            ParseResult.Ok(parse(r))
        } catch (e: NeedMoreSignal) {
            ParseResult.NeedMore(e.atLeast)
        } catch (e: CorruptSignal) {
            ParseResult.Error(e.message ?: "corrupt GGUF", e.at)
        } catch (e: RuntimeException) {
            ParseResult.Error("malformed GGUF near byte ${r.pos}: ${e.message}", r.pos.toLong())
        }
    }

    private fun parse(r: Reader): GgufInfo {
        r.require(4)
        for (i in MAGIC.indices) {
            if (r.buf[r.pos + i] != MAGIC[i]) {
                throw CorruptSignal("not a GGUF file (bad magic)", r.pos.toLong())
            }
        }
        r.pos += 4

        val version = r.u32()
        if (version != 2L && version != 3L) {
            throw CorruptSignal("unsupported GGUF version $version (need 2 or 3)", r.pos.toLong() - 4)
        }

        val tensorCount = r.u64()
        val kvCount = r.u64()
        if (tensorCount < 0 || tensorCount > MAX_TENSORS) {
            throw CorruptSignal("implausible tensor count $tensorCount", r.pos.toLong())
        }
        if (kvCount < 0 || kvCount > MAX_KV) {
            throw CorruptSignal("implausible kv count $kvCount", r.pos.toLong())
        }

        // ---- KV pairs -------------------------------------------------------------------
        val wanted = HashMap<String, Any?>()
        var hasChatTemplate = false
        var tokenizerModel: String? = null

        var i = 0L
        while (i < kvCount) {
            val key = r.string()
            val type = r.u32().toInt()
            when {
                key == "tokenizer.chat_template" -> {
                    if (type == GGUF_TYPE_STRING) r.string() else skipValue(r, type)
                    hasChatTemplate = true
                }
                key == "tokenizer.ggml.model" -> {
                    tokenizerModel = if (type == GGUF_TYPE_STRING) r.string() else {
                        skipValue(r, type); null
                    }
                }
                key == "general.alignment" -> {
                    // Keep it; it is needed even though it has no arch prefix.
                    wanted[key] = readValue(r, type, store = true)
                }
                key == "general.architecture" || key == "general.name" || key == "general.file_type" ->
                    wanted[key] = readValue(r, type, store = true)
                isWantedArchKey(key) -> wanted[key] = readValue(r, type, store = true)
                else -> skipValue(r, type)
            }
            i++
        }

        // ---- Tensor infos ---------------------------------------------------------------
        val raw = ArrayList<RawTensor>(tensorCount.toInt().coerceAtLeast(0))
        i = 0L
        while (i < tensorCount) {
            val name = r.string()
            val nDims = r.u32()
            if (nDims < 1L || nDims > 8L) {
                throw CorruptSignal("tensor '$name' has $nDims dimensions", r.pos.toLong())
            }
            val dims = ArrayList<Long>(nDims.toInt())
            var d = 0
            while (d < nDims.toInt()) {
                val dim = r.i64()
                if (dim <= 0) throw CorruptSignal("tensor '$name' has non-positive dim $dim", r.pos.toLong())
                dims.add(dim)
                d++
            }
            val type = r.u32().toInt()
            // Range check only: tensor sizes come from the offsets, so any type the pinned
            // ggml defines is acceptable. The pin's enum ends at F8_E4M3 = 43 (COUNT = 44);
            // 41 Q1_0, 42 Q2_0 and 43 F8_E4M3 are used by newer mixes (unsloth UD files).
            if (type !in 0..43) throw CorruptSignal("tensor '$name' has unknown type $type", r.pos.toLong())
            val offset = r.u64()
            if (offset < 0) throw CorruptSignal("tensor '$name' has negative offset", r.pos.toLong())
            raw.add(RawTensor(name, dims, type, offset))
            i++
        }

        if (r.fileSize <= 0) {
            throw CorruptSignal("file size is required to size tensors", r.pos.toLong())
        }

        // ---- Alignment and data start ----------------------------------------------------
        val alignment = (wanted["general.alignment"] as? Long)?.toIntOrNullSane() ?: 32
        if (alignment < 1 || alignment > 1 shl 20 || (alignment and (alignment - 1)) != 0) {
            throw CorruptSignal("invalid general.alignment $alignment", r.pos.toLong())
        }
        val dataStart = alignUp(r.pos.toLong(), alignment.toLong())
        if (dataStart > r.fileSize) {
            throw CorruptSignal("header ($dataStart B) is larger than the file (${r.fileSize} B)", r.pos.toLong())
        }

        // ---- Tensor sizes from offsets (never from a quant-type table) -------------------
        val sorted = raw.sortedBy { it.offset }
        val dataBytes = r.fileSize - dataStart
        var prevEnd = 0L
        val tensors = ArrayList<GgufTensor>(sorted.size)
        for (idx in sorted.indices) {
            val t = sorted[idx]
            if (t.offset < prevEnd) {
                throw CorruptSignal("tensor '${t.name}' overlaps the previous tensor", dataStart + t.offset)
            }
            if (t.offset > dataBytes) {
                throw CorruptSignal("tensor '${t.name}' starts past the data section", dataStart + t.offset)
            }
            prevEnd = t.offset
            val end = if (idx + 1 < sorted.size) sorted[idx + 1].offset else dataBytes
            if (end < t.offset) {
                throw CorruptSignal("tensor '${t.name}' has a negative size", dataStart + t.offset)
            }
            tensors.add(GgufTensor(t.name, t.dims, t.type, t.offset, end - t.offset))
        }

        // ---- Extract the architecture keys ------------------------------------------------
        val arch = wanted["general.architecture"] as? String

        fun archValue(suffix: String): Any? {
            if (arch != null) {
                wanted["$arch.$suffix"]?.let { return it }
            }
            val hit = wanted.entries.firstOrNull { it.key.endsWith(".$suffix") }
            return hit?.value
        }

        val kvValue = archValue("attention.head_count_kv")
        val headCountKvList: List<Int>? = when (kvValue) {
            is Long -> listOfNotNull(kvValue.toIntOrNullSane())
            is List<*> -> kvValue.mapNotNull { (it as? Long)?.toIntOrNullSane() }.takeIf { it.isNotEmpty() }
            else -> null
        }

        return GgufInfo(
            version = version.toInt(),
            arch = arch,
            name = wanted["general.name"] as? String,
            fileType = (wanted["general.file_type"] as? Long)?.toIntOrNullSane(),
            alignment = alignment,
            dataStart = dataStart,
            fileSize = r.fileSize,
            tensorCount = tensorCount.toInt(),
            kvCount = kvCount.toInt(),
            tensors = tensors,
            blockCount = archValue("block_count").asInt(),
            embeddingLength = archValue("embedding_length").asInt(),
            headCount = archValue("attention.head_count").asInt(),
            headCountKv = headCountKvList,
            headCountKvIsArray = kvValue is List<*>,
            keyLength = archValue("attention.key_length").asInt(),
            valueLength = archValue("attention.value_length").asInt(),
            contextLength = archValue("context_length").asInt(),
            expertCount = archValue("expert_count").asInt(),
            expertUsedCount = archValue("expert_used_count").asInt(),
            slidingWindow = archValue("attention.sliding_window").asInt(),
            hasChatTemplate = hasChatTemplate,
            tokenizerModel = tokenizerModel,
        )
    }

    // ---- value reading -------------------------------------------------------------------

    private const val GGUF_TYPE_UINT8 = 0
    private const val GGUF_TYPE_INT8 = 1
    private const val GGUF_TYPE_UINT16 = 2
    private const val GGUF_TYPE_INT16 = 3
    private const val GGUF_TYPE_UINT32 = 4
    private const val GGUF_TYPE_INT32 = 5
    private const val GGUF_TYPE_FLOAT32 = 6
    private const val GGUF_TYPE_BOOL = 7
    private const val GGUF_TYPE_STRING = 8
    private const val GGUF_TYPE_ARRAY = 9
    private const val GGUF_TYPE_UINT64 = 10
    private const val GGUF_TYPE_INT64 = 11
    private const val GGUF_TYPE_FLOAT64 = 12

    private fun readValue(r: Reader, type: Int, store: Boolean): Any? = when (type) {
        GGUF_TYPE_UINT8 -> r.u8().toLong()
        GGUF_TYPE_INT8 -> r.i8().toLong()
        GGUF_TYPE_UINT16 -> r.u16().toLong()
        GGUF_TYPE_INT16 -> r.i16().toLong()
        GGUF_TYPE_UINT32 -> r.u32()
        GGUF_TYPE_INT32 -> r.i32().toLong()
        GGUF_TYPE_FLOAT32 -> r.f32().toDouble()
        GGUF_TYPE_BOOL -> r.bool()
        GGUF_TYPE_STRING -> if (store) r.string() else { skipValue(r, type); null }
        GGUF_TYPE_UINT64 -> r.u64()
        GGUF_TYPE_INT64 -> r.i64()
        GGUF_TYPE_FLOAT64 -> r.f64()
        GGUF_TYPE_ARRAY -> {
            val elemType = r.u32().toInt()
            val count = r.u64()
            if (count < 0 || count > MAX_ARRAY_ELEMS) {
                throw CorruptSignal("implausible array length $count", r.pos.toLong())
            }
            if (!store) {
                var k = 0L
                while (k < count) { skipValue(r, elemType); k++ }
                null
            } else {
                val list = ArrayList<Any?>(count.toInt())
                var k = 0L
                while (k < count) { list.add(readValue(r, elemType, store = true)); k++ }
                list
            }
        }
        else -> throw CorruptSignal("unknown GGUF value type $type", r.pos.toLong())
    }

    /** Advances past a value without allocating it. Needed for tokenizer vocabs (100k+ strings). */
    private fun skipValue(r: Reader, type: Int) {
        when (type) {
            GGUF_TYPE_UINT8, GGUF_TYPE_INT8, GGUF_TYPE_BOOL -> r.skip(1)
            GGUF_TYPE_UINT16, GGUF_TYPE_INT16 -> r.skip(2)
            GGUF_TYPE_UINT32, GGUF_TYPE_INT32, GGUF_TYPE_FLOAT32 -> r.skip(4)
            GGUF_TYPE_UINT64, GGUF_TYPE_INT64, GGUF_TYPE_FLOAT64 -> r.skip(8)
            GGUF_TYPE_STRING -> {
                val len = r.u64()
                if (len < 0 || len > MAX_STRING_BYTES) {
                    throw CorruptSignal("implausible string length $len", r.pos.toLong())
                }
                r.skip(len)
            }
            GGUF_TYPE_ARRAY -> {
                val elemType = r.u32().toInt()
                val count = r.u64()
                if (count < 0 || count > MAX_ARRAY_ELEMS) {
                    throw CorruptSignal("implausible array length $count", r.pos.toLong())
                }
                var k = 0L
                while (k < count) { skipValue(r, elemType); k++ }
            }
            else -> throw CorruptSignal("unknown GGUF value type $type", r.pos.toLong())
        }
    }

    // ---- helpers --------------------------------------------------------------------------

    private fun isWantedArchKey(key: String): Boolean {
        // Keys look like "<arch>.<suffix>"; the arch prefix is opaque.
        val dot = key.indexOf('.')
        if (dot <= 0) return false
        val suffix = key.substring(dot + 1)
        return WANTED_SUFFIXES.any { it == suffix }
    }

    private fun alignUp(value: Long, alignment: Long): Long =
        if (alignment <= 1) value else (value + alignment - 1) / alignment * alignment

    private fun Any?.asInt(): Int? = when (this) {
        is Long -> toIntOrNullSane()
        is Double -> if (this >= Int.MIN_VALUE && this <= Int.MAX_VALUE) toInt() else null
        else -> null
    }

    private fun Long.toIntOrNullSane(): Int? =
        if (this in Int.MIN_VALUE.toLong()..Int.MAX_VALUE.toLong()) toInt() else null

    private class RawTensor(
        val name: String,
        val dims: List<Long>,
        val type: Int,
        val offset: Long,
    )

    private class NeedMoreSignal(val atLeast: Long) : RuntimeException(null, null, false, false)

    private class CorruptSignal(message: String, val at: Long) :
        RuntimeException(message, null, false, false)

    private class Reader(val buf: ByteArray, val fileSize: Long) {

        var pos: Int = 0

        fun require(n: Int) {
            val end = pos.toLong() + n
            if (end > buf.size) {
                if (fileSize >= 0 && end > fileSize) {
                    throw CorruptSignal("needs $end bytes but the file is $fileSize bytes", pos.toLong())
                }
                throw NeedMoreSignal(end)
            }
        }

        fun skip(n: Long) {
            if (n < 0) throw CorruptSignal("negative skip $n", pos.toLong())
            if (n > Int.MAX_VALUE) throw CorruptSignal("skip of $n bytes is too large", pos.toLong())
            require(n.toInt())
            pos += n.toInt()
        }

        fun u8(): Int {
            require(1)
            return buf[pos++].toInt() and 0xFF
        }

        fun i8(): Int = u8().toByte().toInt()

        fun u16(): Int {
            require(2)
            val v = (buf[pos].toInt() and 0xFF) or ((buf[pos + 1].toInt() and 0xFF) shl 8)
            pos += 2
            return v
        }

        fun i16(): Int = u16().toShort().toInt()

        fun u32(): Long {
            require(4)
            var v = 0L
            for (k in 0 until 4) v = v or ((buf[pos + k].toLong() and 0xFF) shl (8 * k))
            pos += 4
            return v
        }

        fun i32(): Int = u32().toInt()

        fun u64(): Long {
            require(8)
            var v = 0L
            for (k in 0 until 8) v = v or ((buf[pos + k].toLong() and 0xFF) shl (8 * k))
            pos += 8
            return v
        }

        fun i64(): Long = u64()

        fun f32(): Float {
            val bits = u32()
            return Float.fromBits(bits.toInt())
        }

        fun f64(): Double = Double.fromBits(u64())

        fun bool(): Boolean = u8() != 0

        fun string(): String {
            val len = u64()
            if (len < 0 || len > MAX_STRING_BYTES) {
                throw CorruptSignal("implausible string length $len", pos.toLong())
            }
            require(len.toInt())
            val s = String(buf, pos, len.toInt(), StandardCharsets.UTF_8)
            pos += len.toInt()
            return s
        }
    }
}
