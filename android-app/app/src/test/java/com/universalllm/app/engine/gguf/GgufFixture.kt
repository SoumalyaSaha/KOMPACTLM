package com.universalllm.app.engine.gguf

import java.io.ByteArrayOutputStream

/**
 * Builds real GGUF v2/v3 byte streams for tests. Deliberately independent of the production
 * parser: it writes bytes from the format description, so a mistake in the parser cannot be
 * mirrored by a mistake in the fixture writer.
 */
class GgufFixture {

    private val kvBytes = ArrayList<ByteArray>()
    private val tensors = ArrayList<TensorSpec>()
    private var alignment = 32
    private var version = 3L
    private var magic = byteArrayOf(0x47, 0x47, 0x55, 0x46)

    private class TensorSpec(
        val name: String,
        val dims: List<Long>,
        val type: Int,
        val dataSize: Long,
    )

    fun version(v: Int) = apply { version = v.toLong() }
    fun badMagic() = apply { magic = byteArrayOf(0x46, 0x47, 0x47, 0x55) }
    fun align(a: Int) = apply {
        alignment = a
        kvU32("general.alignment", a.toLong())
    }

    fun kvU32(key: String, value: Long) = apply { kv(key, 4) { u32(value) } }
    fun kvU64(key: String, value: Long) = apply { kv(key, 10) { u64(value) } }
    fun kvI32(key: String, value: Int) = apply { kv(key, 5) { u32(value.toLong() and 0xFFFFFFFFL) } }
    fun kvF32(key: String, value: Float) = apply { kv(key, 6) { u32(value.toBits().toLong() and 0xFFFFFFFFL) } }
    fun kvBool(key: String, value: Boolean) = apply { kv(key, 7) { u8(if (value) 1 else 0) } }
    fun kvString(key: String, value: String) = apply {
        kv(key, 8) {
            val b = value.toByteArray(Charsets.UTF_8)
            u64(b.size.toLong())
            write(b)
        }
    }

    fun kvArrayU32(key: String, values: List<Long>) = apply {
        kv(key, 9) {
            u32(4)
            u64(values.size.toLong())
            values.forEach { u32(it) }
        }
    }

    fun kvArrayString(key: String, values: List<String>) = apply {
        kv(key, 9) {
            u32(8)
            u64(values.size.toLong())
            values.forEach { s ->
                val b = s.toByteArray(Charsets.UTF_8)
                u64(b.size.toLong())
                write(b)
            }
        }
    }

    fun kvArrayArrayU32(key: String, rows: List<List<Long>>) = apply {
        kv(key, 9) {
            u32(9)              // element type = array
            u64(rows.size.toLong())
            rows.forEach { row ->
                u32(4)          // inner element type = u32
                u64(row.size.toLong())
                row.forEach { u32(it) }
            }
        }
    }

    fun tensor(name: String, dims: List<Long>, type: Int = 0, dataSize: Long) = apply {
        tensors.add(TensorSpec(name, dims, type, dataSize))
    }

    fun build(): ByteArray {
        val head = ByteArrayOutputStream()
        head.write(magic)
        head.u32(version)
        head.u64(tensors.size.toLong())
        head.u64(kvBytes.size.toLong())
        kvBytes.forEach { head.write(it) }

        var offset = 0L
        tensors.forEach { t ->
            val name = t.name.toByteArray(Charsets.UTF_8)
            head.u64(name.size.toLong())
            head.write(name)
            head.u32(t.dims.size.toLong())
            t.dims.forEach { head.i64(it) }
            head.u32(t.type.toLong())
            head.u64(offset)
            offset += t.dataSize
        }

        val headerBytes = head.toByteArray()
        val dataStart = alignUp(headerBytes.size.toLong(), alignment.toLong()).toInt()
        val out = ByteArray(dataStart + offset.toInt())
        System.arraycopy(headerBytes, 0, out, 0, headerBytes.size)
        // Tensor data stays zero: the parser must never read it.
        return out
    }

    private fun kv(key: String, type: Int, body: ByteArrayOutputStream.() -> Unit) {
        val b = ByteArrayOutputStream()
        b.writeString(key)
        b.u32(type.toLong())
        b.body()
        kvBytes.add(b.toByteArray())
    }

    private fun alignUp(v: Long, a: Long): Long = if (a <= 1) v else (v + a - 1) / a * a
}

// ---- little-endian writers --------------------------------------------------------------

internal fun ByteArrayOutputStream.u8(v: Int) = write(v and 0xFF)
internal fun ByteArrayOutputStream.u32(v: Long) {
    for (k in 0 until 4) write(((v shr (8 * k)) and 0xFF).toInt())
}
internal fun ByteArrayOutputStream.u64(v: Long) {
    for (k in 0 until 8) write(((v shr (8 * k)) and 0xFF).toInt())
}
internal fun ByteArrayOutputStream.i64(v: Long) = u64(v)
internal fun ByteArrayOutputStream.writeString(s: String) {
    val b = s.toByteArray(Charsets.UTF_8)
    u64(b.size.toLong())
    write(b)
}
