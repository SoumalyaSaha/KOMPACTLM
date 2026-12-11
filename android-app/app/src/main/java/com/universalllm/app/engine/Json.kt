package com.universalllm.app.engine

/**
 * Minimal JSON support for the JNI boundary.
 *
 * The app deliberately has no JSON dependency yet (the engine module is framework-free), and
 * the payloads are small and fully under our control. Both directions are strict: a malformed
 * reply from native becomes a clear exception rather than silently-wrong data.
 */
sealed class JsonValue {

    data class Obj(val entries: Map<String, JsonValue>) : JsonValue() {
        operator fun get(key: String): JsonValue? = entries[key]
    }

    data class Arr(val items: List<JsonValue>) : JsonValue() {
        val size: Int get() = items.size
        operator fun get(index: Int): JsonValue = items[index]
    }

    data class Str(val value: String) : JsonValue()

    data class Num(val value: Double) : JsonValue()

    data class Bool(val value: Boolean) : JsonValue()

    data object Null : JsonValue()

    fun stringOrNull(): String? = (this as? Str)?.value
    fun intOrNull(): Int? = (this as? Num)?.value?.toInt()
    fun longOrNull(): Long? = (this as? Num)?.value?.toLong()
    fun doubleOrNull(): Double? = (this as? Num)?.value
    fun boolOrNull(): Boolean? = (this as? Bool)?.value

    fun field(key: String): JsonValue? = (this as? Obj)?.entries?.get(key)
    fun str(key: String, fallback: String = ""): String = field(key)?.stringOrNull() ?: fallback
    fun int(key: String, fallback: Int = 0): Int = field(key)?.intOrNull() ?: fallback
    fun long(key: String, fallback: Long = 0L): Long = field(key)?.longOrNull() ?: fallback
    fun double(key: String, fallback: Double = 0.0): Double = field(key)?.doubleOrNull() ?: fallback
    fun bool(key: String, fallback: Boolean = false): Boolean = field(key)?.boolOrNull() ?: fallback
    fun arr(key: String): List<JsonValue> = (field(key) as? Arr)?.items ?: emptyList()
}

object Json {

    // ---- writing -------------------------------------------------------------------------

    fun quote(value: String): String {
        val sb = StringBuilder(value.length + 2)
        sb.append('"')
        for (ch in value) {
            when (ch) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\b' -> sb.append("\\b")
                '\u000C' -> sb.append("\\f")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> if (ch.code < 0x20) {
                    sb.append("\\u").append(ch.code.toString(16).padStart(4, '0'))
                } else {
                    sb.append(ch)
                }
            }
        }
        sb.append('"')
        return sb.toString()
    }

    fun value(value: Any?): String = when (value) {
        null -> "null"
        is String -> quote(value)
        is Boolean -> value.toString()
        is Int, is Long, is Short, is Byte -> value.toString()
        is Float -> if (value.isFinite()) value.toString() else "null"
        is Double -> if (value.isFinite()) value.toString() else "null"
        is JsonValue -> write(value)
        is Map<*, *> -> value.entries.joinToString(",", "{", "}") {
            quote(it.key.toString()) + ":" + value(it.value)
        }
        is Iterable<*> -> value.joinToString(",", "[", "]") { value(it) }
        is Array<*> -> value.joinToString(",", "[", "]") { value(it) }
        else -> quote(value.toString())
    }

    fun obj(vararg pairs: Pair<String, Any?>): String =
        pairs.joinToString(",", "{", "}") { quote(it.first) + ":" + value(it.second) }

    fun write(value: JsonValue): String = when (value) {
        is JsonValue.Obj -> value.entries.entries.joinToString(",", "{", "}") {
            quote(it.key) + ":" + write(it.value)
        }
        is JsonValue.Arr -> value.items.joinToString(",", "[", "]") { write(it) }
        is JsonValue.Str -> quote(value.value)
        is JsonValue.Num -> if (value.value.isFinite()) value.value.toString() else "null"
        is JsonValue.Bool -> value.value.toString()
        JsonValue.Null -> "null"
    }

    // ---- reading -------------------------------------------------------------------------

    fun parse(text: String): JsonValue {
        val parser = Parser(text)
        val value = parser.parseValue()
        parser.skipWhitespace()
        if (!parser.atEnd()) throw JsonException("trailing data at ${parser.position}")
        return value
    }

    class JsonException(message: String) : RuntimeException(message)

    private class Parser(val text: String) {
        var position = 0

        fun atEnd(): Boolean = position >= text.length

        fun skipWhitespace() {
            while (position < text.length && text[position].isWhitespace()) position++
        }

        private fun peek(): Char {
            if (atEnd()) throw JsonException("unexpected end of JSON")
            return text[position]
        }

        private fun expect(ch: Char) {
            if (peek() != ch) throw JsonException("expected '$ch' at $position")
            position++
        }

        fun parseValue(): JsonValue {
            skipWhitespace()
            return when (val ch = peek()) {
                '{' -> parseObject()
                '[' -> parseArray()
                '"' -> JsonValue.Str(parseString())
                't' -> { expectLiteral("true"); JsonValue.Bool(true) }
                'f' -> { expectLiteral("false"); JsonValue.Bool(false) }
                'n' -> { expectLiteral("null"); JsonValue.Null }
                else -> {
                    if (ch == '-' || ch.isDigit()) parseNumber()
                    else throw JsonException("unexpected '$ch' at $position")
                }
            }
        }

        private fun parseObject(): JsonValue {
            expect('{')
            val map = LinkedHashMap<String, JsonValue>()
            skipWhitespace()
            if (peek() == '}') { position++; return JsonValue.Obj(map) }
            while (true) {
                skipWhitespace()
                val key = parseString()
                skipWhitespace()
                expect(':')
                map[key] = parseValue()
                skipWhitespace()
                when (peek()) {
                    ',' -> position++
                    '}' -> { position++; return JsonValue.Obj(map) }
                    else -> throw JsonException("expected ',' or '}' at $position")
                }
            }
        }

        private fun parseArray(): JsonValue {
            expect('[')
            val items = ArrayList<JsonValue>()
            skipWhitespace()
            if (peek() == ']') { position++; return JsonValue.Arr(items) }
            while (true) {
                items.add(parseValue())
                skipWhitespace()
                when (peek()) {
                    ',' -> position++
                    ']' -> { position++; return JsonValue.Arr(items) }
                    else -> throw JsonException("expected ',' or ']' at $position")
                }
            }
        }

        private fun parseString(): String {
            expect('"')
            val sb = StringBuilder()
            while (true) {
                if (atEnd()) throw JsonException("unterminated string")
                val ch = text[position++]
                when (ch) {
                    '"' -> return sb.toString()
                    '\\' -> {
                        if (atEnd()) throw JsonException("unterminated escape")
                        when (val e = text[position++]) {
                            '"' -> sb.append('"')
                            '\\' -> sb.append('\\')
                            '/' -> sb.append('/')
                            'b' -> sb.append('\b')
                            'f' -> sb.append('\u000C')
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            'u' -> {
                                if (position + 4 > text.length) throw JsonException("truncated \\u")
                                val hex = text.substring(position, position + 4)
                                position += 4
                                val code = hex.toIntOrNull(16)
                                    ?: throw JsonException("bad \\u escape '$hex'")
                                sb.append(code.toChar())
                            }
                            else -> throw JsonException("bad escape '\\$e'")
                        }
                    }
                    else -> sb.append(ch)
                }
            }
        }

        private fun parseNumber(): JsonValue {
            val start = position
            if (peek() == '-') position++
            while (!atEnd() && text[position].isDigit()) position++
            if (!atEnd() && text[position] == '.') {
                position++
                while (!atEnd() && text[position].isDigit()) position++
            }
            if (!atEnd() && (text[position] == 'e' || text[position] == 'E')) {
                position++
                if (!atEnd() && (text[position] == '+' || text[position] == '-')) position++
                while (!atEnd() && text[position].isDigit()) position++
            }
            val raw = text.substring(start, position)
            val parsed = raw.toDoubleOrNull() ?: throw JsonException("bad number '$raw'")
            return JsonValue.Num(parsed)
        }

        private fun expectLiteral(literal: String) {
            if (!text.startsWith(literal, position)) throw JsonException("expected '$literal' at $position")
            position += literal.length
        }
    }
}
