package com.universalllm.app.engine.gguf

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream

class GgufParserTest {

    private fun qwenFixture(): GgufFixture = GgufFixture()
        .kvString("general.architecture", "qwen2")
        .kvString("general.name", "Qwen2.5 0.5B Instruct")
        .kvU32("general.file_type", 15)
        .kvU32("qwen2.block_count", 24)
        .kvU32("qwen2.embedding_length", 896)
        .kvU32("qwen2.attention.head_count", 14)
        .kvArrayU32("qwen2.attention.head_count_kv", List(24) { 2L })
        .kvU32("qwen2.attention.key_length", 64)
        .kvU32("qwen2.attention.value_length", 64)
        .kvU32("qwen2.context_length", 32768)
        .kvString("tokenizer.ggml.model", "gpt2")
        .kvString("tokenizer.chat_template", "{% for m in messages %}...{% endfor %}")
        .tensor("token_embd.weight", listOf(896, 151936), 0, 1000)
        .tensor("blk.0.attn_q.weight", listOf(896, 896), 0, 2000)
        .tensor("blk.0.ffn_gate.weight", listOf(896, 4864), 0, 3000)
        .tensor("output_norm.weight", listOf(896), 0, 100)
        .tensor("output.weight", listOf(896, 151936), 0, 4000)

    @Test
    fun parsesFullHeaderAndArchitectureKeys() {
        val bytes = qwenFixture().build()
        val result = GgufParser.parsePrefix(bytes, bytes.size.toLong())
        assertTrue("expected Ok, got $result", result is ParseResult.Ok)
        val info = (result as ParseResult.Ok).info

        assertEquals(3, info.version)
        assertEquals("qwen2", info.arch)
        assertEquals("Qwen2.5 0.5B Instruct", info.name)
        assertEquals(15, info.fileType)
        assertEquals(32, info.alignment)
        assertEquals(24, info.blockCount)
        assertEquals(896, info.embeddingLength)
        assertEquals(14, info.headCount)
        assertEquals(24, info.headCountKv?.size)
        assertTrue(info.headCountKvIsArray)
        assertEquals(2, info.headCountKvForLayer(7))
        assertEquals(64, info.keyLength)
        assertEquals(64, info.valueLength)
        assertEquals(32768, info.contextLength)
        assertTrue(info.hasChatTemplate)
        assertEquals("gpt2", info.tokenizerModel)
        assertEquals(5, info.tensorCount)
    }

    @Test
    fun tensorSizesComeFromOffsetsAndSumToTheDataSection() {
        val bytes = qwenFixture().build()
        val info = (GgufParser.parsePrefix(bytes, bytes.size.toLong()) as ParseResult.Ok).info

        // Fixture declares data sizes in this order, so offsets must be cumulative.
        val byName = info.tensors.associateBy { it.name }
        val dump = info.tensors.joinToString { "${it.name}@${it.offset}+${it.size}" }
        assertEquals("tensors: $dump  dataStart=${info.dataStart} file=${info.fileSize}", 1000L, byName.getValue("token_embd.weight").size)
        assertEquals(2000L, byName.getValue("blk.0.attn_q.weight").size)
        assertEquals(3000L, byName.getValue("blk.0.ffn_gate.weight").size)
        assertEquals(100L, byName.getValue("output_norm.weight").size)
        assertEquals(4000L, byName.getValue("output.weight").size)

        assertEquals(0L, byName.getValue("token_embd.weight").offset)
        assertEquals(1000L, byName.getValue("blk.0.attn_q.weight").offset)
        assertEquals(3000L, byName.getValue("blk.0.ffn_gate.weight").offset)
        assertEquals(6000L, byName.getValue("output_norm.weight").offset)
        assertEquals(6100L, byName.getValue("output.weight").offset)

        // The invariant required by M2 acceptance.
        assertEquals(bytes.size.toLong() - info.dataStart, info.tensorBytes)
        assertEquals(info.fileSize - info.dataStart, info.tensorBytes)
        assertEquals(10100L, info.tensorBytes)
    }

    @Test
    fun truncationReturnsNeedMoreWithGrowingAtLeastUntilOk() {
        val full = GgufFixture()
            .kvString("general.architecture", "llama")
            .kvU32("llama.block_count", 4)
            .kvArrayU32("llama.attention.head_count_kv", listOf(1, 1, 1, 1))
            .kvString("tokenizer.chat_template", "template")
            .tensor("token_embd.weight", listOf(4, 4), 0, 64)
            .tensor("output.weight", listOf(4, 4), 0, 64)
            .build()

        val okInfo = (GgufParser.parsePrefix(full, full.size.toLong()) as ParseResult.Ok).info
        var previous = 0L
        var okSeen = false

        for (len in 0 until full.size) {
            val slice = full.copyOfRange(0, len)
            val result = GgufParser.parsePrefix(slice, full.size.toLong())
            when (result) {
                is ParseResult.Error -> throw AssertionError("len=$len produced $result")
                is ParseResult.Ok -> {
                    okSeen = true
                }
                is ParseResult.NeedMore -> {
                    assertTrue("len=$len: NeedMore after Ok", !okSeen)
                    val need = result.atLeast
                    assertTrue("len=$len: atLeast $need must exceed the prefix", need > len)
                    assertTrue("len=$len: atLeast $need must not exceed file", need <= full.size)
                    assertTrue("len=$len: atLeast must not shrink ($previous -> $need)", need >= previous)
                    previous = need

                    // The announced count must at least let the parser get past the field that
                    // stopped it. Fetching exactly `atLeast` is not required to finish the whole
                    // header (the HTTP peek loop repeats), but it must always make progress.
                    val enough = full.copyOfRange(0, need.toInt())
                    val next = GgufParser.parsePrefix(enough, full.size.toLong())
                    assertTrue(
                        "len=$len: atLeast=$need made no progress: $next",
                        when (next) {
                            is ParseResult.Ok -> true
                            is ParseResult.NeedMore -> next.atLeast > need
                            is ParseResult.Error -> false
                        }
                    )
                }
            }
        }
        assertTrue("the full fixture never parsed", okSeen)
        assertTrue("header must be smaller than the file", okInfo.dataStart < full.size)
    }

    @Test
    fun largeStringArrayIsSkippedWithoutStoringIt() {
        val vocab = List(5000) { "token_$it" }
        val fixture = GgufFixture()
            .kvString("general.architecture", "llama")
            .kvU32("llama.block_count", 1)
            .kvArrayString("tokenizer.ggml.tokens", vocab)
            .kvArrayU32("tokenizer.ggml.token_type", List(5000) { 1L })
            .tensor("token_embd.weight", listOf(8, 8), 0, 64)
        val bytes = fixture.build()

        val result = GgufParser.parsePrefix(bytes, bytes.size.toLong())
        assertTrue("expected Ok, got $result", result is ParseResult.Ok)
        assertEquals(4, (result as ParseResult.Ok).info.kvCount)
    }

    @Test
    fun nestedArraysAreAccepted() {
        val fixture = GgufFixture()
            .kvString("general.architecture", "llama")
            .kvArrayArrayU32("llama.custom.nested", listOf(listOf(1, 2), listOf(3, 4, 5)))
            .tensor("t", listOf(1), 0, 8)
        val bytes = fixture.build()
        val result = GgufParser.parsePrefix(bytes, bytes.size.toLong())
        assertTrue("expected Ok, got $result", result is ParseResult.Ok)
    }

    @Test
    fun version2IsAcceptedAndVersion1Rejected() {
        val v2 = GgufFixture().version(2)
            .kvString("general.architecture", "llama")
            .tensor("t", listOf(1), 0, 8)
            .build()
        assertTrue(GgufParser.parsePrefix(v2, v2.size.toLong()) is ParseResult.Ok)

        val v1 = GgufFixture().version(1)
            .kvString("general.architecture", "llama")
            .tensor("t", listOf(1), 0, 8)
            .build()
        val result = GgufParser.parsePrefix(v1, v1.size.toLong())
        assertTrue("v1 must be rejected, got $result", result is ParseResult.Error)
    }

    @Test
    fun badMagicIsRejectedNotMistakenForNeedMore() {
        val bytes = GgufFixture().badMagic()
            .kvString("general.architecture", "llama")
            .tensor("t", listOf(1), 0, 8)
            .build()
        val result = GgufParser.parsePrefix(bytes, bytes.size.toLong())
        assertTrue("expected Error, got $result", result is ParseResult.Error)
    }

    @Test
    fun alignmentIsHonouredForDataStart() {
        val fixture = GgufFixture().align(64)
            .kvString("general.architecture", "llama")
            .tensor("t", listOf(1), 0, 8)
        val bytes = fixture.build()
        val info = (GgufParser.parsePrefix(bytes, bytes.size.toLong()) as ParseResult.Ok).info
        assertEquals(64, info.alignment)
        assertEquals(0L, info.dataStart % 64)
    }

    @Test
    fun headerLargerThanFileIsAnErrorNotNeedMore() {
        val full = qwenFixture().build()
        val result = GgufParser.parsePrefix(full, 16)
        assertTrue("expected Error, got $result", result is ParseResult.Error)
    }

    @Test
    fun scalarHeadCountKvIsReportedAsNonArray() {
        val fixture = GgufFixture()
            .kvString("general.architecture", "phi3")
            .kvU32("phi3.attention.head_count_kv", 32)
            .tensor("t", listOf(1), 0, 8)
        val bytes = fixture.build()
        val info = (GgufParser.parsePrefix(bytes, bytes.size.toLong()) as ParseResult.Ok).info
        assertEquals(listOf(32), info.headCountKv)
        assertTrue(!info.headCountKvIsArray)
    }

    @Test
    fun emptyPrefixAsksForTheMagic() {
        val result = GgufParser.parsePrefix(ByteArray(0), 1024)
        assertEquals(ParseResult.NeedMore(4), result)
    }

    @Test
    fun explodingStringLengthIsReportedAsError() {
        // Hand-built: valid magic/version/counts (0 tensors, 1 kv), one string key, type string,
        // then a 2^40 length that cannot fit in the file.
        val b = ByteArrayOutputStream()
        b.write(byteArrayOf(0x47, 0x47, 0x55, 0x46))
        b.u32(3)
        b.u64(0)
        b.u64(1)
        b.writeString("general.architecture")
        b.u32(8)
        b.u64(1L shl 40)
        val bytes = b.toByteArray()

        val result = GgufParser.parsePrefix(bytes, 1024)
        assertNotNull(result)
        assertTrue("expected Error, got $result", result is ParseResult.Error)
    }
}
