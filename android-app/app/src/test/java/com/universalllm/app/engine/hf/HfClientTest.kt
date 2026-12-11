package com.universalllm.app.engine.hf

import com.universalllm.app.engine.gguf.GgufFixture
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.runBlocking
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.mockwebserver.SocketPolicy
import okio.Buffer
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Test

/**
 * HTTP behaviour against a real (mock) server: search URL, gated errors, header peek, and the
 * four ways a download can go — fresh, resumed, server-ignored Range, and hash mismatch.
 *
 * The download tests are the ones that matter: they assert the actual `Range` header, the bytes
 * on disk, and that a corrupt transfer leaves nothing that could be mistaken for a model.
 */
class HfClientTest {

    private lateinit var server: MockWebServer
    private lateinit var client: HfClient
    private lateinit var dir: File

    @Before
    fun setUp() {
        server = MockWebServer()
        server.start()
        client = HfClient(
            baseUrl = server.url("/").toString().trimEnd('/'),
            http = OkHttpClient.Builder()
                .connectTimeout(2, TimeUnit.SECONDS)
                .readTimeout(2, TimeUnit.SECONDS)
                .build(),
        )
        dir = Files.createTempDirectory("ullm-hf").toFile()
    }

    @After
    fun tearDown() {
        client.close()
        server.shutdown()
        dir.deleteRecursively()
    }

    // ---- Explore ---------------------------------------------------------------------------

    @Test
    fun searchBuildsTheSpecUrlAndParsesResults() {
        server.enqueue(
            MockResponse().setBody(
                """[{"id":"bartowski/SmolLM2-135M-Instruct-GGUF","downloads":169095,"likes":24}]""",
            ),
        )

        val rows = runBlocking { client.search("qwen 0.5b", limit = 5) }

        assertEquals("bartowski/SmolLM2-135M-Instruct-GGUF", rows.single().repoId)
        val request = server.takeRequest()
        assertEquals(
            "/api/models?search=qwen%200.5b&filter=gguf&sort=downloads&direction=-1&limit=5&full=true",
            request.path,
        )
    }

    @Test
    fun gatedRepositoriesProduceAnActionableError() {
        server.enqueue(MockResponse().setResponseCode(401))
        try {
            runBlocking { client.search("anything") }
            fail("expected HfException")
        } catch (e: HfClient.HfException) {
            assertTrue(e.gated)
            assertEquals(401, e.httpCode)
            assertTrue(e.message!!.contains("token", ignoreCase = true))
        }
    }

    // ---- header peek -----------------------------------------------------------------------

    private fun headerFixture(): ByteArray = GgufFixture()
        .kvString("general.architecture", "qwen2")
        .kvU32("qwen2.block_count", 24L)
        .kvU32("qwen2.embedding_length", 896L)
        .kvU32("qwen2.attention.head_count", 14L)
        .kvU32("qwen2.context_length", 32768L)
        .tensor("token_embd.weight", listOf(896L, 151936L), 0, 1_000L)
        .tensor("blk.0.attn_q.weight", listOf(896L, 896L), 0, 2_000L)
        .build()

    @Test
    fun peekParsesAHeaderServedAsAFullResponse() {
        // A server that ignores Range returns 200; the client must still read only the prefix.
        server.enqueue(MockResponse().setBody(Buffer().write(headerFixture())))

        val info = runBlocking { client.peek("org/model", "model.gguf", 2_000_000_000L) }

        assertNotNull(info)
        assertEquals(24, info!!.blockCount)
        assertEquals("qwen2", info.arch)
        assertEquals("bytes=0-1048575", server.takeRequest().getHeader("Range"))
    }

    @Test
    fun peekHandlesAPartialContentResponse() {
        val header = headerFixture()
        server.enqueue(
            MockResponse()
                .setResponseCode(206)
                .setHeader("Content-Range", "bytes 0-${header.size - 1}/2000000000")
                .setBody(Buffer().write(header)),
        )

        val info = runBlocking { client.peek("org/model", "model.gguf", 2_000_000_000L) }
        assertEquals(896, info!!.embeddingLength)
    }

    @Test
    fun unpeekableFilesReturnNullRatherThanGuessing() {
        server.enqueue(MockResponse().setBody("not a gguf"))
        val info = runBlocking { client.peek("org/model", "model.gguf", 2_000_000_000L) }
        assertEquals(null, info)
    }

    // ---- download ---------------------------------------------------------------------------

    private fun payload(size: Int = 1234): ByteArray =
        ByteArray(size) { (it * 31 % 251).toByte() }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes)
            .joinToString("") { "%02x".format(it) }

    @Test
    fun downloadsAndVerifiesAFreshFile() {
        val bytes = payload()
        server.enqueue(MockResponse().setBody(Buffer().write(bytes)))

        val outcome = runBlocking {
            client.downloadFile("org/model", "model-Q4_K_M.gguf", bytes.size.toLong(), sha256(bytes), dir)
        }

        assertTrue(outcome.verified)
        assertFalse(outcome.skipped)
        assertArrayEquals(bytes, File(dir, "model-Q4_K_M.gguf").readBytes())
        assertFalse(File(dir, "model-Q4_K_M.gguf.part").exists())
        // 1234 bytes with no Range header.
        assertEquals(null, server.takeRequest().getHeader("Range"))
    }

    @Test
    fun resumesFromThePartialFileWithARangeRequest() {
        val bytes = payload()
        val part = File(dir, "model.gguf.part")
        part.writeBytes(bytes.copyOfRange(0, 400))
        server.enqueue(
            MockResponse()
                .setResponseCode(206)
                .setHeader("Content-Range", "bytes 400-1233/1234")
                .setBody(Buffer().write(bytes, 400, bytes.size - 400)),
        )

        val outcome = runBlocking {
            client.downloadFile("org/model", "model.gguf", bytes.size.toLong(), sha256(bytes), dir)
        }

        assertEquals("bytes=400-", server.takeRequest().getHeader("Range"))
        assertTrue(outcome.verified)
        assertArrayEquals(bytes, File(dir, "model.gguf").readBytes())
        assertFalse(part.exists())
    }

    @Test
    fun aServerThatIgnoresRangeRestartsFromZero() {
        val bytes = payload()
        val part = File(dir, "model.gguf.part")
        part.writeBytes(bytes.copyOfRange(0, 400))
        server.enqueue(MockResponse().setBody(Buffer().write(bytes)))

        runBlocking {
            client.downloadFile("org/model", "model.gguf", bytes.size.toLong(), sha256(bytes), dir)
        }

        assertArrayEquals(bytes, File(dir, "model.gguf").readBytes())
    }

    @Test
    fun aServerThatAnswers416FinishesFromTheExistingPartial() {
        val bytes = payload()
        val part = File(dir, "model.gguf.part")
        part.writeBytes(bytes)
        server.enqueue(MockResponse().setResponseCode(416))

        // expectedSize = 0 models a tree entry without a size; the 416 path is then reachable.
        val outcome = runBlocking {
            client.downloadFile("org/model", "model.gguf", 0L, sha256(bytes), dir)
        }

        assertEquals("bytes=1234-", server.takeRequest().getHeader("Range"))
        assertTrue(outcome.verified)
        assertArrayEquals(bytes, File(dir, "model.gguf").readBytes())
    }

    @Test
    fun aHashMismatchDeletesThePartialAndKeepsNoModel() {
        val bytes = payload()
        server.enqueue(MockResponse().setBody(Buffer().write(bytes)))
        val wrong = "0".repeat(64)

        try {
            runBlocking {
                client.downloadFile("org/model", "model.gguf", bytes.size.toLong(), wrong, dir)
            }
            fail("expected HashMismatchException")
        } catch (e: HfClient.HashMismatchException) {
            assertTrue(e.message!!.contains("mismatch"))
        }

        assertFalse(File(dir, "model.gguf").exists())
        assertFalse(File(dir, "model.gguf.part").exists())
    }

    @Test
    fun anInterruptedTransferKeepsThePartialAndTheRetryResumes() {
        val bytes = payload()

        // Content-Length says 1234, the body stops at 500 and the socket closes.
        server.enqueue(
            MockResponse()
                .setBody(Buffer().write(bytes, 0, 500))
                .setHeader("Content-Length", "1234")
                .setSocketPolicy(SocketPolicy.DISCONNECT_AT_END),
        )

        try {
            runBlocking {
                client.downloadFile("org/model", "model.gguf", bytes.size.toLong(), sha256(bytes), dir)
            }
            fail("expected the truncated transfer to fail")
        } catch (_: Exception) {
            // Expected: the connection dies mid-body.
        }

        val part = File(dir, "model.gguf.part")
        assertTrue("partial file must survive for resume", part.isFile)
        val kept = part.length()
        assertTrue("expected some bytes on disk, got $kept", kept > 0L)

        // Consume the record of the failed request so the next assertion sees the retry.
        server.takeRequest()

        server.enqueue(
            MockResponse()
                .setResponseCode(206)
                .setHeader("Content-Range", "bytes $kept-1233/1234")
                .setBody(Buffer().write(bytes, kept.toInt(), bytes.size - kept.toInt())),
        )

        val outcome = runBlocking {
            client.downloadFile("org/model", "model.gguf", bytes.size.toLong(), sha256(bytes), dir)
        }

        assertEquals("bytes=$kept-", server.takeRequest().getHeader("Range"))
        assertTrue(outcome.verified)
        assertArrayEquals(bytes, File(dir, "model.gguf").readBytes())
    }
}
