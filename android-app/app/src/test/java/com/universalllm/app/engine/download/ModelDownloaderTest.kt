package com.universalllm.app.engine.download

import com.universalllm.app.engine.contract.DownloadProgress
import com.universalllm.app.engine.contract.DownloadState
import com.universalllm.app.engine.hf.HfClient
import com.universalllm.app.engine.store.LocalModelStore
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.Dispatcher
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.mockwebserver.RecordedRequest
import okhttp3.mockwebserver.SocketPolicy
import okio.Buffer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/**
 * The §8 orchestration layer: shard sets go sequentially, progress is overall, and a failure
 * leaves the `.part` files that make the next run resume.
 */
class ModelDownloaderTest {

    private val repoId = "org/split-model-GGUF"
    private val sha1: String get() = sha256(shard1)
    private val sha2: String get() = sha256(shard2)

    private lateinit var server: MockWebServer
    private lateinit var client: HfClient
    private lateinit var dir: File
    private lateinit var downloader: ModelDownloader

    private val shard1 = ByteArray(64) { 1 }
    private val shard2 = ByteArray(96) { 2 }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes)
            .joinToString("") { "%02x".format(it) }

    @Before
    fun setUp() {
        server = MockWebServer()
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse {
                val path = request.path.orEmpty()
                return when {
                    path.startsWith("/api/models/$repoId/tree") -> MockResponse().setBody(
                        """
                        [
                          {"type":"file","path":"split-00001-of-00002.gguf","size":${shard1.size},
                           "lfs":{"oid":"$sha1"}},
                          {"type":"file","path":"split-00002-of-00002.gguf","size":${shard2.size},
                           "lfs":{"oid":"$sha2"}},
                          {"type":"file","path":"README.md","size":10}
                        ]
                        """.trimIndent(),
                    )
                    path.endsWith("split-00001-of-00002.gguf") ->
                        MockResponse().setBody(Buffer().write(shard1))
                    path.endsWith("split-00002-of-00002.gguf") ->
                        MockResponse().setBody(Buffer().write(shard2))
                    else -> MockResponse().setResponseCode(404)
                }
            }
        }
        server.start()
        client = HfClient(
            baseUrl = server.url("/").toString().trimEnd('/'),
            http = OkHttpClient.Builder()
                .connectTimeout(2, TimeUnit.SECONDS)
                .readTimeout(2, TimeUnit.SECONDS)
                .build(),
        )
        dir = Files.createTempDirectory("ullm-dl").toFile()
        downloader = ModelDownloader(client, LocalModelStore(dir))
    }

    @After
    fun tearDown() {
        client.close()
        server.shutdown()
        dir.deleteRecursively()
    }

    @Test
    fun shardSetsDownloadSequentiallyWithOverallProgress() {
        val events = runBlocking {
            downloader.download(repoId, "split-00002-of-00002.gguf").toList()
        }

        assertEquals(DownloadState.Queued, events.first().state)
        val done = events.last()
        assertEquals(DownloadState.Done, done.state)
        assertEquals(160L, done.totalBytes)
        assertEquals(160L, done.bytesDownloaded)
        assertEquals(2, done.filesTotal)
        assertEquals(2, done.filesDone)
        assertEquals(100.0, done.percent, 0.001)

        // Progress is monotonic over the whole set and never exceeds 100 %.
        assertTrue(events.all { it.percent <= 100.0 })
        val overall = events.map { it.bytesDownloaded }
        assertEquals(overall.sorted(), overall)

        // Both shards landed under their own names, without `.part` leftovers.
        assertEquals(1, File(dir, "split-00001-of-00002.gguf").readBytes().first().toInt())
        assertEquals(2, File(dir, "split-00002-of-00002.gguf").readBytes().first().toInt())
        assertFalse(File(dir, "split-00001-of-00002.gguf.part").exists())
        assertFalse(File(dir, "split-00002-of-00002.gguf.part").exists())
        // Choosing shard 2 still transferred shard 1 first.
        assertTrue(events.map { it.file }.contains("split-00001-of-00002.gguf"))
    }

    @Test
    fun unknownFilesFailWithoutTransferringAnything() {
        val events = runBlocking { downloader.download(repoId, "missing.gguf").toList() }

        val last = events.last()
        assertEquals(DownloadState.Failed, last.state)
        assertTrue(last.error!!.contains("not found"))
        assertTrue(dir.listFiles().isNullOrEmpty())
    }

    @Test
    fun aFailedShardKeepsThePartialForResume() {
        downloaderWith(
            tree = """
                [
                  {"type":"file","path":"a-00001-of-00002.gguf","size":${shard1.size},
                   "lfs":{"oid":"$sha1"}},
                  {"type":"file","path":"a-00002-of-00002.gguf","size":${shard2.size},
                   "lfs":{"oid":"$sha2"}}
                ]
            """.trimIndent(),
            resolve = { path ->
                when {
                    path.endsWith("a-00001-of-00002.gguf") ->
                        MockResponse().setBody(Buffer().write(shard1))
                    else -> MockResponse().setResponseCode(500)
                }
            },
        )

        val events = runBlocking { downloader.download(repoId, "a-00001-of-00002.gguf").toList() }

        val last = events.last()
        assertEquals(DownloadState.Failed, last.state)
        assertTrue(last.error!!.contains("500"))
        // Shard 1 is finished; shard 2 never produced a file.
        assertTrue(File(dir, "a-00001-of-00002.gguf").isFile)
        assertFalse(File(dir, "a-00002-of-00002.gguf").exists())
        // A verified model is never deleted by a later shard's failure.
        assertEquals(shard1.size, File(dir, "a-00001-of-00002.gguf").length().toInt())
        // The failure still reports the verified shard's bytes, not zero.
        assertEquals(shard1.size.toLong(), last.bytesDownloaded)
    }

    @Test
    fun aMidStreamFailureReportsTheBytesAlreadyOnDisk() {
        downloaderWith(
            tree = """[{"type":"file","path":"one.gguf","size":200,"lfs":{"oid":"$sha1"}}]""",
            resolve = {
                MockResponse()
                    .setBody(Buffer().write(ByteArray(120) { 9 }))
                    .setHeader("Content-Length", "200")
                    .setSocketPolicy(SocketPolicy.DISCONNECT_AT_END)
            },
        )

        val events = runBlocking { downloader.download(repoId, "one.gguf").toList() }
        val last = events.last()

        assertEquals(DownloadState.Failed, last.state)
        val part = File(dir, "one.gguf.part")
        assertTrue(part.isFile)
        // This is the claim the UI relies on: the failure event carries the resume point.
        assertTrue(
            "failure should report the ${part.length()}-byte partial, got ${last.bytesDownloaded}",
            last.bytesDownloaded >= part.length(),
        )
        assertTrue(last.percent > 50.0)
    }

    /** Rebuilds the server around a specific tree/resolve behaviour for one test. */
    private fun downloaderWith(
        tree: String,
        resolve: (String) -> MockResponse,
    ) {
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse {
                val path = request.path.orEmpty()
                return when {
                    path.startsWith("/api/models/$repoId/tree") -> MockResponse().setBody(tree)
                    path.contains("/resolve/main/") -> resolve(path)
                    else -> MockResponse().setResponseCode(404)
                }
            }
        }
        downloader = ModelDownloader(client, LocalModelStore(dir))
    }
}
