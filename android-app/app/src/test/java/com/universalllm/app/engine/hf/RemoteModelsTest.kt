package com.universalllm.app.engine.hf

import com.universalllm.app.engine.gguf.GgufFixture
import com.universalllm.app.engine.planner.FakeDevice
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.runBlocking
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.Dispatcher
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.mockwebserver.RecordedRequest
import okio.Buffer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/**
 * Detail-page assembly: remote header peek → planner → badge, without downloading the model.
 *
 * The dispatcher answers every GGUF request with the same small valid header, which is enough
 * to prove the pipeline; the planner tests already cover the verdicts themselves.
 */
class RemoteModelsTest {

    private val repoId = "bartowski/SmolLM2-135M-Instruct-GGUF"
    private val gib = 1024L * 1024 * 1024

    private lateinit var server: MockWebServer
    private lateinit var client: HfClient
    private val resolveRequests = AtomicInteger(0)

    private val hashA = "a".repeat(64)
    private val hashB = "b".repeat(64)
    private val hashC = "c".repeat(64)

    private val header: ByteArray = GgufFixture()
        .kvString("general.architecture", "qwen2")
        .kvU32("qwen2.block_count", 24L)
        .kvU32("qwen2.embedding_length", 896L)
        .kvU32("qwen2.attention.head_count", 14L)
        .kvU32("qwen2.attention.key_length", 64L)
        .kvU32("qwen2.attention.value_length", 64L)
        .kvU32("qwen2.context_length", 32768L)
        .tensor("token_embd.weight", listOf(896L, 151936L), 0, 1_000L)
        .tensor("blk.0.attn_q.weight", listOf(896L, 896L), 0, 2_000L)
        .tensor("blk.0.ffn_gate.weight", listOf(896L, 4864L), 0, 3_000L)
        .tensor("blk.1.attn_q.weight", listOf(896L, 896L), 0, 4_000L)
        .tensor("blk.1.ffn_gate.weight", listOf(896L, 4864L), 0, 5_000L)
        .tensor("blk.2.attn_q.weight", listOf(896L, 896L), 0, 6_000L)
        .tensor("blk.2.ffn_gate.weight", listOf(896L, 4864L), 0, 7_000L)
        .tensor("output.weight", listOf(896L, 151936L), 0, 8_000L)
        .build()

    private val treeJson = """
        [
          {"type":"file","path":"SmolLM2-135M-Instruct-Q2_K.gguf","size":88202080,
           "lfs":{"oid":"$hashA"}},
          {"type":"file","path":"SmolLM2-135M-Instruct-Q4_K_M.gguf","size":105454432,
           "lfs":{"oid":"$hashB"}},
          {"type":"file","path":"SmolLM2-135M-Instruct-f16.gguf","size":270885952,
           "lfs":{"oid":"$hashC"}},
          {"type":"file","path":"README.md","size":100}
        ]
    """.trimIndent()

    private val repoJson = """
        {"id":"$repoId","downloads":169095,"likes":24,"gated":false,
         "pipeline_tag":"text-generation","lastModified":"2024-10-31T19:25:41.000Z",
         "tags":["gguf","conversational","license:apache-2.0"],
         "cardData":{"description":"SmolLM2 135M Instruct, quantised.","license":"apache-2.0"}}
    """.trimIndent()

    @Before
    fun setUp() {
        server = MockWebServer()
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse {
                val path = request.path.orEmpty()
                return when {
                    path.startsWith("/api/models/$repoId/tree") ->
                        MockResponse().setBody(treeJson)
                    path == "/api/models/$repoId" ->
                        MockResponse().setBody(repoJson)
                    path.endsWith("README.md") ->
                        MockResponse().setBody("# SmolLM2 135M Instruct\n\nA tiny chat model.")
                    path.contains("/resolve/main/") -> {
                        resolveRequests.incrementAndGet()
                        MockResponse().setBody(Buffer().write(header))
                    }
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
    }

    @After
    fun tearDown() {
        client.close()
        server.shutdown()
    }

    private fun models(cache: PeekCache = MemoryPeekCache(), groups: Int = 6) = RemoteModels(
        client = client,
        device = { FakeDevice(memAvailableBytes = 6L * gib) },
        peekCache = cache,
        maxPeekGroups = groups,
    )

    @Test
    fun detailCarriesFilesBadgesAndMetadata() {
        val detail = runBlocking { models().detail(repoId) }

        assertEquals(repoId, detail.summary.repoId)
        assertEquals(169095L, detail.summary.downloads)
        assertEquals("SmolLM2 135M Instruct, quantised.", detail.summary.description)

        // README.md is not a GGUF; the three quants are, sorted by size.
        assertEquals(3, detail.files.size)
        assertEquals("Q2_K", detail.files[0].quant)
        assertEquals(88202080L, detail.files[0].sizeBytes)

        // Q4_K_M wins the recommendation; everything was peeked, so every badge is a real plan.
        val recommended = detail.files.single { it.recommended }
        assertEquals("Q4_K_M", recommended.quant)
        assertTrue(detail.files.all { it.badge != null })
        assertTrue(detail.files.all { it.ramPinnedBytes > 0L })
        assertTrue(detail.files.all { it.flashStreamedBytes > 0L })
        assertEquals(hashB, recommended.sha256)

        assertEquals("qwen2", detail.architecture)
        assertEquals("135M params", detail.parameters)
        assertTrue("GGUF" in detail.formats)
        assertTrue("Chat" in detail.capabilities)
        assertTrue(detail.readme.contains("SmolLM2"))
        assertEquals(3, resolveRequests.get())
    }

    @Test
    fun theHeaderCacheAvoidsRefetching() {
        val cache = MemoryPeekCache()
        runBlocking { models(cache).detail(repoId) }
        val afterFirst = resolveRequests.get()

        runBlocking { models(cache).detail(repoId) }

        assertEquals("no peek requests on the second open", afterFirst, resolveRequests.get())
        assertTrue(cache.size() >= 3)
    }

    @Test
    fun thePeekBudgetLeavesUninspectedFilesWithoutAFabricatedBadge() {
        val detail = runBlocking { models(groups = 1).detail(repoId) }

        val withBadges = detail.files.filter { it.badge != null }
        assertEquals(1, withBadges.size)
        assertTrue(withBadges.single().recommended)
        assertEquals(0L, detail.files.first { it.badge == null }.ramPinnedBytes)
    }

    @Test
    fun aRepoWithoutGgufsFailsClearly() {
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse = when {
                request.path!!.contains("/tree") ->
                    MockResponse().setBody("""[{"type":"file","path":"README.md","size":1}]""")
                else -> MockResponse().setBody(repoJson)
            }
        }
        try {
            runBlocking { models().detail(repoId) }
            org.junit.Assert.fail("expected HfException")
        } catch (e: HfClient.HfException) {
            assertTrue(e.message!!.contains("No GGUF", ignoreCase = true))
        }
    }

    @Test
    fun missingReposReturnNullFromTheInfoCall() {
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse =
                MockResponse().setResponseCode(404)
        }
        assertNull(runBlocking { client.repoInfo("nobody/nothing") })
    }

    @Test
    fun aMissingReadmeIsEmptyNotAnError() {
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse =
                MockResponse().setResponseCode(404)
        }
        assertEquals("", runBlocking { client.readme(repoId) })
        assertNotNull(client)
    }
}
