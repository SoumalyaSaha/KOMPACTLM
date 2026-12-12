package com.universalllm.app.engine.hf

import com.universalllm.app.engine.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class HfParsingTest {

    private val now = 1_800_000_000_000L

    private val searchJson = """
        [
          {"id":"bartowski/SmolLM2-135M-Instruct-GGUF","downloads":169095,"likes":24,
           "lastModified":"2024-10-31T19:25:41.000Z",
           "cardData":{"description":" SmolLM2 135M Instruct\nquantised by bartowski. "}},
          {"modelId":"unsloth/Qwen2.5-7B-Instruct-GGUF","downloads":900000,"likes":1234},
          {"id":"","downloads":1}
        ]
    """.trimIndent()

    @Test
    fun searchRowsCarryTheFieldsTheExploreTabShows() {
        val rows = HfParsing.parseSearch(Json.parse(searchJson))
        assertEquals(2, rows.size)
        assertEquals("bartowski/SmolLM2-135M-Instruct-GGUF", rows[0].repoId)
        assertEquals(169095L, rows[0].downloads)
        assertEquals(24, rows[0].likes)
        assertEquals("SmolLM2 135M Instruct quantised by bartowski.", rows[0].description)

        val summary = HfParsing.toSummary(rows[0], now)
        assertEquals("SmolLM2-135M-Instruct-GGUF", summary.name)
        assertEquals("unknown", HfParsing.toSummary(rows[1], now).updatedAgo)
        assertFalse(summary.staffPick)
    }

    @Test
    fun rowsWithoutACardDescriptionGetAnHonestTagSubtitle() {
        // The live search API returns no cardData at all; a blank subtitle would look broken.
        val row = HfParsing.parseSearch(
            Json.parse(
                """
                [{"id":"org/chat-model-GGUF","downloads":10,"likes":1,
                  "tags":["gguf","text-generation","conversational","en"],
                  "pipeline_tag":"text-generation"}]
                """.trimIndent(),
            ),
        ).single()

        assertEquals(
            "Text generation · Chat",
            HfParsing.toSummary(row, now).description,
        )
        assertEquals(
            "GGUF model",
            HfParsing.toSummary(
                HfSearchItem("org/bare-GGUF", 0, 0, null, "", emptyList(), null),
                now,
            ).description,
        )
    }

    @Test
    fun repoInfoReadsGatedCardDataAndParameters() {
        val gated = HfParsing.parseRepo(
            Json.parse(
                """
                {"id":"meta/private-gguf","gated":"manual","tags":["gguf","license:llama3"],
                 "pipeline_tag":"text-generation","downloads":5,"likes":2,
                 "cardData":{"license":"llama3","parameters":"8B"},
                 "safetensors":{"total":8030000000}}
                """.trimIndent(),
            ),
            "meta/private-gguf",
        )!!
        assertTrue(gated.gated)
        assertEquals("8B", gated.parametersHint)
        assertEquals("llama3", gated.license)

        val ungated = HfParsing.parseRepo(
            Json.parse(
                """
                {"id":"bartowski/SmolLM2-135M-Instruct-GGUF","gated":false,
                 "safetensors":{"total":135000000}}
                """.trimIndent(),
            ),
            "x",
        )!!
        assertFalse(ungated.gated)
        assertEquals("135M params", ungated.parametersHint)
    }

    @Test
    fun treeKeepsFilesAndOnlyRealLfsHashes() {
        val json = """
            [
              {"type":"file","path":"README.md","size":100,"oid":"abc"},
              {"type":"directory","path":"quants","size":0},
              {"type":"file","path":"m-Q4_K_M.gguf","size":105454432,
               "lfs":{"oid":"2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d","size":105454432}},
              {"type":"file","path":"m-f16.gguf","size":270885952,"lfs":{"oid":"tooshort"}}
            ]
        """.trimIndent()
        val files = HfParsing.parseTree(Json.parse(json))
        assertEquals(3, files.size)
        val q4 = files.first { it.path == "m-Q4_K_M.gguf" }
        assertEquals(64, q4.sha256!!.length)
        // A short `lfs.oid` is not a SHA-256; treat it as unverified rather than trusting it.
        assertNull(files.first { it.path == "m-f16.gguf" }.sha256)
        // The README is a file too; the directory entry is dropped.
        assertTrue(files.any { it.path == "README.md" })
    }

    @Test
    fun shardGroupsCollapseSetsAndSumTheirSizes() {
        val tree = listOf(
            HfTreeFile("model-Q4_K_M-00002-of-00002.gguf", 200, "b"),
            HfTreeFile("model-Q4_K_M-00001-of-00002.gguf", 100, "a"),
            HfTreeFile("model-Q8_0.gguf", 400, "c"),
        )
        val groups = HfParsing.shardGroups(tree)
        assertEquals(2, groups.size)
        val set = groups.first { it.shardCount == 2 }
        assertEquals("model-Q4_K_M-00001-of-00002.gguf", set.firstPath)
        assertEquals(300L, set.totalBytes)
        assertEquals(listOf("a", "b"), set.files.map { it.sha256 })
        assertEquals(1, groups.first { it.shardCount == 1 }.shardCount)
    }

    @Test
    fun choosingAnyShardDownloadsTheWholeSetFromShardOne() {
        val tree = listOf(
            HfTreeFile("model-00001-of-00003.gguf", 10, "a"),
            HfTreeFile("model-00002-of-00003.gguf", 20, "b"),
            HfTreeFile("model-00003-of-00003.gguf", 30, "c"),
            HfTreeFile("other.gguf", 40, "d"),
        )
        val set = HfParsing.shardSet(tree, "model-00002-of-00003.gguf")
        assertEquals(listOf("a", "b", "c"), set.map { it.sha256 })

        val single = HfParsing.shardSet(tree, "other.gguf")
        assertEquals(listOf("d"), single.map { it.sha256 })
        assertTrue(HfParsing.shardSet(tree, "missing.gguf").isEmpty())
    }

    @Test
    fun recommendationPrefersTheStandardGeneralPurposeQuant() {
        assertEquals(
            "Q4_K_M",
            HfParsing.recommendedQuant(listOf("Q2_K", "IQ3_XS", "Q4_K_M", "F16")),
        )
        assertEquals("IQ4_XS", HfParsing.recommendedQuant(listOf("Q8_0", "IQ4_XS")))
        assertNull(HfParsing.recommendedQuant(emptyList()))
    }

    @Test
    fun parametersFallBackToTheRepositoryName() {
        val info = HfRepoInfo(
            repoId = "Qwen/Qwen2.5-7B-Instruct-GGUF",
            description = "",
            tags = emptyList(),
            pipelineTag = "text-generation",
            gated = false,
            parametersHint = null,
            downloads = 0,
            likes = 0,
            updatedIso = null,
            license = null,
        )
        assertEquals(
            "7B params",
            HfParsing.parametersLabel("Qwen/Qwen2.5-7B-Instruct-GGUF", info, emptyList()),
        )
        assertEquals(
            "135M params",
            HfParsing.parametersLabel(
                "bartowski/SmolLM2-135M-Instruct-GGUF",
                info.copy(parametersHint = null),
                listOf("SmolLM2-135M-Instruct-Q4_K_M.gguf"),
            ),
        )
        assertEquals(
            "unknown",
            HfParsing.parametersLabel("acme/mystery-gguf", info, listOf("mystery.gguf")),
        )
    }

    @Test
    fun searchRowsCarryCapabilityLabelsForTheExploreIcons() {
        val labels = HfParsing.capabilityLabels(listOf("gguf", "vision", "reasoning", "tool-use"))
        assertEquals(listOf("Tool use", "Reasoning", "Vision"), labels)
        assertEquals(listOf("Vision"), HfParsing.capabilityLabels(listOf("image-text-to-text")))
        assertTrue(HfParsing.capabilityLabels(listOf("gguf")).isEmpty())
    }

    @Test
    fun architectureAndCapabilitiesAreDerivedHonestly() {
        val info = HfRepoInfo(
            repoId = "org/coder-chat",
            description = "",
            tags = listOf("gguf", "conversational", "tool-use", "license:apache-2.0"),
            pipelineTag = "text-generation",
            gated = false,
            parametersHint = null,
            downloads = 0,
            likes = 0,
            updatedIso = null,
            license = "apache-2.0",
        )
        assertEquals("qwen2", HfParsing.architecture("qwen2", info, info.repoId))
        assertEquals("unknown", HfParsing.architecture(null, info, info.repoId))
        // "qwen3" is checked before "qwen2", so a qwen3 repo is not misreported.
        assertEquals("qwen3", HfParsing.architecture(null, info, "org/Qwen3-8B-GGUF"))

        val capabilities = HfParsing.capabilities(info, info.repoId)
        assertTrue("Chat" in capabilities)
        assertTrue("Text generation" in capabilities)
        assertTrue("Tool use" in capabilities)
        assertTrue("Code" in capabilities)

        assertTrue("GGUF" in HfParsing.formats(listOf(HfTreeFile("a.gguf", 1, null))))
        assertTrue(
            "Safetensors" in HfParsing.formats(listOf(HfTreeFile("a.safetensors", 1, null))),
        )
    }

    @Test
    fun `company image prefers organization avatar and falls back safely`() {
        val html = """
            <meta property="og:image" content="https://cdn-thumbnails.huggingface.co/social-thumbnails/prism-ml.png">
            <img alt="Hugging Face's logo" class="w-7" src="/front/assets/huggingface_logo-noborder.svg"/>
            <img alt="" class="h-full w-full rounded-lg object-cover" src="https://cdn-avatars.huggingface.co/v1/production/uploads/6920b71747acb07530915d41/mEaEo0tgAYZn-NB6S-nuP.png"/>
        """.trimIndent()
        assertEquals(
            "https://cdn-avatars.huggingface.co/v1/production/uploads/6920b71747acb07530915d41/mEaEo0tgAYZn-NB6S-nuP.png",
            HfParsing.companyImageUrl(html),
        )
        assertEquals(
            "https://cdn-thumbnails.huggingface.co/social-thumbnails/prism-ml.png",
            HfParsing.companyImageUrl(
                """<meta property="og:image" content="x"><img src="https://cdn-thumbnails.huggingface.co/social-thumbnails/prism-ml.png">""",
            ),
        )
        assertEquals(null, HfParsing.companyImageUrl("<html>no image</html>"))
    }
}
