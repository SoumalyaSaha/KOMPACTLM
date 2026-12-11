package com.universalllm.app.engine.store

import java.nio.file.Files
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class LocalModelStoreTest {

    private lateinit var dir: java.io.File
    private lateinit var store: LocalModelStore

    @Before
    fun setUp() {
        dir = Files.createTempDirectory("ullm-models").toFile()
        store = LocalModelStore(dir)
    }

    @After
    fun tearDown() {
        dir.deleteRecursively()
    }

    private fun write(name: String, size: Int): java.io.File =
        java.io.File(dir, name).apply { writeBytes(ByteArray(size) { 7 }) }

    @Test
    fun listsGgufsButNotPartialsOrContinuationShards() {
        write("alpha-Q4_K_M.gguf", 10)
        write("split-00001-of-00002.gguf", 10)
        write("split-00002-of-00002.gguf", 20)
        write("incomplete.gguf.part", 5)
        java.io.File(dir, "notes.txt").writeText("ignored")

        val models = store.list()

        assertEquals(2, models.size)
        val alpha = models.single { it.name == "alpha-Q4_K_M" }
        assertEquals("Q4_K_M", alpha.quant)
        assertEquals("GGUF", alpha.format)
        assertEquals(10L, alpha.sizeBytes)
        assertEquals("never", alpha.lastUsedAgo)

        // The split model is one row sized as the whole set.
        assertEquals(30L, models.single { it.name.startsWith("split") }.sizeBytes)
    }

    @Test
    fun lastUsedSurvivesANewStoreInstance() {
        val alpha = write("alpha.gguf", 10)
        store.recordUse(alpha.absolutePath)

        val reopened = LocalModelStore(dir)
        val model = reopened.list().single()
        assertEquals("just now", model.lastUsedAgo)
    }

    @Test
    fun deletingASplitModelRemovesEveryShardAndItsPartial() {
        val first = write("split-00001-of-00002.gguf", 10)
        val second = write("split-00002-of-00002.gguf", 20)
        write("split-00002-of-00002.gguf.part", 3)

        assertTrue(store.delete(first.absolutePath))

        assertFalse(first.exists())
        assertFalse(second.exists())
        assertFalse(java.io.File(dir, "split-00002-of-00002.gguf.part").exists())
        assertTrue(store.list().isEmpty())
    }

    @Test
    fun deletingAlsoDropsTheIndexEntry() {
        val alpha = write("alpha.gguf", 10)
        store.recordUse(alpha.absolutePath)
        store.delete(alpha.absolutePath)

        // A fresh file with the same name must not inherit the old timestamp.
        write("alpha.gguf", 10)
        assertEquals("never", LocalModelStore(dir).list().single().lastUsedAgo)
    }

    @Test
    fun aCorruptIndexIsIgnoredRatherThanFatal() {
        write("alpha.gguf", 10)
        java.io.File(dir, ".ullm-models.json").writeText("{not json")

        val models = store.list()
        assertEquals(1, models.size)
        assertEquals("never", models.single().lastUsedAgo)
    }

    @Test
    fun deletingAMissingModelIsFalse() {
        assertFalse(store.delete(java.io.File(dir, "nope.gguf").absolutePath))
    }
}
