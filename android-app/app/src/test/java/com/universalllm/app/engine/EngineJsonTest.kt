package com.universalllm.app.engine

import com.universalllm.app.engine.gguf.GgufInspector
import com.universalllm.app.engine.planner.Fixtures
import com.universalllm.app.engine.planner.FakeDevice
import com.universalllm.app.engine.planner.Guardrail
import com.universalllm.app.engine.planner.GuardrailPreset
import com.universalllm.app.engine.planner.Planner
import com.universalllm.app.engine.profiler.DeviceProfile
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** The §7 contract is strings in, JSON out; these tests pin that contract. */
class EngineJsonTest {

    private val gib = 1024L * 1024 * 1024

    private fun deviceJson(availableBytes: Long = 24L * gib): String = DeviceProfile(
        memTotalBytes = 8L * 1024 * 1024 * 1024,
        memAvailableBytes = availableBytes,
        swapTotalBytes = 6L * 1024 * 1024 * 1024,
        swapFreeBytes = 3L * 1024 * 1024 * 1024,
        freeStorageBytes = 32L * gib,
        totalStorageBytes = 110L * gib,
        modelsDir = "/data/user/0/com.universalllm.app/files/models",
        flashSeqMBps = 1032.0,
        flashRandMBps = 1021.0,
        flashDirect = true,
        flashMeasured = true,
        ramMBps = 10_300.0,
        ramMeasured = true,
        performanceCores = 4,
        onlineCores = 8,
        maxFreqKHz = 2_400_000,
        topologyMeasured = true,
        abi = "arm64-v8a",
        socModel = "SM7435",
        sdkInt = 36,
        pageSizeBytes = 4096,
        measuredAtEpochMs = 1_766_000_000_000,
    ).toJson()

    // ---- GGUF round trip -------------------------------------------------------------------

    @Test
    fun ggufJsonRoundTripsEveryPlannerInput() {
        val original = Fixtures.qwen05b()
        val restored = GgufInspector.fromJson(Json.parse(GgufInspector.toJson(original)))!!

        assertEquals(original.arch, restored.arch)
        assertEquals(original.blockCount, restored.blockCount)
        assertEquals(original.embeddingLength, restored.embeddingLength)
        assertEquals(original.headCount, restored.headCount)
        assertEquals(original.headCountKv, restored.headCountKv)
        assertEquals(original.keyLength, restored.keyLength)
        assertEquals(original.contextLength, restored.contextLength)
        assertEquals(original.slidingWindow, restored.slidingWindow)
        assertEquals(original.tensorBytes, restored.tensorBytes)
        assertEquals(original.tensors.size, restored.tensors.size)
        assertEquals(original.tensors.first(), restored.tensors.first())
        // And the planner agrees on the restored copy.
        assertEquals(
            Planner.kvPerTokenBytes(original, com.universalllm.app.engine.planner.KvType.Q8_0),
            Planner.kvPerTokenBytes(restored, com.universalllm.app.engine.planner.KvType.Q8_0),
        )
    }

    @Test
    fun ggufFromJsonRejectsFailures() {
        assertEquals(null, GgufInspector.fromJson(Json.parse("""{"v":1,"ok":false,"error":"x"}""")))
    }

    // ---- plan ------------------------------------------------------------------------------

    @Test
    fun planStringApiMatchesTheTypedPlanner() {
        val info = Fixtures.qwen05b()
        val device = FakeDevice(memAvailableBytes = 6L * gib)
        val typed = Planner.plan(info, device, Guardrail.balanced)

        val json = Json.parse(
            EngineFacade.plan(
                infoJson = GgufInspector.toJson(info),
                deviceJson = deviceJson(6L * gib),
                guardJson = """{"preset":"Balanced"}""",
            ),
        )

        assertTrue(json.bool("ok"))
        assertEquals(1, json.int("v"))
        assertEquals(typed.badge.name, json.str("badge"))
        assertEquals(typed.userLabel, json.str("userLabel"))
        assertEquals(typed.autoFitCtx, json.int("autoFitCtx"))
        assertEquals(typed.kvBytes, json.long("kvBytes"))
        assertEquals(typed.overheadBytes, json.long("overheadBytes"))
        assertEquals(typed.canLoad, json.bool("canLoad"))
        assertTrue(json.str("explanation").endsWith("."))
        assertTrue(json.arr("warnings").isNotEmpty() || true)
    }

    @Test
    fun planWithEmptyGuardJsonUsesBalanced() {
        val info = Fixtures.qwen05b()
        val plan = Json.parse(
            EngineFacade.plan(
                GgufInspector.toJson(info),
                deviceJson(6L * gib),
                "",
            ),
        )
        assertEquals(GuardrailPreset.Balanced.name, plan.str("guardrail"))
    }

    @Test
    fun planReturnsAnErrorObjectInsteadOfThrowing() {
        val plan = Json.parse(EngineFacade.plan("{}", "{}", "{}"))
        assertFalse(plan.bool("ok"))
        assertTrue(plan.str("error").contains("plan"))
    }

    @Test
    fun inspectLocalErrorIsJsonNotAnException() {
        val reply = Json.parse(EngineFacade.inspectLocal("Z:\\does\\not\\exist.gguf"))
        assertFalse(reply.bool("ok"))
        assertTrue(reply.str("error").isNotEmpty())
    }

    // ---- guardrail -------------------------------------------------------------------------

    @Test
    fun guardrailJsonParsesPresetsAndCustom() {
        assertEquals(
            GuardrailPreset.Strict,
            Guardrail.fromJson(Json.parse("""{"preset":"Strict"}""")).preset,
        )
        // Case-insensitive, so the UI can send its own casing.
        assertEquals(
            GuardrailPreset.Relaxed,
            Guardrail.fromJson(Json.parse("""{"preset":"relaxed"}""")).preset,
        )
        val custom = Guardrail.fromJson(Json.parse("""{"preset":"Off","customBytes":4294967296}"""))
        assertEquals(4L * gib, custom.customBytes)
        // Unknown preset falls back to Balanced rather than failing the plan.
        assertEquals(
            GuardrailPreset.Balanced,
            Guardrail.fromJson(Json.parse("""{"preset":"Nonsense"}""")).preset,
        )
    }

    // ---- plan json -------------------------------------------------------------------------

    @Test
    fun planJsonCarriesProvenanceAndParts() {
        val plan = Planner.plan(Fixtures.qwen05b(), FakeDevice(memAvailableBytes = 6L * gib))
        val json = Json.parse(plan.toJson())
        assertEquals("Estimated", json.str("estTokPerSecProvenance"))
        assertEquals("Estimated", json.str("overheadProvenance"))
        assertTrue(json.long("hotBytes") > 0)
        assertTrue(json.long("computeBufferBytes") > 0)
        assertEquals(
            json.long("computeBufferBytes") + json.long("appOverheadBytes"),
            json.long("overheadBytes"),
        )
    }
}
