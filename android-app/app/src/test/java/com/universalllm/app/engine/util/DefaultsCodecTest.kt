package com.universalllm.app.engine.util

import com.universalllm.app.engine.contract.ModelDefaults
import com.universalllm.app.engine.planner.KvType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/**
 * `SharedPreferences` is user-editable and survives OTA downgrades, so the codec has to be
 * defensive: a bad value must degrade to the documented default, never reach the planner.
 */
class DefaultsCodecTest {

    @Test
    fun `round trip preserves every sanitised field`() {
        val defaults = ModelDefaults(
            minAutoFitCtx = 4096,
            guardrail = "Strict",
            kvType = "q4_0",
            threads = 6,
            temperature = 0.35f,
            topP = 0.8f,
            topK = 64,
            maxTokens = 1024,
            prefetch = true,
            hfToken = "hf_example",
        )
        assertEquals(defaults, DefaultsCodec.decode(DefaultsCodec.encode(defaults)))
    }

    @Test
    fun `blank and corrupt payloads fall back to defaults`() {
        assertEquals(ModelDefaults(), DefaultsCodec.decode(""))
        assertEquals(ModelDefaults(), DefaultsCodec.decode("not json"))
        assertEquals(ModelDefaults(), DefaultsCodec.decode("{"))
    }

    @Test
    fun `out of range numbers are clamped`() {
        val decoded = DefaultsCodec.decode(
            """{"v":1,"minAutoFitCtx":1,"guardrail":"Strict","kvType":"q4_0","threads":99,
               "temperature":-1.0,"topP":0.0,"topK":0,"maxTokens":1000000}""",
        )
        assertEquals(512, decoded.minAutoFitCtx)
        assertEquals(16, decoded.threads)
        assertEquals(0f, decoded.temperature, 0.0001f)
        assertEquals(0.01f, decoded.topP, 0.0001f)
        assertEquals(1, decoded.topK)
        assertEquals(32_768, decoded.maxTokens)
    }

    @Test
    fun `unknown enum names fall back instead of crashing`() {
        val decoded = DefaultsCodec.decode(
            """{"v":1,"guardrail":"Turbo","kvType":"q2_9","threads":4}""",
        )
        assertEquals(ModelDefaults().guardrail, decoded.guardrail)
        assertEquals(ModelDefaults().kvType, decoded.kvType)
        assertEquals(4, decoded.threads)
    }

    @Test
    fun `guardrail matching ignores case`() {
        val decoded = DefaultsCodec.decode("""{"v":1,"guardrail":"relaxed"}""")
        assertEquals("Relaxed", decoded.guardrail)
    }

    @Test
    fun `kv type lookup is for the wire name, not the enum constant`() {
        assertEquals(KvType.Q8_0, DefaultsCodec.kvTypeOrNull("Q8_0"))
        assertEquals(KvType.Q4_0, DefaultsCodec.kvTypeOrNull("q4_0"))
        assertEquals(KvType.F16, DefaultsCodec.kvTypeOrNull("f16"))
        assertNull(DefaultsCodec.kvTypeOrNull("f32"))
        assertNull(DefaultsCodec.kvTypeOrNull(""))
    }
}
