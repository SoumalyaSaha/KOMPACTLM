package com.universalllm.app.engine.util

import com.universalllm.app.engine.Json
import com.universalllm.app.engine.contract.ModelDefaults
import com.universalllm.app.engine.planner.GuardrailPreset
import com.universalllm.app.engine.planner.KvType

/**
 * Serialises [ModelDefaults] for `SharedPreferences` and rejects nonsense on the way back in.
 *
 * Persisted settings are user-editable (and an OTA can leave an older file behind), so every
 * numeric field is clamped and every enum falls back to the documented default instead of
 * letting a bad value reach the planner or the sampler.
 */
object DefaultsCodec {

    private val KV_TYPES = setOf("q8_0", "q4_0", "f16")

    fun encode(defaults: ModelDefaults): String = Json.obj(
        "v" to 1,
        "minAutoFitCtx" to defaults.minAutoFitCtx,
        "guardrail" to defaults.guardrail,
        "kvType" to defaults.kvType,
        "threads" to defaults.threads,
        "temperature" to defaults.temperature,
        "topP" to defaults.topP,
        "topK" to defaults.topK,
        "maxTokens" to defaults.maxTokens,
        "prefetch" to defaults.prefetch,
        "hfToken" to defaults.hfToken,
    )

    fun decode(text: String): ModelDefaults {
        if (text.isBlank()) return ModelDefaults()
        val json = try {
            Json.parse(text)
        } catch (_: Exception) {
            return ModelDefaults()
        }

        val guardrail = json.str("guardrail").let { name ->
            GuardrailPreset.entries.firstOrNull { it.name.equals(name, ignoreCase = true) }?.name
                ?: ModelDefaults().guardrail
        }
        val kvType = json.str("kvType").lowercase().takeIf { it in KV_TYPES }
            ?: ModelDefaults().kvType

        return ModelDefaults(
            minAutoFitCtx = json.int("minAutoFitCtx").coerceIn(512, 32_768),
            guardrail = guardrail,
            kvType = kvType,
            threads = json.int("threads").coerceIn(0, 16),
            temperature = json.double("temperature").toFloat().coerceIn(0.0f, 2.0f),
            topP = json.double("topP").toFloat().coerceIn(0.01f, 1.0f),
            topK = json.int("topK").coerceIn(1, 200),
            maxTokens = json.int("maxTokens").coerceIn(1, 32_768),
            prefetch = json.bool("prefetch"),
            hfToken = json.str("hfToken").trim(),
        )
    }

    /** `"Balanced"` / `"q8_0"` as exposed by the settings screen. */
    fun kvTypeOrNull(name: String): KvType? =
        KvType.entries.firstOrNull { it.wireName.equals(name, ignoreCase = true) }
}
