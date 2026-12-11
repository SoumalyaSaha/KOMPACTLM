package com.universalllm.app.engine.planner

import com.universalllm.app.engine.JsonValue

/**
 * Memory guardrail presets (BUILD_SPEC §6.4): the percent of **MemAvailable** a model may claim.
 *
 * `Off` is deliberately not a number in the spec. Treating it as "no reserve" (100 % of what the
 * kernel says is available) is the literal reading, and it is why the UI labels it
 * "Not Recommended": the system needs headroom too.
 */
enum class GuardrailPreset(val label: String, val fraction: Double) {
    Off("Off (Not Recommended)", 1.00),
    Relaxed("Relaxed", 0.75),
    Balanced("Balanced", 0.60),
    Strict("Strict", 0.50),
    ;

    companion object {
        val default: GuardrailPreset = Balanced
    }
}

/**
 * Guardrail plus an optional custom limit. [customBytes] wins when non-null, which is what the
 * "Custom (user GB)" radio button sets.
 */
data class Guardrail(
    val preset: GuardrailPreset = GuardrailPreset.default,
    val customBytes: Long? = null,
) {
    fun budgetBytes(memAvailableBytes: Long): Long {
        val custom = customBytes
        if (custom != null && custom > 0) return minOf(custom, memAvailableBytes)
        return (memAvailableBytes * preset.fraction).toLong().coerceAtLeast(0)
    }

    companion object {
        val balanced = Guardrail()
        fun custom(gib: Double): Guardrail =
            Guardrail(GuardrailPreset.Off, (gib * 1024 * 1024 * 1024).toLong())

        /** §7 `guardJson`: `{"preset":"Balanced"}` or `{"customBytes":4294967296}`. */
        fun fromJson(json: JsonValue): Guardrail {
            val presetName = json.str("preset")
            val preset = GuardrailPreset.entries.firstOrNull { it.name.equals(presetName, true) }
                ?: GuardrailPreset.default
            val custom = json.field("customBytes")?.longOrNull()?.takeIf { it > 0L }
            return Guardrail(preset, custom)
        }
    }
}
