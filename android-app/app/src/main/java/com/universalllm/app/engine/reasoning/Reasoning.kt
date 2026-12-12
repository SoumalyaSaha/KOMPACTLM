package com.universalllm.app.engine.reasoning

/**
 * Reasoning effort requested for the next generation.
 *
 * Additive: [DEFAULT] preserves the model's own behaviour (whatever its chat template
 * does when no reasoning control is passed).
 */
enum class ReasoningEffort { DEFAULT, OFF, LOW, MEDIUM, HIGH }

/** How a model can honour [ReasoningEffort]. */
enum class ReasoningMechanism {
    /** Template understands an on/off switch (e.g. `enable_thinking`). */
    TEMPLATE_ONOFF,

    /** Template understands named levels (e.g. `reasoning_effort`). */
    TEMPLATE_LEVELS,

    /** No template control: enforced with a think-token budget during generation. */
    TOKEN_BUDGET,

    /** Nothing to control: no template variable and no think markers. UI disables the toggle. */
    UNAVAILABLE,
}

/**
 * What the loaded model can do, for the UI toggle.
 *
 * [source] is `template`, `metadata` or `unknown` - never a hardcoded model name.
 */
data class ReasoningCapability(
    val mechanism: ReasoningMechanism,
    val supportsLevels: Boolean,
    val source: String,
    /** User-facing explanation when the control is disabled; empty when it is usable. */
    val reason: String = "",
)

/**
 * Detects reasoning support from the model's chat template (and optional metadata),
 * never from its name. Unknown models fall back to on/off through a token budget.
 */
object ReasoningCapabilityDetector {
    fun detect(chatTemplate: String?, metadata: Map<String, String> = emptyMap()): ReasoningCapability {
        val template = chatTemplate.orEmpty().lowercase()
        val meta = metadata.mapKeys { it.key.lowercase() }

        if (template.contains("reasoning_effort") || meta.containsKey("reasoning_effort")) {
            return ReasoningCapability(ReasoningMechanism.TEMPLATE_LEVELS, supportsLevels = true, source = "template")
        }
        if (template.contains("enable_thinking") || meta.containsKey("enable_thinking")) {
            return ReasoningCapability(ReasoningMechanism.TEMPLATE_ONOFF, supportsLevels = false, source = "template")
        }
        // Think *markers* in the template only (never prose prefixes like "Thinking Process:").
        if (template.contains("think") || meta["reasoning"] == "1") {
            return ReasoningCapability(ReasoningMechanism.TOKEN_BUDGET, supportsLevels = false, source = "metadata")
        }
        return ReasoningCapability(
            ReasoningMechanism.UNAVAILABLE,
            supportsLevels = false,
            source = "unknown",
            reason = "This model exposes no reasoning control (no template switch and no think markers).",
        )
    }

    /** Token budget per effort; -1 means "no budget" (template decides). */
    fun thinkBudget(effort: ReasoningEffort): Int = when (effort) {
        ReasoningEffort.DEFAULT -> -1
        ReasoningEffort.OFF -> 0
        ReasoningEffort.LOW -> 128
        ReasoningEffort.MEDIUM -> 512
        ReasoningEffort.HIGH -> 2048
    }
}
