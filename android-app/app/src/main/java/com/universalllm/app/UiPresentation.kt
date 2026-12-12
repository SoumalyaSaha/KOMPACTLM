package com.universalllm.app

import com.universalllm.app.engine.reasoning.ReasoningCapability
import com.universalllm.app.engine.reasoning.ReasoningMechanism

/**
 * How the Chat screen renders the reasoning control. Purely capability-driven:
 * no model name is ever inspected here.
 */
internal enum class ReasoningChoices { Levels, Toggle, Unavailable }

internal fun reasoningChoices(capability: ReasoningCapability?): ReasoningChoices = when {
    capability == null || capability.mechanism == ReasoningMechanism.UNAVAILABLE -> ReasoningChoices.Unavailable
    capability.supportsLevels -> ReasoningChoices.Levels
    else -> ReasoningChoices.Toggle
}

/** One-line explanation for a disabled control; empty when the control is usable. */
internal fun reasoningExplanation(capability: ReasoningCapability?): String = when {
    capability == null -> "Load a model to control reasoning."
    capability.mechanism == ReasoningMechanism.UNAVAILABLE ->
        capability.reason.ifEmpty { "This model exposes no reasoning control." }
    else -> ""
}

// Display-only: preserve the full engine answer in the conversation. Reveal a partial
// word only after completion or a break boundary. Unbroken scripts are never starved.
internal fun streamBoundary(text: String): Int {
    if (text.isEmpty() || text.last().isWhitespace()) return text.length
    val tail = text.lastIndexOfAny(charArrayOf(' ', '\n', '\t', '\r')) + 1
    return if (text.length - tail > 24 || text.last().code in 0x3040..0x9FFF) text.length else tail
}

internal fun cpuBand(value: Float): Int = when {
    value < 35f -> 0
    value < 75f -> 1
    else -> 2
}
