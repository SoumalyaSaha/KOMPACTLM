package com.universalllm.app.engine.reasoning

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ReasoningCapabilityTest {

    private val qwenTemplate = """
        {% for message in messages %}{{ message.content }}{% endfor %}
        {% if enable_thinking %}{{ ' thinking' }}{% else %}{{ '</think>' }}{% endif %}
    """.trimIndent()

    private val gptOssTemplate = """
        <|start|>system<|message|>Reasoning: {{ reasoning_effort }}<|end|>
    """.trimIndent()

    private val thinkOnlyTemplate = "<|im_start|>assistant{{ ' think' }}"

    @Test
    fun detectsOnOffSwitchFromTheTemplate() {
        val cap = ReasoningCapabilityDetector.detect(qwenTemplate)
        assertEquals(ReasoningMechanism.TEMPLATE_ONOFF, cap.mechanism)
        assertFalse(cap.supportsLevels)
        assertEquals("template", cap.source)
    }

    @Test
    fun detectsLevelsFromTheTemplate() {
        val cap = ReasoningCapabilityDetector.detect(gptOssTemplate)
        assertEquals(ReasoningMechanism.TEMPLATE_LEVELS, cap.mechanism)
        assertTrue(cap.supportsLevels)
    }

    @Test
    fun thinkMarkerWithoutASwitchFallsBackToBudget() {
        val cap = ReasoningCapabilityDetector.detect(thinkOnlyTemplate)
        assertEquals(ReasoningMechanism.TOKEN_BUDGET, cap.mechanism)
        assertFalse(cap.supportsLevels)
    }

    @Test
    fun unknownModelWithoutMarkersIsUnavailableAndExplained() {
        val cap = ReasoningCapabilityDetector.detect(null)
        assertEquals(ReasoningMechanism.UNAVAILABLE, cap.mechanism)
        assertFalse(cap.supportsLevels)
        assertEquals("unknown", cap.source)
        assertTrue("UI needs an explanation when disabled", cap.reason.isNotEmpty())
    }

    /** The real Inkling template from the shipped GGUF: it declares reasoning_effort levels. */
    @Test
    fun realInklingTemplateReportsLevels() {
        val template = javaClass.classLoader!!
            .getResourceAsStream("inkling-chat-template.txt")!!
            .bufferedReader().readText()
        val cap = ReasoningCapabilityDetector.detect(template)
        assertEquals(ReasoningMechanism.TEMPLATE_LEVELS, cap.mechanism)
        assertTrue(cap.supportsLevels)
        assertEquals("template", cap.source)
        assertTrue(cap.reason.isEmpty())
    }

    @Test
    fun metadataCanDeclareLevelsWhenTheTemplateHasNoText() {
        val cap = ReasoningCapabilityDetector.detect(null, mapOf("reasoning_effort" to "low"))
        assertEquals(ReasoningMechanism.TEMPLATE_LEVELS, cap.mechanism)
        assertTrue(cap.supportsLevels)
    }

    @Test
    fun defaultPreservesBehaviourAndOffIsZeroBudget() {
        assertEquals(-1, ReasoningCapabilityDetector.thinkBudget(ReasoningEffort.DEFAULT))
        assertEquals(0, ReasoningCapabilityDetector.thinkBudget(ReasoningEffort.OFF))
        assertEquals(128, ReasoningCapabilityDetector.thinkBudget(ReasoningEffort.LOW))
        assertEquals(512, ReasoningCapabilityDetector.thinkBudget(ReasoningEffort.MEDIUM))
        assertEquals(2048, ReasoningCapabilityDetector.thinkBudget(ReasoningEffort.HIGH))
    }
}
