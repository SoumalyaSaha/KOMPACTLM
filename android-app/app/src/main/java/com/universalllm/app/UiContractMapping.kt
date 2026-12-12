package com.universalllm.app

import com.universalllm.app.engine.contract.ChatMessage
import com.universalllm.app.engine.contract.LoadConfig
import com.universalllm.app.engine.contract.ModelDefaults
import com.universalllm.app.engine.contract.SamplerParams

internal fun ModelDefaults.uiLoadConfig(requestedContext: Int? = null, allowStreamed: Boolean = false) =
  LoadConfig(
    nCtx = requestedContext,
    nThreads = threads.takeIf { it > 0 },
    guardrail = guardrail,
    kvType = kvType,
    allowStreamed = allowStreamed,
  )

internal fun ModelDefaults.uiSampler(temperatureOverride: Float?, topPOverride: Float?, topKOverride: Int?) =
  SamplerParams(
    temperature = (temperatureOverride ?: temperature).coerceIn(0f, 2f),
    topP = (topPOverride ?: topP).coerceIn(.01f, 1f),
    topK = (topKOverride ?: topK).coerceIn(1, 200),
    maxTokens = maxTokens.coerceIn(1, 32768),
  )

internal fun withUiSystemPrompt(history: List<ChatMessage>, systemPrompt: String): List<ChatMessage> {
  val text = systemPrompt.trim()
  return if (text.isEmpty() || history.any { it.role == "system" }) history
  else listOf(ChatMessage("system", text)) + history
}
