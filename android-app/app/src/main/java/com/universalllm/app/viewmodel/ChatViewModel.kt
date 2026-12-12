package com.universalllm.app.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.universalllm.app.AppSession
import com.universalllm.app.engine.contract.ChatMessage
import com.universalllm.app.engine.contract.Engine
import com.universalllm.app.engine.contract.ModelDefaults
import com.universalllm.app.engine.contract.TokenEvent
import com.universalllm.app.uiSampler
import com.universalllm.app.withUiSystemPrompt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class ChatViewModel(private val engine: Engine, private val session: AppSession) : ViewModel() {
  val messages = MutableStateFlow<List<ChatMessage>>(emptyList())
  val input = MutableStateFlow("")
  val isGenerating = MutableStateFlow(false)
  val status = MutableStateFlow<String?>(null)
  val showSettings = MutableStateFlow(false)
  val temperatureOverride = MutableStateFlow<Float?>(null)
  val topPOverride = MutableStateFlow<Float?>(null)
  val topKOverride = MutableStateFlow<Int?>(null)
  val maxTokensOverride = MutableStateFlow<Int?>(null)
  val systemPrompt = MutableStateFlow("")
  val loaded = session.loaded
  val busy = session.busy
  private val defaults = engine.getDefaults().stateIn(viewModelScope, SharingStarted.Eagerly, ModelDefaults())
  val sampler = combine(
    defaults,
    temperatureOverride,
    topPOverride,
    topKOverride,
    maxTokensOverride,
  ) { d, t, p, k, m ->
    d.uiSampler(t, p, k).copy(maxTokens = (m ?: d.maxTokens).coerceIn(1, 32_768))
  }.stateIn(viewModelScope, SharingStarted.Eagerly, ModelDefaults().uiSampler(null, null, null))
  private var stopRequested = false
  fun onInputChange(text: String) { input.value = text }

  fun send() {
    val text = input.value.trim()
    if (text.isEmpty() || loaded.value == null || !session.busy.compareAndSet(false, true)) return
    val history = messages.value + ChatMessage("user", text)
    messages.value = history
    input.value = ""
    isGenerating.value = true
    stopRequested = false
    status.value = null
    val params = sampler.value
    val prompt = withUiSystemPrompt(history, systemPrompt.value)
    viewModelScope.launch {
      val answer = StringBuilder()
      var terminal = false
      try {
        if (stopRequested) {
          status.value = "Generation stopped"
          session.lastRequest.value = AppSession.RequestRecord(text, "Stopped", 0)
          return@launch
        }
        engine.generate(prompt, params).collect { event ->
          if (!terminal) when (event) {
            is TokenEvent.Token -> {
              answer.append(event.text)
              messages.value = history + ChatMessage("assistant", answer.toString())
            }
            is TokenEvent.Done -> {
              terminal = true
              val stats = event.stats
              status.value = when {
                stats.cancelled -> "Generation stopped"
                stats.hitOutputLimit ->
                  "Stopped at the ${stats.generatedTokens}-token output limit. Raise Max output tokens in the chat settings."
                else -> null
              }
              session.lastRequest.value = AppSession.RequestRecord(
                text,
                when {
                  stats.cancelled -> "Stopped"
                  stats.hitOutputLimit -> "Limit"
                  else -> "Done"
                },
                stats.generatedTokens,
                stats,
              )
            }
            is TokenEvent.Error -> {
              terminal = true
              reportError(text, event.message)
            }
          }
        }
        if (!terminal) reportError(text, "Generation ended without a result.")
      } catch (e: CancellationException) {
        throw e
      } catch (e: Exception) {
        reportError(text, e.message ?: "Generation failed.")
      } finally {
        stopRequested = false
        isGenerating.value = false
        session.busy.value = false
      }
    }
  }

  private fun reportError(text: String, error: String) {
    if (error.equals("No model is loaded", ignoreCase = true) ||
        error.contains("no model loaded", ignoreCase = true)) session.clearLoaded()
    status.value = error
    session.lastRequest.value = AppSession.RequestRecord(text, "Failed", 0)
  }

  fun stop() {
    if (!isGenerating.value || stopRequested) return
    stopRequested = true
    status.value = "Stopping…"
    engine.cancelGeneration() // Keep collecting to receive Done(cancelled=true).
  }

  override fun onCleared() { if (isGenerating.value) engine.cancelGeneration() }
}
