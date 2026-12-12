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
  val reasoningEffort = MutableStateFlow(com.universalllm.app.engine.reasoning.ReasoningEffort.DEFAULT)
  val reasoningCapability = MutableStateFlow<com.universalllm.app.engine.reasoning.ReasoningCapability?>(null)
  val systemPrompt = MutableStateFlow("")
  val loaded = session.loaded
  val modelCapabilities = session.knownModelCapabilities
  val busy = session.busy
  private val defaults = engine.getDefaults().stateIn(viewModelScope, SharingStarted.Eagerly, ModelDefaults())
  val sampler = combine(defaults, temperatureOverride, topPOverride, topKOverride) { d, t, p, k -> d.uiSampler(t,p,k) }
    .stateIn(viewModelScope, SharingStarted.Eagerly, ModelDefaults().uiSampler(null,null,null))
  init {
    viewModelScope.launch {
      session.loaded.collect { reasoningCapability.value = engine.reasoningCapability() }
    }
  }

  data class SavedChat(val id: Long, val turns: List<ChatMessage>, val authors: Map<Int, String>) {
    val title: String get() = turns.firstOrNull { it.role == "user" }?.content?.lineSequence()?.firstOrNull()?.take(68) ?: "New chat"
  }
  val assistantAuthors = MutableStateFlow<Map<Int, String>>(emptyMap())
  val savedChats = MutableStateFlow<List<SavedChat>>(emptyList())
  private var activeId = 0L
  private var sequence = 0L
  private fun saveCurrent() {
    if (messages.value.isEmpty()) return
    savedChats.value = (listOf(SavedChat(activeId, messages.value, assistantAuthors.value)) +
      savedChats.value.filterNot { it.id == activeId }).take(100)
  }
  fun newChat() {
    if (isGenerating.value) return
    saveCurrent()
    activeId = ++sequence
    messages.value = emptyList()
    assistantAuthors.value = emptyMap()
    input.value = ""
    status.value = null
  }
  fun openChat(id: Long) {
    if (isGenerating.value || activeId == id) return
    val previous = savedChats.value.firstOrNull { it.id == id } ?: return
    saveCurrent()
    activeId = id
    messages.value = previous.turns
    assistantAuthors.value = previous.authors
    input.value = ""
    status.value = null
  }
  private var stopRequested = false
  fun onInputChange(text: String) { input.value = text }

  fun send() {
    val text = input.value.trim()
    if (text.isEmpty() || loaded.value == null || !session.busy.compareAndSet(false, true)) return
    val modelName = loaded.value?.model?.name
    val history = messages.value + ChatMessage("user", text)
    if (modelName != null) assistantAuthors.value = assistantAuthors.value + (history.size to modelName)
    messages.value = history
    saveCurrent()
    input.value = ""
    isGenerating.value = true
    stopRequested = false
    status.value = null
    val params = defaults.value.uiSampler(temperatureOverride.value, topPOverride.value, topKOverride.value)
      .copy(reasoningEffort = reasoningEffort.value)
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
              status.value = if (stats.cancelled) "Generation stopped" else null
              session.lastRequest.value = AppSession.RequestRecord(text, if (stats.cancelled) "Stopped" else "Done", stats.generatedTokens, stats)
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
        saveCurrent()
        isGenerating.value = false
        session.busy.value = false
      }
    }
  }

  private fun reportError(text: String, error: String) {
    if (error.equals("No model is loaded", ignoreCase = true)) session.clearLoaded()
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
