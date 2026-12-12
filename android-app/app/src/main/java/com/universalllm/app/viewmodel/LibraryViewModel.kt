package com.universalllm.app.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.universalllm.app.AppSession
import com.universalllm.app.engine.contract.*
import com.universalllm.app.uiLoadConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.*
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class LibraryViewModel(
  private val engine: Engine, private val session: AppSession,
  private val io: CoroutineDispatcher = Dispatchers.IO,
) : ViewModel() {
  val models = MutableStateFlow<List<LocalModel>>(emptyList())
  val filter = MutableStateFlow("")
  val isLoading = MutableStateFlow(true)
  val loadingPath = MutableStateFlow<String?>(null)
  val deleteCandidate = MutableStateFlow<LocalModel?>(null)
  /** A streamed-tier load waiting for the user's confirmation. Nothing is loaded yet. */
  val confirmCandidate = MutableStateFlow<LoadState.NeedsConfirmation?>(null)
  val notice = MutableStateFlow<String?>(null)
  val busy = session.busy
  val loaded = session.loaded
  private val defaults = engine.getDefaults().stateIn(viewModelScope, SharingStarted.Eagerly, ModelDefaults())

  init {
    viewModelScope.launch {
      engine.listLocalModels().catch {
        notice.value = it.message ?: "Could not read the model library."
        isLoading.value = false
      }.collect { models.value = it; isLoading.value = false }
    }
  }
  val requestedContext = session.requestedContext

  /**
   * Context slider value for the next load: null = AutoFit (the planner's maximum safe
   * context). A custom value is snapped to the engine's 64-token grid and clamped, and the
   * engine still enforces autoFitCtx as the ceiling.
   */
  fun requestContext(tokens: Int?) {
    session.requestedContext.value = tokens?.let { roundContextTokens(it) }
  }

  /** User accepted the streamed tier: retry with consent. */
  fun confirmStreamedLoad() {
    val candidate = confirmCandidate.value ?: return
    confirmCandidate.value = null
    val model = models.value.firstOrNull { it.path == candidate.path } ?: return
    load(model, allowStreamed = true)
  }

  /** User declined: only the dialog state changes; the loaded model is untouched. */
  fun cancelStreamedLoad() { confirmCandidate.value = null }

  fun onFilterChange(text: String) { filter.value = text }
  fun requestDelete(model: LocalModel) { if (!busy.value) deleteCandidate.value = model }
  fun dismissDelete() { deleteCandidate.value = null }

  fun confirmDelete() {
    val model = deleteCandidate.value ?: return
    if (!busy.compareAndSet(false, true)) return
    deleteCandidate.value = null
    notice.value = null
    viewModelScope.launch {
      try {
        if (session.loaded.value?.model?.path == model.path || session.uncertainPath.value != null) {
          engine.eject().firstOrNull() ?: error("No eject result; model was not deleted.")
          session.clearLoaded()
        }
        withContext(io) { engine.deleteModel(model.path) }
      } catch (e: CancellationException) { throw e }
      catch (e: Exception) { notice.value = e.message ?: "Model could not be deleted." }
      finally { busy.value = false }
    }
  }

  fun load(model: LocalModel, allowStreamed: Boolean = false) {
    if (!busy.compareAndSet(false, true)) return
    loadingPath.value = model.path
    notice.value = null
    viewModelScope.launch {
      try {
        when (val event = engine.loadModel(
          model.path,
          defaults.value.uiLoadConfig(session.requestedContext.value, allowStreamed),
        ).firstOrNull { it !is LoadState.Loading }) {
          is LoadState.NeedsConfirmation -> {
            // Nothing was loaded or freed: show the dialog, keep the current model as is.
            confirmCandidate.value = event
          }
          is LoadState.Loaded -> {
            confirmCandidate.value = null
            val loadedModel = models.value.firstOrNull { it.path == event.path }
              ?: model.takeIf { it.path == event.path }
            if (loadedModel != null) { session.uncertainPath.value = null; session.loaded.value = AppSession.Loaded(loadedModel, event) }
            else { session.clearLoaded(); notice.value = "Loaded path is not in the model library." }
          }
          is LoadState.Failed -> {
            // Public Failed does not say whether a previous model survived. Do not assert it did.
            session.markUnknown()
            notice.value = listOfNotNull(event.error, event.explanation).distinct().joinToString("\n")
          }
          else -> { session.markUnknown(); notice.value = "Load ended without a result." }
        }
      } catch (e: CancellationException) { throw e }
      catch (e: Exception) { session.markUnknown(); notice.value = e.message ?: "Model failed to load." }
      finally { loadingPath.value = null; busy.value = false }
    }
  }
}

/** Nearest 64-token grid inside the engine's supported range (512..32768). */
internal fun roundContextTokens(tokens: Int): Int =
  ((tokens.coerceIn(512, 32_768) + 32) / 64 * 64).coerceIn(512, 32_768)
