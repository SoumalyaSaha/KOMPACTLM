package com.universalllm.app.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.universalllm.app.AppSession
import com.universalllm.app.engine.contract.*
import com.universalllm.app.uiLoadConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.*
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class LibraryViewModel(
  private val engine: Engine,
  private val session: AppSession,
  private val ioDispatcher: kotlinx.coroutines.CoroutineDispatcher = Dispatchers.IO,
) : ViewModel() {
  val models = MutableStateFlow<List<LocalModel>>(emptyList())
  val filter = MutableStateFlow("")
  val isLoading = MutableStateFlow(true)
  val loadingPath = MutableStateFlow<String?>(null)
  val deleteCandidate = MutableStateFlow<LocalModel?>(null)
  val notice = MutableStateFlow<String?>(null)
  val busy = session.busy
  val loaded = session.loaded

  // Kept in the ViewModel (Activity-scoped) rather than in composable `rememberSaveable` state:
  // the Library tab is removed from composition when another tab is selected, which used to
  // reset the user's chosen context window. Survives tab switches + rotation.
  val autoFitContext = MutableStateFlow(true)
  val contextLength = MutableStateFlow(4096)

  private val defaults = engine.getDefaults().stateIn(viewModelScope, SharingStarted.Eagerly, ModelDefaults())

  init {
    viewModelScope.launch {
      engine.listLocalModels().catch {
        notice.value = it.message ?: "Could not read the model library."
        isLoading.value = false
      }.collect { models.value = it; isLoading.value = false }
    }
  }
  fun onFilterChange(text: String) { filter.value = text }
  fun requestDelete(model: LocalModel) { if (!busy.value) deleteCandidate.value = model }
  fun dismissDelete() { deleteCandidate.value = null }

  /**
   * Dragging the slider means "custom". Values snap to 64 tokens so the thumb is stable while
   * still allowing sensible sizes (2048, 4096, 8192...) instead of the old 252-token ticks.
   */
  fun chooseCustomContext(tokens: Int) {
    autoFitContext.value = false
    setContextLength(tokens)
  }

  fun setContextLength(tokens: Int) {
    contextLength.value = roundContextTokens(tokens)
  }

  fun setAutoFit(enabled: Boolean) { autoFitContext.value = enabled }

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
        withContext(ioDispatcher) { engine.deleteModel(model.path) }
      } catch (e: CancellationException) { throw e }
      catch (e: Exception) { notice.value = e.message ?: "Model could not be deleted." }
      finally { busy.value = false }
    }
  }

  fun load(model: LocalModel, requestedCtx: Int? = null) {
    if (!busy.compareAndSet(false, true)) return
    loadingPath.value = model.path
    notice.value = null
    viewModelScope.launch {
      try {
        when (val event = engine.loadModel(
            model.path,
            defaults.value.uiLoadConfig().copy(nCtx = requestedCtx),
          ).firstOrNull { it !is LoadState.Loading }) {
          is LoadState.Loaded -> {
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

/** Shared by the slider + any future text entry; keeps the request on a 64-token boundary. */
internal fun roundContextTokens(tokens: Int): Int {
  val clamped = tokens.coerceIn(MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS)
  return ((clamped + CONTEXT_STEP / 2) / CONTEXT_STEP) * CONTEXT_STEP
}

internal const val MIN_CONTEXT_TOKENS = 512
internal const val MAX_CONTEXT_TOKENS = 32_768
internal const val CONTEXT_STEP = 64
