package com.universalllm.app.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.universalllm.app.AppSession
import com.universalllm.app.engine.contract.Engine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.firstOrNull
import kotlinx.coroutines.launch

class LoadedViewModel(private val engine: Engine, private val session: AppSession) : ViewModel() {
  val loaded = session.loaded
  val lastRequest = session.lastRequest
  val busy = session.busy
  val isEjecting = MutableStateFlow(false)
  val error = MutableStateFlow<String?>(null)
  fun eject() {
    if (!busy.compareAndSet(false,true)) return
    isEjecting.value = true
    error.value = null
    viewModelScope.launch {
      try {
        engine.eject().firstOrNull() ?: kotlin.error("No eject result.")
        session.clearLoaded() // wasLoaded=false is a successful no-op.
      } catch (e: CancellationException) { throw e }
      catch (e: Exception) { error.value = e.message ?: "Could not eject the model." }
      finally { isEjecting.value = false; busy.value = false }
    }
  }
}
