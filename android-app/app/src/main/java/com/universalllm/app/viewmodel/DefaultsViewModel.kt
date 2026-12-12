package com.universalllm.app.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.universalllm.app.engine.contract.Engine
import com.universalllm.app.AppSession
import com.universalllm.app.engine.contract.ModelDefaults
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch

class DefaultsViewModel(private val engine: Engine, private val session: AppSession = AppSession()) : ViewModel() {
  val defaults = MutableStateFlow<ModelDefaults?>(null)
  val requestedContext = session.requestedContext
  fun requestContext(value: Int?) { if (value == null || value in setOf(2048, 4096, 8192)) requestedContext.value = value }
  init { viewModelScope.launch { engine.getDefaults().collect { defaults.value = it } } }
  fun update(transform: (ModelDefaults) -> ModelDefaults) {
    val current = defaults.value ?: return
    val next = transform(current)
    defaults.value = next
    engine.setDefaults(next)
  }
  fun reset() { requestContext(null); update { ModelDefaults() } }
}
