package com.universalllm.app.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.universalllm.app.engine.contract.Engine
import com.universalllm.app.engine.contract.ModelDefaults
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch

class DefaultsViewModel(private val engine: Engine) : ViewModel() {
  val defaults = MutableStateFlow<ModelDefaults?>(null)
  init { viewModelScope.launch { engine.getDefaults().collect { defaults.value = it } } }
  fun update(transform: (ModelDefaults) -> ModelDefaults) {
    val current = defaults.value ?: return
    val next = transform(current)
    defaults.value = next
    engine.setDefaults(next)
  }
  fun reset() = update { ModelDefaults() }
}
