package com.universalllm.app.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.universalllm.app.engine.contract.Engine
import com.universalllm.app.engine.contract.TelemetrySnapshot
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.stateIn

class TaskManagerViewModel(engine: Engine) : ViewModel() {
  // Telemetry emits every 500 ms. WhileSubscribed stops the flow when the
  // screen leaves and restarts it when the screen returns.
  val snapshot: StateFlow<TelemetrySnapshot?> = engine.telemetry()
    .stateIn(viewModelScope, SharingStarted.WhileSubscribed(0), null)
}
