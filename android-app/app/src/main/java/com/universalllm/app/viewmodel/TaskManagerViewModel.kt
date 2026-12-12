package com.universalllm.app.viewmodel

import android.os.SystemClock
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.onEach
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
  data class Sample(val atMs: Long, val value: TelemetrySnapshot)
  val history = MutableStateFlow<List<Sample>>(emptyList())
  val snapshot: StateFlow<TelemetrySnapshot?> = engine.telemetry().onEach { value ->
      val now = SystemClock.elapsedRealtime()
      history.value = (history.value.filter { now - it.atMs <= 60_000 } + Sample(now, value)).takeLast(160)
    }
    .stateIn(viewModelScope, SharingStarted.WhileSubscribed(0), null)
}
