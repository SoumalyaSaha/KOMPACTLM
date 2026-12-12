package com.universalllm.app

import com.universalllm.app.engine.contract.GenerationStats
import com.universalllm.app.engine.contract.LoadState
import com.universalllm.app.engine.contract.LocalModel
import kotlinx.coroutines.flow.MutableStateFlow

class AppSession {
  data class RequestRecord(val text: String, val status: String, val tokens: Int, val stats: GenerationStats? = null)
  data class Loaded(val model: LocalModel, val result: LoadState.Loaded)
  val loaded = MutableStateFlow<Loaded?>(null)
  val uncertainPath = MutableStateFlow<String?>(null)
  val lastRequest = MutableStateFlow<RequestRecord?>(null)
  val knownModelCapabilities = MutableStateFlow<Map<String, Set<String>>>(emptyMap())
  val requestedContext = MutableStateFlow<Int?>(null)
  val busy = MutableStateFlow(false)
  fun clearLoaded() { loaded.value = null; uncertainPath.value = null }
  fun markUnknown() {
    loaded.value?.model?.path?.let { uncertainPath.value = it }
    loaded.value = null
  }
}
