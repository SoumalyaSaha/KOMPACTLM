package com.universalllm.app.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.universalllm.app.engine.contract.Engine
import com.universalllm.app.engine.contract.GgufFile
import com.universalllm.app.engine.contract.ModelDetail
import com.universalllm.app.engine.contract.ModelSummary
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import com.universalllm.app.engine.contract.DownloadProgress
import com.universalllm.app.engine.contract.DownloadState
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch

enum class ExploreSort(val label: String) {
  RECOMMENDED("Recommended"),
  MOST_DOWNLOADS("Most downloads"),
  MOST_STARS("Most stars")
}

class ExploreViewModel(private val engine: Engine, private val session: com.universalllm.app.AppSession = com.universalllm.app.AppSession()) : ViewModel() {
  val query = MutableStateFlow("")
  val sort = MutableStateFlow(ExploreSort.RECOMMENDED)
  val results = MutableStateFlow<List<ModelSummary>>(emptyList())
  val isLoading = MutableStateFlow(true)
  val detail = MutableStateFlow<ModelDetail?>(null)
  val detailLoading = MutableStateFlow(false)
  val detailError = MutableStateFlow<String?>(null)
  data class DownloadKey(val repo: String, val name: String)
  val downloading = MutableStateFlow<DownloadKey?>(null)
  val outcomes = MutableStateFlow<Map<DownloadKey, DownloadProgress>>(emptyMap())
  val downloadError = MutableStateFlow<String?>(null)
  val searchError = MutableStateFlow<String?>(null)

  val knownCapabilities = MutableStateFlow<Map<String, List<String>>>(emptyMap())

  private var searchJob: Job? = null
  private var detailJob: Job? = null
  private var downloadJob: Job? = null

  init {
    search("")
  }

  fun search(q: String) {
    query.value = q
    searchError.value = null
    searchJob?.cancel()
    searchJob = viewModelScope.launch {
      isLoading.value = true
      try {
        if (q.isNotEmpty()) delay(250)
        engine.searchModels(q).collect { list ->
          results.value = sortList(list, sort.value)
          isLoading.value = false
        }
      } catch (e: CancellationException) { throw e } catch (e: Exception) {
        searchError.value = e.message ?: "Could not search models."
        isLoading.value = false
      }
    }
  }

  fun setSort(s: ExploreSort) {
    sort.value = s
    results.value = sortList(results.value, s)
  }

  private fun sortList(list: List<ModelSummary>, s: ExploreSort): List<ModelSummary> =
    when (s) {
      ExploreSort.RECOMMENDED ->
        list.sortedWith(
          compareByDescending<ModelSummary> { it.staffPick }.thenByDescending { it.downloads }
        )
      ExploreSort.MOST_DOWNLOADS -> list.sortedByDescending { it.downloads }
      ExploreSort.MOST_STARS -> list.sortedByDescending { it.stars }
    }

  fun select(repoId: String) {
    detailJob?.cancel()
    detailJob = viewModelScope.launch {
      detail.value = null
      detailError.value = null
      detailLoading.value = true
      try {
        engine.modelDetail(repoId).collect { d ->
          detail.value = d
          val signature = d.summary.name.lowercase()
          val seen = session.knownModelCapabilities.value - signature
          session.knownModelCapabilities.value = seen.entries.toList().takeLast(127).associate { it.toPair() } +
            (signature to d.capabilities.map { it.lowercase() }.toSet())
          val recent = knownCapabilities.value - d.summary.repoId
          knownCapabilities.value = (recent.entries.toList().takeLast(127).associate { it.toPair() }) +
            (d.summary.repoId to d.capabilities)
          detailLoading.value = false
        }
      } catch (e: CancellationException) { throw e } catch (e: Exception) {
        detailError.value = e.message ?: "Could not load model details."
        detailLoading.value = false
      }
    }
  }

  fun clearDetail() {
    detailJob?.cancel()
    detail.value = null
    detailError.value = null
    detailLoading.value = false
  }

  fun cancelDownload() {
    val key = downloading.value ?: return
    val previous = outcomes.value[key]
    if (previous?.state in setOf(DownloadState.Verifying, DownloadState.Done, DownloadState.Failed, DownloadState.Cancelled)) return
    downloadJob?.cancel()
    val cancelled = previous?.copy(state = DownloadState.Cancelled, error = null)
      ?: DownloadProgress(key.repo, key.name, 0, 0, 0.0, 0, 0, DownloadState.Cancelled)
    outcomes.value = outcomes.value + (key to cancelled)
  }

  fun download(file: GgufFile) {
    val repoId = detail.value?.summary?.repoId ?: return
    val key = DownloadKey(repoId, file.name)
    if (!downloading.compareAndSet(null,key)) return
    downloadError.value = null
    outcomes.value = outcomes.value - key
    downloadJob = viewModelScope.launch(start = CoroutineStart.UNDISPATCHED) {
      var terminal = false
      try {
        engine.downloadModel(repoId, file.name).collect { progress ->
          if (!terminal) {
            outcomes.value = outcomes.value + (key to progress)
            terminal = progress.state in setOf(DownloadState.Done, DownloadState.Failed, DownloadState.Cancelled)
          }
        }
        if (!terminal) downloadError.value = "Download ended without a result. Try again to resume."
      } catch (e: CancellationException) { throw e }
      catch (e: Exception) { downloadError.value = e.message ?: "Download failed." }
      finally { downloading.value = null }
    }
  }
}
