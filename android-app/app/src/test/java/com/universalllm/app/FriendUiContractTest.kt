package com.universalllm.app

import com.universalllm.app.engine.contract.*
import com.universalllm.app.viewmodel.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.*
import kotlinx.coroutines.test.*
import org.junit.Assert.*
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class FriendUiContractTest {
  private val model = LocalModel("Model", "/model.gguf", 20, "Q4", "GGUF", "")
  private val load = LoadState.Loaded(model.path, 4096, 256, 4, 22.5, true, null, "AutoFit")
  private val file = GgufFile("file.gguf", "Q4", 20, null, true, 12, 8, shardCount = 2)
  private val summary = ModelSummary("repo", "Model", "", 0L, 0, "", false)
  private val d = ModelDefaults(guardrail = "Strict", kvType = "q4_0", threads = 0, maxTokens = 701)

  private class FakeEngine : Engine {
    var plan: LoadConfig? = null
    var loadResult: LoadState = LoadState.Failed("Unreadable", "Missing shard")
    var modelList = emptyList<LocalModel>()
    val defaults = MutableStateFlow(ModelDefaults())
    val operations = mutableListOf<String>()
    var prompt = emptyList<ChatMessage>()
    var sampler: SamplerParams? = null
    var cancelled = false
    var outcome = DownloadState.Failed
    var downloadDelayMs = 0L
    var modelDetail: ModelDetail? = null
    override fun searchModels(query: String) = flowOf(emptyList<ModelSummary>())
    override fun modelDetail(repoId: String) = flowOf(requireNotNull(modelDetail))
    override fun downloadModel(repoId: String, file: String) = flow {
      emit(DownloadProgress(repoId, file, 3, 6, 5.0, 1, 2, if (downloadDelayMs > 0) DownloadState.Downloading else DownloadState.Verifying))
      if (downloadDelayMs > 0) kotlinx.coroutines.delay(downloadDelayMs)
      emit(DownloadProgress(repoId, "last-shard.gguf", 6, 6, 0.0, 2, 2, outcome,
        sha256 = "abc".takeIf { outcome == DownloadState.Done }, error = "Test failure".takeIf { outcome == DownloadState.Failed }))
    }
    override fun listLocalModels() = flowOf(modelList)
    override fun deleteModel(path: String) { operations += "delete" }
    override fun loadModel(path: String, config: LoadConfig) = flow {
      plan = config
      emit(LoadState.Loading(path))
      emit(loadResult)
    }
    override fun eject() = flow {
      operations += "eject"
      emit(EjectResult(false, 2.0))
    }
    override fun generate(messages: List<ChatMessage>, params: SamplerParams) = flow {
      prompt = messages; sampler = params
      emit(TokenEvent.Token("hel"))
      kotlinx.coroutines.delay(1)
      emit(TokenEvent.Token("lo"))
      emit(TokenEvent.Done(GenerationStats(1, 2, 1.0, 4.0, 500.0, cancelled)))
    }
    override fun cancelGeneration() { cancelled = true }
    override fun telemetry(): Flow<TelemetrySnapshot> = emptyFlow()
    override fun getDefaults(): Flow<ModelDefaults> = defaults
    override fun setDefaults(defaults: ModelDefaults) { this.defaults.value = defaults }
  }

  private fun uiTest(block: suspend TestScope.() -> Unit) = runTest {
    Dispatchers.setMain(StandardTestDispatcher(testScheduler))
    try { block() } finally { Dispatchers.resetMain() }
  }

  @Test fun prependsSystemOnlyWhenNeededAndUsesEngineDefaults() {
    val h = listOf(ChatMessage("user", "hello"))
    val with = withUiSystemPrompt(h, " explain ")
    assertEquals(listOf(ChatMessage("system", "explain")) + h, with)
    assertSame(with, withUiSystemPrompt(with, "another"))
    assertSame(h, withUiSystemPrompt(h, "  "))
    assertEquals(701, d.uiSampler(null,null,null).maxTokens)
    assertEquals(-1, d.uiSampler(null,null,null).seed)
    assertEquals(.01f, d.uiSampler(null,0f,null).topP)
    assertEquals(200, d.uiSampler(null,null,999).topK)
  }

  @Test fun libraryUsesAutoFitAndExactLoadResult() = uiTest {
    val f = FakeEngine().apply { defaults.value = d; modelList = listOf(model); loadResult = load }
    val s = AppSession()
    val vm = LibraryViewModel(f,s, StandardTestDispatcher(testScheduler))
    runCurrent()
    assertNull(s.loaded.value)
    vm.load(model); runCurrent()
    assertEquals(LoadConfig(null,null,"Strict","q4_0"), f.plan)
    assertEquals(load, s.loaded.value?.result)
    assertFalse(s.busy.value)
  }

  @Test fun refusedLoadSurfacesExplanationAndRetainsDeletionSafety() = uiTest {
    val f = FakeEngine()
    val s = AppSession().apply { loaded.value = AppSession.Loaded(model,load) }
    val vm = LibraryViewModel(f,s, StandardTestDispatcher(testScheduler))
    vm.load(model); runCurrent()
    assertNull(s.loaded.value)
    assertTrue(vm.notice.value.orEmpty().contains("Missing shard"))
    vm.requestDelete(model); vm.confirmDelete(); advanceUntilIdle()
    assertEquals(listOf("eject","delete"), f.operations)
  }

  @Test fun cancelledChatKeepsExactFragmentsAndFinalStats() = uiTest {
    val f = FakeEngine().apply { defaults.value = d }
    val s = AppSession().apply { loaded.value = AppSession.Loaded(model,load) }
    val vm = ChatViewModel(f,s)
    runCurrent()
    vm.systemPrompt.value = "be brief"
    vm.onInputChange("test"); vm.send(); runCurrent()
    vm.stop()
    assertTrue(vm.isGenerating.value)
    advanceUntilIdle()
    assertTrue(f.cancelled)
    assertEquals("hello", vm.messages.value.last().content)
    assertEquals("Stopped", s.lastRequest.value?.status)
    assertEquals(true, s.lastRequest.value?.stats?.cancelled)
    assertEquals(701, f.sampler?.maxTokens)
    assertEquals("system", f.prompt.first().role)
    assertFalse(s.busy.value)
  }

  @Test fun failedAndCancelledDownloadsAreNotSuccessAndRetryUsesOriginalKey() = uiTest {
    val f = FakeEngine().apply { modelDetail = ModelDetail(summary,listOf(file),"","",emptyList(),emptyList(),"") }
    val vm = ExploreViewModel(f)
    vm.select("repo"); runCurrent()
    val key = ExploreViewModel.DownloadKey("repo", "file.gguf")
    vm.download(file); runCurrent()
    assertEquals(DownloadState.Failed, vm.outcomes.value[key]?.state)
    assertNull(vm.downloading.value)
    f.outcome = DownloadState.Cancelled
    vm.download(file); runCurrent()
    assertEquals(DownloadState.Cancelled, vm.outcomes.value[key]?.state)
    f.outcome = DownloadState.Done
    vm.download(file); runCurrent()
    assertEquals(true, vm.outcomes.value[key]?.verified)
    assertEquals("last-shard.gguf", vm.outcomes.value[key]?.file)
  }

  @Test fun noOpEjectClearsStaleUiStatus() = uiTest {
    val s = AppSession().apply { loaded.value = AppSession.Loaded(model,load) }
    val vm = LoadedViewModel(FakeEngine(),s)
    vm.eject(); runCurrent()
    assertNull(s.loaded.value)
    assertNull(vm.error.value)
  }

  @Test fun defaultsEditKeepsUnrelatedOptions() = uiTest {
    val f = FakeEngine().apply { defaults.value = d.copy(prefetch = true, hfToken = "test-only") }
    val vm = DefaultsViewModel(f)
    runCurrent()
    vm.update { it.copy(temperature = .4f) }
    assertTrue(f.defaults.value.prefetch)
    assertEquals("test-only", f.defaults.value.hfToken)
    assertEquals(701, f.defaults.value.maxTokens)
  }
  @Test fun chatHistoryKeepsConversationsAndReplyAuthorsSeparate() = uiTest {
    val f = FakeEngine()
    val session = AppSession().apply { loaded.value = AppSession.Loaded(model, load) }
    val vm = ChatViewModel(f, session)
    runCurrent()
    vm.onInputChange("First question"); vm.send(); advanceUntilIdle()
    val first = vm.savedChats.value.first()
    vm.newChat()
    assertTrue(vm.messages.value.isEmpty())
    assertTrue(vm.assistantAuthors.value.isEmpty())
    vm.onInputChange("Second question"); vm.send(); advanceUntilIdle()
    vm.openChat(first.id)
    assertEquals(listOf("First question", "hello"), vm.messages.value.map { it.content })
    assertEquals(model.name, vm.assistantAuthors.value[1])
    assertEquals(2, vm.savedChats.value.size)
    assertFalse(f.prompt.any { it.content == "First question" })
  }

  @Test fun chosenContextAndThreadsReachExistingPlannerConfig() = uiTest {
    val f = FakeEngine().apply { defaults.value = d.copy(threads = 3); modelList = listOf(model); loadResult = load }
    val session = AppSession()
    val settings = DefaultsViewModel(f, session)
    val library = LibraryViewModel(f, session, StandardTestDispatcher(testScheduler))
    runCurrent()
    settings.requestContext(8192)
    settings.requestContext(123)
    library.load(model); runCurrent()
    assertEquals(LoadConfig(8192, 3, "Strict", "q4_0"), f.plan)
    assertEquals(d.minAutoFitCtx, f.defaults.value.minAutoFitCtx)
    settings.reset()
    assertNull(session.requestedContext.value)
  }

  @Test fun reasoningDisplayFollowsCapabilityNotModelName() {
    val levels = com.universalllm.app.engine.reasoning.ReasoningCapability(
      com.universalllm.app.engine.reasoning.ReasoningMechanism.TEMPLATE_LEVELS, true, "template")
    val onOff = com.universalllm.app.engine.reasoning.ReasoningCapability(
      com.universalllm.app.engine.reasoning.ReasoningMechanism.TEMPLATE_ONOFF, false, "template")
    val none = com.universalllm.app.engine.reasoning.ReasoningCapability(
      com.universalllm.app.engine.reasoning.ReasoningMechanism.UNAVAILABLE, false, "unknown",
      "This model exposes no reasoning control.")
    assertEquals(ReasoningChoices.Levels, reasoningChoices(levels))
    assertEquals(ReasoningChoices.Toggle, reasoningChoices(onOff))
    assertEquals(ReasoningChoices.Unavailable, reasoningChoices(none))
    assertEquals(ReasoningChoices.Unavailable, reasoningChoices(null))
    assertTrue(reasoningExplanation(none).isNotEmpty())
    assertTrue(reasoningExplanation(levels).isEmpty())
  }

  @Test fun streamBoundaryNeverTrimsStoredTextAndTelemetryBandsAreStable() {
    assertEquals(0, streamBoundary("hel"))
    assertEquals(6, streamBoundary("hello wor"))
    assertEquals(12, streamBoundary("hello world "))
    assertEquals(2, streamBoundary("你好"))
    assertEquals(25, streamBoundary("a".repeat(25)))
    assertEquals(listOf(0,0,1,1,2,2), listOf(0f,34f,35f,74f,75f,100f).map(::cpuBand))
  }
  @Test fun downloadCancelKeepsRetryAvailableWithoutFakedSuccess() = uiTest {
    val f = FakeEngine().apply {
      modelDetail = ModelDetail(summary, listOf(file), "", "", emptyList(), emptyList(), "")
      downloadDelayMs = 10_000
    }
    val vm = ExploreViewModel(f)
    vm.select("repo"); runCurrent()
    vm.download(file)
    vm.cancelDownload(); runCurrent()
    val key = ExploreViewModel.DownloadKey("repo", file.name)
    assertEquals(DownloadState.Cancelled, vm.outcomes.value[key]?.state)
    assertNull(vm.downloading.value)
    f.downloadDelayMs = 0
    f.outcome = DownloadState.Done
    vm.download(file); runCurrent()
    assertTrue(vm.outcomes.value[key]?.verified == true)
  }
}
