package com.universalllm.app.ui

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.ClipEntry
import androidx.compose.ui.platform.LocalClipboard
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import android.content.ClipData
import com.universalllm.app.AppViewModelFactory
import com.universalllm.app.ReasoningChoices
import com.universalllm.app.Tab
import com.universalllm.app.engine.contract.ChatMessage
import com.universalllm.app.reasoningChoices
import com.universalllm.app.reasoningExplanation
import com.universalllm.app.streamBoundary
import com.universalllm.app.viewmodel.ChatViewModel
import com.universalllm.app.viewmodel.LibraryViewModel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.sin

private val Ink = Color(0xFF080809)
private val Violet = Color(0xFFC6AEE8)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(
  factory: AppViewModelFactory,
  onNavigateToLibrary: () -> Unit,
  demo: Boolean = false,
  onSettings: () -> Unit = {},
  onNavigate: (Tab) -> Unit = {},
) {
  val vm: ChatViewModel = viewModel(factory = factory)
  val library: LibraryViewModel = viewModel(factory = factory)
  val models by library.models.collectAsStateWithLifecycle()
  val modelNotice by library.notice.collectAsStateWithLifecycle()
  val capabilities by vm.modelCapabilities.collectAsStateWithLifecycle()
  val authors by vm.assistantAuthors.collectAsStateWithLifecycle()
  val messages by vm.messages.collectAsStateWithLifecycle()
  val input by vm.input.collectAsStateWithLifecycle()
  val isGenerating by vm.isGenerating.collectAsStateWithLifecycle()
  val status by vm.status.collectAsStateWithLifecycle()
  val loaded by vm.loaded.collectAsStateWithLifecycle()
  val loadedModel = loaded?.model
  val reasoningCapability by vm.reasoningCapability.collectAsStateWithLifecycle()
  val reasoning = reasoningChoices(reasoningCapability)
  val reasoningEffort by vm.reasoningEffort.collectAsStateWithLifecycle()
  val busy by vm.busy.collectAsStateWithLifecycle()
  val showSettings by vm.showSettings.collectAsStateWithLifecycle()
  val sampler by vm.sampler.collectAsStateWithLifecycle()
  val temperature = sampler.temperature
  val topP = sampler.topP
  val topK = sampler.topK
  val systemPrompt by vm.systemPrompt.collectAsStateWithLifecycle()
  val conversations by vm.savedChats.collectAsStateWithLifecycle()
  var picker by rememberSaveable { mutableStateOf(false) }
  var filter by rememberSaveable { mutableStateOf("") }
  val drawer = rememberDrawerState(DrawerValue.Closed)
  val drawerScope = rememberCoroutineScope()
  fun closeHistory() { drawerScope.launch { drawer.close() } }
  var historyFilter by rememberSaveable { mutableStateOf("") }
  var attachments by rememberSaveable { mutableStateOf(false) }
  val empty = messages.isEmpty()
  val voice = rememberOfflineVoice(onText = vm::onInputChange)


  val drawerContent: @Composable () -> Unit = {
    ModalDrawerSheet {
      Column(Modifier.fillMaxWidth().padding(horizontal = 20.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
          Text("Chats", style = MaterialTheme.typography.headlineSmall, modifier = Modifier.weight(1f))
          FilledTonalButton(enabled = !isGenerating, onClick = { vm.newChat(); closeHistory() }) { Text("New chat") }
        }
        OutlinedTextField(historyFilter, { historyFilter = it }, label = { Text("Search chats") }, singleLine = true, modifier = Modifier.fillMaxWidth())
        LazyColumn(Modifier.heightIn(max = 380.dp)) {
          items(conversations.filter { it.title.contains(historyFilter, ignoreCase = true) }, key = { it.id }) { chat ->
            TextButton(enabled = !isGenerating, onClick = { vm.openChat(chat.id); closeHistory() }) {
              Text(chat.title, maxLines = 2, overflow = TextOverflow.Ellipsis)
            }
          }
          if (conversations.isEmpty()) item { Text("No chats yet", Modifier.padding(vertical = 16.dp)) }
        }
        HorizontalDivider()
        Tab.entries.filterNot { it == Tab.CHAT }.forEach { tab ->
          TextButton(onClick = { closeHistory(); onNavigate(tab) }) { Icon(tab.icon, null); Spacer(Modifier.width(10.dp)); Text(tab.label) }
        }
        TextButton(onClick = { closeHistory(); onSettings() }) { Icon(Icons.Filled.Settings, null); Spacer(Modifier.width(10.dp)); Text("Settings") }
      }
    }
  }
  ModalNavigationDrawer(drawerState = drawer, drawerContent = drawerContent, gesturesEnabled = drawer.isOpen) {
  Box(Modifier.fillMaxSize().background(Ink)) {
    VioletBackground(welcome = empty)
    Column(Modifier.fillMaxSize().statusBarsPadding().imePadding()) {
      val colors = MaterialTheme.colorScheme
      Row(
        Modifier.fillMaxWidth().padding(horizontal = 6.dp),
        verticalAlignment = Alignment.CenterVertically
      ) {
        IconButton(onClick = { drawerScope.launch { drawer.open() } }) { Icon(Icons.Filled.Menu, "Chat history") }
        Box(Modifier.weight(1f)) {
          TextButton(onClick = { picker = true; filter = "" }) {
            Text(
              loadedModel?.name ?: "Choose model",
              modifier = Modifier.weight(1f, fill = false),
              maxLines = 1, overflow = TextOverflow.Ellipsis,
              color = colors.onSurface
            )
            Icon(Icons.Filled.ArrowDropDown, contentDescription = "Open model picker")
          }
          DropdownMenu(
            expanded = picker, onDismissRequest = { picker = false },
            modifier = Modifier.widthIn(max = 300.dp).heightIn(max = 448.dp)
          ) {
            OutlinedTextField(
              filter, { filter = it }, singleLine = true,
              label = { Text("Search downloaded models") }, modifier = Modifier.padding(12.dp)
            )
            if (models.isEmpty()) DropdownMenuItem(text = { Text("Open Library") }, onClick = {
              picker = false; onNavigateToLibrary()
            })
            models.filter { it.name.contains(filter, ignoreCase = true) }.forEach { model ->
              val picked = loadedModel?.path == model.path
              DropdownMenuItem(
                enabled = !busy,
                text = {
                  Column {
                    Text(model.name, maxLines = 2, overflow = TextOverflow.Ellipsis)
                    Text("${model.quant} · ${if (picked) "Loaded" else "On disk"}", style = MaterialTheme.typography.bodySmall)
                  }
                },
                leadingIcon = { Icon(Icons.Filled.Memory, null) },
                trailingIcon = if (picked) ({ Icon(Icons.Filled.Check, "Selected") }) else null,
                onClick = { picker = false; if (!picked) library.load(model) }
              )
            }
            // Reasoning control rendered purely from ReasoningCapability (never the model name).
            if (loadedModel != null) {
              HorizontalDivider()
              Text(if (reasoning == ReasoningChoices.Levels) "Reasoning effort" else "Reasoning", Modifier.padding(horizontal = 16.dp, vertical = 6.dp))
              when (reasoning) {
                ReasoningChoices.Levels -> Row(Modifier.padding(horizontal = 12.dp), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                  listOf(
                    com.universalllm.app.engine.reasoning.ReasoningEffort.LOW to "Low",
                    com.universalllm.app.engine.reasoning.ReasoningEffort.MEDIUM to "Medium",
                    com.universalllm.app.engine.reasoning.ReasoningEffort.HIGH to "High",
                  ).forEach { (effort, label) ->
                    FilterChip(selected = reasoningEffort == effort, onClick = { vm.reasoningEffort.value = effort }, label = { Text(label) })
                  }
                }
                ReasoningChoices.Toggle -> Row(Modifier.padding(horizontal = 16.dp)) {
                  Switch(
                    checked = reasoningEffort != com.universalllm.app.engine.reasoning.ReasoningEffort.OFF,
                    onCheckedChange = { on ->
                      vm.reasoningEffort.value = if (on) com.universalllm.app.engine.reasoning.ReasoningEffort.DEFAULT
                      else com.universalllm.app.engine.reasoning.ReasoningEffort.OFF
                    },
                  )
                }
                ReasoningChoices.Unavailable -> Text(
                  reasoningExplanation(reasoningCapability),
                  Modifier.padding(horizontal = 16.dp),
                  style = MaterialTheme.typography.bodySmall,
                )
              }
            }
          }
        }
        if (demo) Text("MOCK", style = MaterialTheme.typography.labelSmall)
        IconButton(onClick = { vm.showSettings.value = true }) { Icon(Icons.Filled.Tune, "Sampling settings") }
        IconButton(onClick = onSettings) { Icon(Icons.Filled.Settings, "Settings") }
        IconButton(enabled = !isGenerating, onClick = vm::newChat) { Icon(Icons.Filled.Add, "New chat") }
      }

      if (empty) {
        WelcomePrompts(
          modifier = Modifier.weight(1f),
          noModel = loadedModel == null,
          onModel = onNavigateToLibrary,
          onPrompt = vm::onInputChange
        )
      } else {
        val listState = rememberLazyListState()
        var follow by remember { mutableStateOf(true) }
        LaunchedEffect(listState) {
          snapshotFlow { listState.isScrollInProgress to listState.canScrollForward }.collect { (moving, canScroll) ->
            if (moving) follow = !canScroll
          }
        }
        LaunchedEffect(messages.size) {
          if (follow && messages.isNotEmpty()) listState.scrollToItem(messages.lastIndex)
        }
        LazyColumn(
          state = listState, modifier = Modifier.weight(1f).fillMaxWidth(),
          contentPadding = PaddingValues(start = 20.dp, end = 20.dp, top = 12.dp, bottom = 12.dp),
          verticalArrangement = Arrangement.spacedBy(18.dp)
        ) {
          item("device") {
            Text("ON DEVICE", color = colors.onSurfaceVariant, style = MaterialTheme.typography.labelSmall)
          }
          itemsIndexed(messages, key = { index, item -> "${item.role}-$index" }) { index, message ->
            MessageBubble(
              message, isGenerating && index == messages.lastIndex && message.role == "assistant",
              model = authors[index]
            )
          }
        }
      }

      val feedback = voice.error ?: status ?: modelNotice ?: if (isGenerating) "Generating…" else null
      if (feedback != null) Text(
        feedback, color = colors.onSurfaceVariant, style = MaterialTheme.typography.bodySmall,
        modifier = Modifier.padding(start = 20.dp, end = 16.dp, bottom = 4.dp)
      )
      loaded?.let { currentModel -> Text(
        "${currentModel.model.quant} · ${"%,d".format(currentModel.result.ctx)} ctx",
        modifier = Modifier.padding(start = 20.dp, bottom = 3.dp),
        color = colors.onSurfaceVariant, style = MaterialTheme.typography.labelSmall
      ) }
      ChatComposer(
        input, vm::onInputChange, isGenerating, !busy && loadedModel != null,
        onAttach = { attachments = true }, onMic = voice.start,
        onSend = vm::send, onStop = vm::stop
      )
    }
  }
  }
  if (attachments) {
    ModalBottomSheet(onDismissRequest = { attachments = false }) {
      Column(Modifier.fillMaxWidth().padding(20.dp)) {
        Text("Add to chat", style = MaterialTheme.typography.headlineSmall)
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
          listOf("Photo" to Icons.Filled.Image, "Video" to Icons.Filled.Videocam, "File" to Icons.Filled.Description, "Audio" to Icons.Filled.AudioFile).forEach { (name, icon) ->
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
              IconButton(enabled = false, onClick = {}) { Icon(icon, name) }
              Text(name, style = MaterialTheme.typography.labelSmall)
            }
          }
        }
        Text("This engine accepts text only. Attachments are not sent.", Modifier.padding(top = 12.dp))
      }
    }
  }
  if (voice.listening) {
    AlertDialog(onDismissRequest = voice.cancel, title = { Text("Voice input") }, text = {
      Column(horizontalAlignment = Alignment.CenterHorizontally, modifier = Modifier.fillMaxWidth()) {
        VoiceOrb(voice.energy)
        Text(voice.partial.ifBlank { "Listening on this device…" }, Modifier.padding(vertical = 12.dp))
      }
    }, confirmButton = { TextButton(onClick = voice.finish) { Text("Finish") } },
       dismissButton = { TextButton(onClick = voice.cancel) { Text("Cancel") } })
  }
  if (showSettings) {
    ModalBottomSheet(onDismissRequest = { vm.showSettings.value = false }) {
      Column(Modifier.fillMaxWidth().padding(16.dp)) {
        Text("Sampling settings", style = MaterialTheme.typography.titleMedium)
        Spacer(Modifier.height(16.dp))
        Text("Temperature: ${"%.2f".format(temperature)}")
        Slider(
          value = temperature,
          onValueChange = { vm.temperatureOverride.value = it },
          valueRange = 0f..2f
        )
        Text("Top-p: ${"%.2f".format(topP)}")
        Slider(value = topP, onValueChange = { vm.topPOverride.value = it }, valueRange = .01f..1f)
        Text("Top-k: $topK")
        Slider(
          value = topK.toFloat(),
          onValueChange = { vm.topKOverride.value = it.toInt() },
          valueRange = 1f..200f,
          steps = 198
        )
        OutlinedTextField(
          value = systemPrompt,
          onValueChange = { vm.systemPrompt.value = it },
          label = { Text("System prompt") },
          modifier = Modifier.fillMaxWidth()
        )
        Spacer(Modifier.height(16.dp))
        Button(
          onClick = { vm.showSettings.value = false },
          modifier = Modifier.fillMaxWidth()
        ) { Text("Done") }
        Spacer(Modifier.height(16.dp))
      }
    }
  }
}

@Composable
private fun ChatComposer(
  input: String, onInput: (String) -> Unit, generating: Boolean, ready: Boolean,
  onAttach: () -> Unit, onMic: () -> Unit, onSend: () -> Unit, onStop: () -> Unit
) {
  val colors = MaterialTheme.colorScheme
  val pill = RoundedCornerShape(30.dp)
  Row(
    Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp)
      .heightIn(min = 60.dp).background(Color(0xFF19191B), pill)
      .border(1.dp, Color(0xFF303033), pill).padding(horizontal = 6.dp),
    verticalAlignment = Alignment.CenterVertically
  ) {
    IconButton(onClick = onAttach, enabled = !generating) { Icon(Icons.Filled.Add, "Attach") }
    BasicTextField(
      input, onInput, Modifier.weight(1f).semantics { contentDescription = "Message your model" },
      enabled = !generating, maxLines = 4,
      textStyle = MaterialTheme.typography.bodyMedium.copy(color = colors.onSurface),
      cursorBrush = SolidColor(Violet),
      decorationBox = { inner ->
        Box {
          if (input.isEmpty()) Text("Message your model", color = colors.onSurfaceVariant)
          inner()
        }
      }
    )
    IconButton(onClick = onMic, enabled = !generating) { Icon(Icons.Filled.Mic, "Voice input") }
    IconButton(
      onClick = if (generating) onStop else if (input.isBlank()) onMic else onSend,
      enabled = generating || input.isBlank() || ready
    ) {
      Box(Modifier.size(37.dp).background(Color(0xFF40334E), CircleShape), contentAlignment = Alignment.Center) {
        when {
          generating -> Icon(Icons.Filled.Stop, "Stop", tint = Violet)
          input.isBlank() -> Icon(Icons.Filled.GraphicEq, "Start voice input", tint = Violet)
          else -> Icon(Icons.Filled.ArrowUpward, "Send", tint = if (ready) Violet else colors.onSurfaceVariant)
        }
      }
    }
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun WelcomePrompts(modifier: Modifier, noModel: Boolean, onModel: () -> Unit, onPrompt: (String) -> Unit) {
  val assets = LocalContext.current.assets
  val hero = remember(assets) {
    FontFamily(Font("universal-ui/CormorantGaramond_700Bold_Italic.ttf", assets))
  }
  val editorial = remember(assets) { FontFamily(Font("universal-ui/Fraunces_400Regular.ttf", assets)) }
  Column(modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(20.dp)) {
    Spacer(Modifier.height(76.dp))
    Text("PRIVATE  /  ON DEVICE", letterSpacing = 1.1.sp, style = MaterialTheme.typography.labelSmall, color = Violet)
    Spacer(Modifier.height(18.dp))
    Text("What’s on\nyour mind?", fontFamily = hero, fontSize = 51.sp, lineHeight = 49.sp, color = Color(0xFFF8F2FF))
    Text("Your models. Your device.", color = Color(0xFFDDD1E9), modifier = Modifier.padding(top = 8.dp))
    Spacer(Modifier.height(22.dp))
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp), maxItemsInEachRow = 2) {
      listOf("Explain a topic" to "Start with a question", "Rewrite a draft" to "Make it clearer").forEach { (title, summary) ->
        Surface(
          onClick = { onPrompt(if (title == "Explain a topic") "Explain " else "Rewrite this draft: ") },
          modifier = Modifier.widthIn(min = 136.dp).weight(1f),
          shape = RoundedCornerShape(14.dp), color = Color(0xDD231832),
          border = BorderStroke(1.dp, Color(0xFF674D80))
        ) {
          Column(Modifier.padding(12.dp)) {
            Text(title, fontFamily = editorial, fontSize = 16.sp)
            Text(summary, style = MaterialTheme.typography.bodySmall, color = Color(0xFFCDBEDC), modifier = Modifier.padding(top = 5.dp))
          }
        }
      }
    }
    if (noModel) TextButton(onClick = onModel, modifier = Modifier.padding(top = 5.dp)) { Text("Load a model from Library") }
  }
}

@Composable
private fun VioletBackground(welcome: Boolean) {
  val owner = LocalLifecycleOwner.current
  val life by owner.lifecycle.currentStateFlow.collectAsState()
  val resolver = LocalContext.current.contentResolver
  val motionEnabled = remember(resolver, life) { runCatching {
    android.provider.Settings.Global.getFloat(resolver, android.provider.Settings.Global.ANIMATOR_DURATION_SCALE, 1f) > 0f
  }.getOrDefault(true) }
  val wash by animateFloatAsState(if (welcome) 1f else 0f, tween(380), label = "Welcome wash")
  val phase = remember { mutableFloatStateOf(0f) }
  LaunchedEffect(life, motionEnabled) {
    if (motionEnabled && life.isAtLeast(Lifecycle.State.RESUMED)) {
      // Read only in the draw pass; never recompose chat for the ambient motion.
      while (true) {
        withFrameNanos { phase.floatValue = ((it % 7_400_000_000L) / 7_400_000_000.0 * 2.0 * Math.PI).toFloat() }
        delay(22)
      }
    }
  }
  Canvas(Modifier.fillMaxSize()) {
    val wave = sin(phase.floatValue).toFloat()
    val amount = wash
    if (amount > .01f) drawRect(
      Brush.radialGradient(
        listOf(Color(0xFF9748F5).copy(alpha = amount), Color(0xFF381859).copy(alpha = amount * .75f), Color.Transparent),
        center = Offset(size.width * (.58f + wave * .14f), size.height * .055f),
        radius = size.height * .81f
      )
    )
    drawRect(Brush.verticalGradient(
      listOf(Color.Transparent, Color(0xFF7139AF).copy(alpha = (.20f + wave * .035f) + amount * .09f)),
      startY = size.height * (.77f + wave * .025f), endY = size.height
    ))
  }
}

@Composable
private fun VoiceOrb(energy: Float) {
  val pulse by animateFloatAsState(.83f + energy * .17f, tween(180), label = "Voice orb")
  Canvas(Modifier.size(124.dp)) {
    drawCircle(Brush.radialGradient(listOf(Color(0xFFE4C4FF), Color(0xFF693BA6), Color(0xFF2D164B))),
      radius = size.minDimension * .46f * pulse, center = center)
  }
}

@Composable
fun MessageBubble(message: ChatMessage, streaming: Boolean = false, model: String? = null) {
  val isUser = message.role == "user"
  val clipboard = LocalClipboard.current
  val scope = rememberCoroutineScope()
  var copied by remember(message.content) { mutableStateOf(false) }
  val current by rememberUpdatedState(message.content)
  var visible by remember { mutableStateOf("") }
  LaunchedEffect(streaming) {
    while (streaming) {
      val latest = current
      val end = streamBoundary(latest)
      if (end > visible.length) {
        val next = latest.indexOf(' ', startIndex = visible.length)
          .let { if (it < 0) end else (it + 1).coerceAtMost(end) }
        // Bound the animation backlog for fast engines. Completion displays the exact raw string.
        visible = latest.substring(0, if (end - visible.length > 96) end else next.coerceAtLeast(visible.length))
      }
      delay(40)
    }
  }
  val content = if (streaming) visible else message.content
  fun copy(label: String, text: String) {
    scope.launch { clipboard.setClipEntry(ClipEntry(ClipData.newPlainText(label, text))); copied = true }
  }
  if (isUser) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
      Surface(color = Color(0xFF17151B), shape = RoundedCornerShape(17.dp), modifier = Modifier.widthIn(max = 300.dp)) {
        SelectionContainer { Text(content, Modifier.padding(horizontal = 15.dp, vertical = 12.dp), fontSize = 15.sp) }
      }
    }
  } else {
    Column(Modifier.fillMaxWidth()) {
      if (model != null) Text(model, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
      Spacer(Modifier.height(8.dp))
      SelectionContainer {
        if (streaming) Text(content, fontSize = 16.sp, lineHeight = 25.sp)
        else Column {
          val sections = remember(content) { content.split("```") }
          sections.forEachIndexed { index, section ->
            if (section.isNotBlank()) {
              if (index % 2 == 0) Text(section.trim('\n'), fontSize = 16.sp, lineHeight = 25.sp)
              else {
                val label = section.substringBefore('\n')
                val hasLanguage = label.isNotBlank() && label.all { it.isLetterOrDigit() || it in "+#_-." }
                val code = if (hasLanguage) section.substringAfter('\n', "") else section.trimStart('\n')
                Surface(Modifier.fillMaxWidth().padding(vertical = 6.dp), shape = RoundedCornerShape(12.dp), color = Color(0xFF151516)) {
                  Column(Modifier.padding(10.dp)) {
                    TextButton(onClick = { copy("Code", code) }) { Text("Copy code") }
                    Text(code, fontFamily = FontFamily.Monospace, fontSize = 13.sp)
                  }
                }
              }
            }
          }
        }
      }
      if (!streaming) TextButton(onClick = { copy("Reply", message.content) }) {
        Icon(if (copied) Icons.Filled.Check else Icons.Filled.ContentCopy, null, Modifier.size(15.dp))
        Spacer(Modifier.width(6.dp)); Text(if (copied) "Copied" else "Copy reply")
      }
    }
  }
}
