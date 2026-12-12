package com.universalllm.app.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Send
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.universalllm.app.AppViewModelFactory
import com.universalllm.app.engine.contract.ChatMessage
import com.universalllm.app.viewmodel.ChatViewModel

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(factory: AppViewModelFactory, onNavigateToLibrary: () -> Unit) {
  val vm: ChatViewModel = viewModel(factory = factory)
  val messages by vm.messages.collectAsStateWithLifecycle()
  val input by vm.input.collectAsStateWithLifecycle()
  val isGenerating by vm.isGenerating.collectAsStateWithLifecycle()
  val status by vm.status.collectAsStateWithLifecycle()
  val loaded by vm.loaded.collectAsStateWithLifecycle()
  val loadedModel = loaded?.model
  val loadedCtx = loaded?.result?.ctx ?: 0
  val busy by vm.busy.collectAsStateWithLifecycle()
  val showSettings by vm.showSettings.collectAsStateWithLifecycle()
  val sampler by vm.sampler.collectAsStateWithLifecycle()
  val temperature = sampler.temperature
  val topP = sampler.topP
  val topK = sampler.topK
  val systemPrompt by vm.systemPrompt.collectAsStateWithLifecycle()

  Column(Modifier.fillMaxSize().padding(horizontal = 12.dp)) {
    // Model picker card (UI_BRIEF §2.1).
    Card(Modifier.fillMaxWidth().padding(top = 8.dp)) {
      Row(
        Modifier.fillMaxWidth().padding(12.dp),
        verticalAlignment = Alignment.CenterVertically
      ) {
        Icon(Icons.Filled.Memory, contentDescription = null)
        Spacer(Modifier.width(8.dp))
        if (loadedModel != null) {
          Column(Modifier.weight(1f)) {
            Text(loadedModel!!.name, style = MaterialTheme.typography.titleSmall)
            Text(
              "${loadedModel!!.quant} · ${"%,d".format(loadedCtx)} ctx",
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant
            )
          }
          TagChip(
            "Loaded",
            color = androidx.compose.ui.graphics.Color(0xFF1F6F3B),
            textColor = androidx.compose.ui.graphics.Color(0xFFB7F0C9)
          )
        } else {
          Column(Modifier.weight(1f)) {
            Text("No model loaded", style = MaterialTheme.typography.titleSmall)
            Text(
              "Load a model to start chatting",
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant
            )
          }
          Button(onClick = onNavigateToLibrary) { Text("Library") }
        }
      }
    }

    val listState = rememberLazyListState()
    LaunchedEffect(messages.size) {
      if (messages.isNotEmpty()) listState.animateScrollToItem(messages.size - 1)
    }

    if (messages.isEmpty()) {
      Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
        Text(
          "Send a message to start chatting",
          color = MaterialTheme.colorScheme.onSurfaceVariant
        )
      }
    } else {
      LazyColumn(
        state = listState,
        modifier = Modifier.weight(1f).fillMaxWidth(),
        contentPadding = PaddingValues(vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
      ) {
        items(messages) { message -> MessageBubble(message) }
      }
    }

    if (isGenerating || status != null) {
      Text(
        status ?: "Generating…",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.padding(bottom = 4.dp)
      )
    }

    Row(
      Modifier.fillMaxWidth().padding(bottom = 8.dp),
      verticalAlignment = Alignment.CenterVertically
    ) {
      OutlinedTextField(
        value = input,
        onValueChange = { vm.onInputChange(it) },
        modifier = Modifier.weight(1f),
        placeholder = { Text("Message") },
        enabled = !isGenerating,
        maxLines = 4
      )
      Spacer(Modifier.width(8.dp))
      if (isGenerating) {
        FilledTonalButton(onClick = { vm.stop() }) { Text("Stop") }
      } else {
        IconButton(
          onClick = { vm.send() },
          enabled = !busy && input.isNotBlank() && loadedModel != null
        ) {
          Icon(Icons.Filled.Send, contentDescription = "Send")
        }
      }
      IconButton(onClick = { vm.showSettings.value = true }) {
        Icon(Icons.Filled.Tune, contentDescription = "Sampling settings")
      }
    }
    if (loadedModel == null) {
      Text(
        "Load a model first to chat",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.padding(bottom = 8.dp)
      )
    }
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
        val maxTokens = sampler.maxTokens
        Text("Max output tokens: $maxTokens")
        Slider(
          value = maxTokens.toFloat().coerceIn(128f, 16_384f),
          onValueChange = { vm.maxTokensOverride.value = ((it.toInt() / 128) * 128) },
          valueRange = 128f..16_384f
        )
        Text(
          "Thinking models and long answers need more. The request is capped by the loaded context window.",
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant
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
fun MessageBubble(message: ChatMessage) {
  val isUser = message.role == "user"
  Row(
    Modifier.fillMaxWidth(),
    horizontalArrangement = if (isUser) Arrangement.End else Arrangement.Start
  ) {
    Surface(
      color = if (isUser) MaterialTheme.colorScheme.primaryContainer
      else MaterialTheme.colorScheme.surfaceVariant,
      shape = RoundedCornerShape(12.dp),
      modifier = Modifier.fillMaxWidth(0.85f)
    ) {
      Text(message.content, modifier = Modifier.padding(12.dp))
    }
  }
}
