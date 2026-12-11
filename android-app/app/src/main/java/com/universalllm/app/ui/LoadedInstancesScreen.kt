package com.universalllm.app.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.universalllm.app.AppViewModelFactory
import com.universalllm.app.viewmodel.LoadedViewModel

@Composable
fun LoadedInstancesScreen(
  factory: AppViewModelFactory,
  onNavigateToLibrary: () -> Unit
) {
  val vm: LoadedViewModel = viewModel(factory = factory)
  val loaded by vm.loaded.collectAsStateWithLifecycle()
  val loadedModel = loaded?.model
  val loadedCtx = loaded?.result?.ctx ?: 0
  val busy by vm.busy.collectAsStateWithLifecycle()
  val error by vm.error.collectAsStateWithLifecycle()
  val lastRequest by vm.lastRequest.collectAsStateWithLifecycle()
  val isEjecting by vm.isEjecting.collectAsStateWithLifecycle()

  Column(Modifier.fillMaxSize().padding(horizontal = 12.dp)) {
    Text(
      "Loaded Instances",
      style = MaterialTheme.typography.titleLarge,
      modifier = Modifier.padding(top = 12.dp, bottom = 8.dp)
    )
    error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
    val model = loadedModel
    if (model == null) {
      EmptyState(
        Icons.Filled.Memory,
        "No model loaded",
        "Load a model from your Library to see it here.",
        "Open Library",
        onNavigateToLibrary
      )
    } else {
      Card(Modifier.fillMaxWidth()) {
        Column(Modifier.fillMaxWidth().padding(12.dp)) {
          Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
              Text(model.name, style = MaterialTheme.typography.titleMedium)
              Text(
                "This device",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
              )
            }
            TagChip(
              "Loaded",
              color = Color(0xFF1F6F3B),
              textColor = Color(0xFFB7F0C9)
            )
          }
          Spacer(Modifier.height(8.dp))
          Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            TagChip(formatBytes(model.sizeBytes))
            TagChip(model.format)
            TagChip(model.quant)
            TagChip("%,d".format(loadedCtx) + " ctx")
          }
          loaded?.result?.let { result ->
            Text("${result.nThreads} threads · batch ${result.nBatch} · ${"%.0f".format(result.loadMs)} ms")
            if (result.kvFallback) Text("The engine used a fallback KV cache type.")
            if (result.explanation.isNotBlank()) Text(result.explanation)
          }
          Spacer(Modifier.height(12.dp))
          Button(
            onClick = { vm.eject() },
            enabled = !busy,
            colors = ButtonDefaults.buttonColors(
              containerColor = MaterialTheme.colorScheme.error
            ),
            modifier = Modifier.fillMaxWidth()
          ) {
            if (isEjecting) {
              CircularProgressIndicator(
                modifier = Modifier.size(18.dp),
                color = MaterialTheme.colorScheme.onError
              )
              Spacer(Modifier.width(8.dp))
            }
            Text(if (isEjecting) "Ejecting…" else "Eject")
          }
        }
      }
      Spacer(Modifier.height(16.dp))
      Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(
          "REQUEST",
          style = MaterialTheme.typography.labelSmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
          modifier = Modifier.weight(1f)
        )
        Text(
          "STATUS",
          style = MaterialTheme.typography.labelSmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
          modifier = Modifier.weight(1f),
          textAlign = TextAlign.Center
        )
        Text(
          "TOKENS",
          style = MaterialTheme.typography.labelSmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
          textAlign = TextAlign.End
        )
      }
      HorizontalDivider(modifier = Modifier.padding(vertical = 8.dp))
      val request = lastRequest
      if (request == null) {
        Text(
          "No active predictions",
          color = MaterialTheme.colorScheme.onSurfaceVariant,
          modifier = Modifier.fillMaxWidth().padding(vertical = 16.dp),
          textAlign = TextAlign.Center
        )
      } else {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
          Text(
            request.text,
            modifier = Modifier.weight(1f),
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
          )
          Text(
            request.status,
            modifier = Modifier.weight(1f),
            textAlign = TextAlign.Center
          )
          Text(request.tokens.toString(), textAlign = TextAlign.End)
        }
      }
    }
  }
}
