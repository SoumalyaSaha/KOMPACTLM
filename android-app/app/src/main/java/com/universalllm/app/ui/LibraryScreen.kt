package com.universalllm.app.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.FolderOff
import androidx.compose.material.icons.filled.SearchOff
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.TextButton
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.setValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.universalllm.app.AppViewModelFactory
import com.universalllm.app.engine.contract.LocalModel
import com.universalllm.app.viewmodel.LibraryViewModel

@Composable
fun LibraryScreen(
  factory: AppViewModelFactory,
  onNavigateToLoaded: () -> Unit,
  onNavigateToExplore: () -> Unit
) {
  val vm: LibraryViewModel = viewModel(factory = factory)
  val models by vm.models.collectAsStateWithLifecycle()
  val filter by vm.filter.collectAsStateWithLifecycle()
  val isLoading by vm.isLoading.collectAsStateWithLifecycle()
  val loadingPath by vm.loadingPath.collectAsStateWithLifecycle()
  val deleteCandidate by vm.deleteCandidate.collectAsStateWithLifecycle()
  val loaded by vm.loaded.collectAsStateWithLifecycle()
  var requestedPath by androidx.compose.runtime.remember { androidx.compose.runtime.mutableStateOf<String?>(null) }
  androidx.compose.runtime.LaunchedEffect(loaded, loadingPath) {
    if (requestedPath != null && loaded?.model?.path == requestedPath && loadingPath == null) {
      requestedPath = null
      onNavigateToLoaded()
    }
  }
  val notice by vm.notice.collectAsStateWithLifecycle()
  val busy by vm.busy.collectAsStateWithLifecycle()
  val confirmCandidate by vm.confirmCandidate.collectAsStateWithLifecycle()

  // Streamed tier consent: rendered from the planner's NeedsConfirmation event.
  confirmCandidate?.let { candidate ->
    AlertDialog(
      onDismissRequest = { vm.cancelStreamedLoad() },
      title = { Text("Load a slow model?") },
      text = {
        Column {
          Text(candidate.label)
          if (candidate.speedClass.isNotEmpty()) Text("Estimated speed: ${candidate.speedClass}")
          Text("Free RAM after load: ~${"%.1f".format(candidate.streamedMarginBytes / 1e9)} GB")
          Text(
            "Weights stream from storage while it runs. Keep prompts short - " +
              "prefill touches the whole expert pool."
          )
          Text(candidate.explanation, style = MaterialTheme.typography.bodySmall)
        }
      },
      confirmButton = {
        TextButton(onClick = { vm.confirmStreamedLoad() }) { Text("Load anyway") }
      },
      dismissButton = {
        TextButton(onClick = { vm.cancelStreamedLoad() }) { Text("Cancel") }
      },
    )
  }

  val shown = remember(models, filter) {
    if (filter.isBlank()) models
    else models.filter { it.name.contains(filter, ignoreCase = true) }
  }

  Column(Modifier.fillMaxSize().padding(horizontal = 12.dp)) {
    Text(
      "On this device",
      style = MaterialTheme.typography.titleMedium,
      modifier = Modifier.padding(top = 12.dp)
    )
    Text("Models are stored in this app’s library.")
    notice?.let { Text(it, color = MaterialTheme.colorScheme.error) }
    OutlinedTextField(
      value = filter,
      onValueChange = { vm.onFilterChange(it) },
      modifier = Modifier.fillMaxWidth().padding(top = 8.dp),
      placeholder = { Text("Filter models...") },
      singleLine = true
    )
    // Context window for the next load. AutoFit = null (the planner's safe maximum);
    // Custom is snapped to 64 tokens and the engine still enforces autoFitCtx.
    val requestedContext by vm.requestedContext.collectAsStateWithLifecycle()
    var customContext by remember { androidx.compose.runtime.mutableStateOf(requestedContext != null) }
    Text(
      "Context for next load: " +
        (if (customContext) "${requestedContext ?: 4096} tokens (custom)" else "AutoFit"),
      style = MaterialTheme.typography.bodySmall,
      modifier = Modifier.padding(top = 8.dp)
    )
    androidx.compose.material3.Slider(
      value = (requestedContext ?: 4096).toFloat(),
      onValueChange = {
        customContext = true
        vm.requestContext(it.toInt())
      },
      valueRange = 512f..32768f,
      modifier = Modifier.fillMaxWidth()
    )
    androidx.compose.material3.TextButton(
      onClick = { customContext = false; vm.requestContext(null) },
    ) { Text("Use AutoFit") }
    Text(
      "Showing ${shown.size} models",
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant,
      modifier = Modifier.padding(vertical = 8.dp)
    )
    if (isLoading) {
      LoadingState("Loading library…")
    } else if (models.isEmpty()) {
      EmptyState(
        Icons.Filled.FolderOff,
        "No models downloaded yet",
        "Find a model in Explore and download it first.",
        "Explore",
        onNavigateToExplore
      )
    } else if (shown.isEmpty()) {
      EmptyState(
        Icons.Filled.SearchOff,
        "No matches",
        "No downloaded model matches \"$filter\".",
        null,
        null
      )
    } else {
      LazyColumn(
        Modifier.fillMaxSize(),
        verticalArrangement = Arrangement.spacedBy(8.dp),
        contentPadding = PaddingValues(bottom = 8.dp)
      ) {
        items(shown, key = { it.path }) { model ->
          LocalModelRow(
            model = model,
            isLoading = loadingPath == model.path,
            enabled = !busy,
            onClick = { requestedPath = model.path; vm.load(model) },
            onDelete = { vm.requestDelete(model) }
          )
        }
      }
    }
  }

  if (deleteCandidate != null) {
    AlertDialog(
      onDismissRequest = { vm.dismissDelete() },
      title = { Text("Delete model?") },
      text = {
        Text(
          "Delete ${deleteCandidate!!.name} (${formatBytes(deleteCandidate!!.sizeBytes)}) from this phone?"
        )
      },
      confirmButton = {
        TextButton(onClick = { vm.confirmDelete() }) { Text("Delete") }
      },
      dismissButton = {
        TextButton(onClick = { vm.dismissDelete() }) { Text("Cancel") }
      }
    )
  }
}

@Composable
fun LocalModelRow(
  model: LocalModel,
  isLoading: Boolean,
  enabled: Boolean,
  onClick: () -> Unit,
  onDelete: () -> Unit
) {
  Card(onClick = onClick, enabled = enabled, modifier = Modifier.fillMaxWidth()) {
    Row(
      Modifier.fillMaxWidth().padding(12.dp),
      verticalAlignment = Alignment.CenterVertically
    ) {
      Column(Modifier.weight(1f)) {
        Text(model.name, style = MaterialTheme.typography.titleSmall)
        Spacer(Modifier.height(4.dp))
        Text("${model.format} · ${model.quant} · ${formatBytes(model.sizeBytes)}",
          style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(4.dp))
        Text(
          "Last used ${model.lastUsedAgo}",
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant
        )
      }
      if (isLoading) {
        CircularProgressIndicator(modifier = Modifier.size(24.dp))
      } else {
        TextButton(onClick = onClick, enabled = enabled) { Text("Load") }
        IconButton(onClick = onDelete, enabled = enabled) {
          Icon(Icons.Filled.Delete, contentDescription = "Delete ${model.name}")
        }
      }
      Spacer(Modifier.width(4.dp))
    }
  }
}
