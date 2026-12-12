package com.universalllm.app.ui

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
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
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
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
  val autoFitContext by vm.autoFitContext.collectAsStateWithLifecycle()
  val contextLength by vm.contextLength.collectAsStateWithLifecycle()
  var requestedPath by androidx.compose.runtime.remember { androidx.compose.runtime.mutableStateOf<String?>(null) }
  androidx.compose.runtime.LaunchedEffect(loaded, loadingPath) {
    if (requestedPath != null && loaded?.model?.path == requestedPath && loadingPath == null) {
      requestedPath = null
      onNavigateToLoaded()
    }
  }
  val notice by vm.notice.collectAsStateWithLifecycle()
  val busy by vm.busy.collectAsStateWithLifecycle()

  val shown = remember(models, filter) {
    if (filter.isBlank()) models
    else models.filter { it.name.contains(filter, ignoreCase = true) }
  }

  Column(Modifier.fillMaxSize().padding(horizontal = 12.dp)) {
    Text(
      "My Models",
      style = MaterialTheme.typography.titleLarge,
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
    Text(
      "Showing ${shown.size} models",
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant,
      modifier = Modifier.padding(vertical = 8.dp)
    )

    // Per-load context selection. `AutoFit` sends nCtx=null; explicit sends nCtx.
    // This changes the *next* load; it cannot resize an already loaded model.
    SectionTitle("Context window for next load")
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      FilterChip(
        selected = autoFitContext,
        onClick = { vm.setAutoFit(true) },
        label = { Text("AutoFit") },
        enabled = !busy
      )
      FilterChip(
        selected = !autoFitContext,
        onClick = { vm.setAutoFit(false) },
        label = { Text("Custom") },
        enabled = !busy
      )
    }
    Text(
      if (autoFitContext) "Largest safe context chosen by the planner"
      else "%,d tokens requested".format(contextLength),
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant
    )
    Slider(
      value = contextLength.toFloat(),
      // Dragging selects Custom. Values are rounded to 64 tokens, not to 128 coarse ticks, so
      // the thumb follows the finger instead of jumping back to a fixed value.
      onValueChange = { vm.chooseCustomContext(it.toInt()) },
      valueRange = 512f..32_768f,
      enabled = !busy,
      modifier = Modifier.fillMaxWidth().padding(top = 4.dp)
    )
    Row(
      horizontalArrangement = Arrangement.spacedBy(8.dp),
      modifier = Modifier.horizontalScroll(rememberScrollState())
    ) {
      listOf(2048, 4096, 8192, 16_384, 32_768).forEach { preset ->
        FilterChip(
          selected = !autoFitContext && contextLength == preset,
          onClick = { vm.chooseCustomContext(preset) },
          label = { Text("${preset / 1024}k") },
          enabled = !busy
        )
      }
    }
    Text(
      "512 min, 32,768 max. Already loaded model unchanged; eject + reload to apply.",
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant,
      modifier = Modifier.padding(bottom = 4.dp)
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
            onClick = {
              requestedPath = model.path
              vm.load(
                model,
                requestedCtx = if (autoFitContext) null else contextLength,
              )
            },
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
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          TagChip(model.format)
          TagChip(model.quant)
          TagChip(formatBytes(model.sizeBytes))
        }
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
        IconButton(onClick = onDelete, enabled = enabled) {
          Icon(Icons.Filled.Delete, contentDescription = "Delete ${model.name}")
        }
      }
      Spacer(Modifier.width(4.dp))
    }
  }
}
