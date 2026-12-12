package com.universalllm.app.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.material.icons.filled.Visibility
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.Psychology
import androidx.compose.material.icons.filled.Build
import androidx.compose.material3.HorizontalDivider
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
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.SearchOff
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.universalllm.app.AppViewModelFactory
import com.universalllm.app.engine.contract.GgufFile
import com.universalllm.app.engine.contract.ModelDetail
import com.universalllm.app.engine.contract.ModelSummary
import com.universalllm.app.viewmodel.ExploreSort
import com.universalllm.app.engine.contract.DownloadProgress
import com.universalllm.app.engine.contract.DownloadState
import androidx.activity.compose.BackHandler
import com.universalllm.app.viewmodel.ExploreViewModel

@Composable
fun ExploreScreen(factory: AppViewModelFactory) {
  val vm: ExploreViewModel = viewModel(factory = factory)
  val results by vm.results.collectAsStateWithLifecycle()
  val isLoading by vm.isLoading.collectAsStateWithLifecycle()
  val query by vm.query.collectAsStateWithLifecycle()
  val sort by vm.sort.collectAsStateWithLifecycle()
  val detail by vm.detail.collectAsStateWithLifecycle()
  val detailLoading by vm.detailLoading.collectAsStateWithLifecycle()
  val detailError by vm.detailError.collectAsStateWithLifecycle()
  val downloading by vm.downloading.collectAsStateWithLifecycle()
  val capabilities by vm.knownCapabilities.collectAsStateWithLifecycle()
  val outcomes by vm.outcomes.collectAsStateWithLifecycle()
  val downloadError by vm.downloadError.collectAsStateWithLifecycle()
  val searchError by vm.searchError.collectAsStateWithLifecycle()
  var sortExpanded by remember { mutableStateOf(false) }

  if (detail != null || detailLoading || detailError != null) {
    BackHandler { vm.clearDetail() }
    ModelDetailView(
      detail = detail,
      loading = detailLoading,
      error = detailError,
      downloading = downloading,
      outcomes = outcomes,
      downloadError = downloadError,
      onBack = { vm.clearDetail() },
      onDownload = { file -> vm.download(file) },
      onCancel = vm::cancelDownload
    )
    return
  }

  Column(Modifier.fillMaxSize().padding(horizontal = 12.dp)) {
    OutlinedTextField(
      value = query,
      onValueChange = { vm.search(it) },
      modifier = Modifier.fillMaxWidth().padding(top = 8.dp),
      placeholder = { Text("Search Hugging Face and staff picks") },
      leadingIcon = { Icon(Icons.Filled.Search, contentDescription = null) },
      singleLine = true
    )
    Row(
      Modifier.fillMaxWidth().padding(vertical = 8.dp),
      horizontalArrangement = Arrangement.SpaceBetween,
      verticalAlignment = Alignment.CenterVertically
    ) {
      Text(if (query.isBlank() && results.any { it.staffPick }) "Staff picks" else "Models", style = MaterialTheme.typography.titleMedium)
      Box {
        TextButton(onClick = { sortExpanded = true }) { Text(sort.label + " ▾") }
        DropdownMenu(expanded = sortExpanded, onDismissRequest = { sortExpanded = false }) {
          ExploreSort.entries.forEach { s ->
            DropdownMenuItem(
              text = { Text(s.label) },
              onClick = { vm.setSort(s); sortExpanded = false }
            )
          }
        }
      }
    }
    if (isLoading) {
      LoadingState("Searching models…")
    } else if (searchError != null) {
      EmptyState(Icons.Filled.Warning, "Could not search", searchError!!, "Retry") { vm.search(query) }
    } else if (results.isEmpty()) {
      EmptyState(
        Icons.Filled.SearchOff,
        "No models found",
        "Try a different search term.",
        null,
        null
      )
    } else {
      LazyColumn(
        Modifier.fillMaxSize(),
        verticalArrangement = Arrangement.spacedBy(8.dp),
        contentPadding = PaddingValues(bottom = 8.dp)
      ) {
        items(results, key = { it.repoId }) { model ->
          ModelSummaryRow(
            model,
            (model.capabilities + capabilities[model.repoId].orEmpty()).distinct(),
            onClick = { vm.select(model.repoId) }
          )
        }
        item { CapabilityLegend() }
      }
    }
  }
}

/** Decodes the marks on model rows; they describe the model, not phone compatibility. */
@Composable
fun CapabilityLegend(modifier: Modifier = Modifier) {
  Column(modifier.padding(top = 12.dp)) {
    androidx.compose.material3.HorizontalDivider()
    androidx.compose.foundation.layout.FlowRow(
      Modifier.padding(vertical = 8.dp),
      horizontalArrangement = Arrangement.spacedBy(16.dp),
      verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
      listOf(
        Icons.Filled.Visibility to "Image input",
        Icons.Filled.AutoAwesome to "Image generation",
        Icons.Filled.Build to "Tool calling",
        Icons.Filled.Psychology to "Reasoning",
      ).forEach { (icon, label) ->
        Row(verticalAlignment = Alignment.CenterVertically) {
          Icon(icon, null, Modifier.size(15.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
          Text(" $label", style = MaterialTheme.typography.labelSmall)
        }
      }
    }
    Text(
      "Badges don't imply phone compatibility.",
      style = MaterialTheme.typography.labelSmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant
    )
  }
}

@Composable
fun ModelSummaryRow(model: ModelSummary, capabilities: List<String> = emptyList(), onClick: () -> Unit) {
  val tokens = capabilities.map { it.lowercase().trim().replace('-', ' ').replace('_', ' ') }.toSet()
  val marks = buildList {
    if (tokens.any { it in setOf("vision", "image input", "image to text") }) add(Icons.Filled.Visibility to "Image input")
    if (tokens.any { it in setOf("image generation", "text to image") }) add(Icons.Filled.AutoAwesome to "Image generation")
    if (tokens.any { it in setOf("tools", "tool use", "tool calling", "function calling") }) add(Icons.Filled.Build to "Tool calling")
    if (tokens.any { it in setOf("reasoning", "thinking") }) add(Icons.Filled.Psychology to "Reasoning")
  }
  Card(onClick = onClick, modifier = Modifier.fillMaxWidth()) {
    Row(Modifier.fillMaxWidth().padding(12.dp), horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.Top) {
      ModelArtwork(model.repoId)
      Column(Modifier.weight(1f)) {
        Text(model.name, style = MaterialTheme.typography.titleSmall)
        Text(model.repoId.substringBefore('/'), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
        Text(model.description, maxLines = 2, overflow = TextOverflow.Ellipsis,
          style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(4.dp))
        Text("${formatCount(model.downloads)} downloads · ★ ${model.stars} · Updated ${model.updatedAgo}",
          style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        if (model.staffPick) Text("Staff pick", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
      }
      if (marks.isNotEmpty()) Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        marks.forEach { (icon, label) ->
          Icon(icon, label, Modifier.size(17.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
        }
      }
    }
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ModelDetailView(
  detail: ModelDetail?,
  loading: Boolean,
  error: String?,
  downloading: ExploreViewModel.DownloadKey?,
  outcomes: Map<ExploreViewModel.DownloadKey, DownloadProgress>,
  downloadError: String?,
  onBack: () -> Unit,
  onDownload: (GgufFile) -> Unit,
  onCancel: () -> Unit
) {
  Column(Modifier.fillMaxSize().padding(horizontal = 12.dp)) {
    Row(
      Modifier.fillMaxWidth().padding(top = 8.dp),
      verticalAlignment = Alignment.CenterVertically
    ) {
      IconButton(onClick = onBack) {
        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back")
      }
      Text("Model details", style = MaterialTheme.typography.titleMedium)
    }
    if (loading) {
      LoadingState("Loading model details…")
      return
    }
    if (error != null) {
      EmptyState(Icons.Filled.Warning, "Could not load details", error, "Back", onBack)
      return
    }
    if (detail == null) return
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 16.dp)) {
      item {
        Text(detail.summary.name, style = MaterialTheme.typography.titleLarge)
        Text(
          detail.summary.repoId,
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant
        )
        Spacer(Modifier.height(4.dp))
        Text(
          "${formatCount(detail.summary.downloads)} downloads · ★ ${detail.summary.stars} · Updated ${detail.summary.updatedAgo}",
          style = MaterialTheme.typography.bodySmall
        )
        SectionTitle("Download Options")
        downloadError?.let { Text(it, color = MaterialTheme.colorScheme.error) }
      }
      items(detail.files, key = { it.name }) { file ->
        val key = ExploreViewModel.DownloadKey(detail.summary.repoId, file.name)
        GgufFileRow(
          file = file,
          progress = outcomes[key],
          active = downloading == key,
          downloadDisabled = downloading != null,
          onDownload = { onDownload(file) },
          onCancel = onCancel
        )
      }
      item {
        SectionTitle("Details")
        if (detail.parameters.isNotBlank()) StatRow("Parameters", detail.parameters)
        if (detail.architecture.isNotBlank()) StatRow("Architecture", detail.architecture)
        StatRow("Formats", detail.formats.joinToString(", "))
        if (detail.capabilities.isNotEmpty()) {
          Text("Capabilities", style = MaterialTheme.typography.bodyMedium)
          FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            modifier = Modifier.padding(top = 4.dp)
          ) {
            detail.capabilities.forEach { TagChip(it) }
          }
        }
        SectionTitle("README")
        Text(detail.readme, style = MaterialTheme.typography.bodyMedium)
      }
    }
  }
}

@Composable
fun GgufFileRow(
  file: GgufFile,
  progress: DownloadProgress?,
  active: Boolean,
  downloadDisabled: Boolean,
  onDownload: () -> Unit,
  onCancel: () -> Unit
) {
  Card(Modifier.fillMaxWidth().padding(bottom = 8.dp)) {
    Column(Modifier.fillMaxWidth().padding(12.dp)) {
      Row(verticalAlignment = Alignment.CenterVertically) {
        Text(
          file.name,
          style = MaterialTheme.typography.bodyMedium,
          modifier = Modifier.weight(1f),
          maxLines = 1,
          overflow = TextOverflow.Ellipsis
        )
        if (file.recommended) {
          TagChip("Recommended", color = Color(0xFF2F7CF6), textColor = Color.White)
        }
      }
      Spacer(Modifier.height(6.dp))
      Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        TagChip("GGUF")
        TagChip(file.quant)
        TagChip(formatBytes(file.sizeBytes))
      }
      BadgeChip(file.badge)
      if (file.shardCount > 1) Text("${file.shardCount} shards · total download size")
      if (file.badge != null) Text(
        "RAM ${formatBytes(file.ramPinnedBytes)} · streamed ${formatBytes(file.flashStreamedBytes)}",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.padding(top = 6.dp)
      )
      Spacer(Modifier.height(8.dp))
      when {
        progress?.state == DownloadState.Done -> {
          Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(
              Icons.Filled.Check,
              contentDescription = null,
              tint = Color(0xFF3FB950)
            )
            Spacer(Modifier.width(6.dp))
            Text(if (progress?.verified == true) "Downloaded · SHA-256 verified" else "Downloaded · checksum not verified")
          }
        }
        active -> {
          if (progress?.state == DownloadState.Downloading && progress.totalBytes > 0) {
            LinearProgressIndicator(progress = { (progress.percent / 100.0).toFloat() }, modifier = Modifier.fillMaxWidth())
            Text("Downloading… ${progress.percent.toInt()}% · ${progress.filesDone}/${progress.filesTotal} files")
          } else {
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            Text(if (progress?.state == DownloadState.Verifying) "Verifying…" else "Preparing download…")
          }
          if (progress?.state != DownloadState.Verifying) TextButton(onClick = onCancel) { Text("Cancel download") }
        }
        progress?.state == DownloadState.Failed || progress?.state == DownloadState.Cancelled -> {
          Text(progress?.error ?: if (progress?.state == DownloadState.Cancelled) "Download cancelled." else "Download failed.")
          Button(onClick = onDownload, enabled = !downloadDisabled) { Text("Retry / resume") }
        }
        else -> {
          Button(onClick = onDownload, enabled = !downloadDisabled) { Text("Download") }
        }
      }
    }
  }
}
