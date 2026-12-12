package com.universalllm.app.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.FilterChip
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.TextButton
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.universalllm.app.AppViewModelFactory
import com.universalllm.app.viewmodel.DefaultsViewModel

@Composable
fun DefaultsScreen(factory: AppViewModelFactory) {
  val vm: DefaultsViewModel = viewModel(factory = factory)
  val requested by vm.requestedContext.collectAsStateWithLifecycle()
  var editing by rememberSaveable { mutableStateOf(false) }
  var next by rememberSaveable { mutableStateOf<Int?>(null) }
  val defaults by vm.defaults.collectAsStateWithLifecycle()

  val d = defaults
  if (d == null) {
    LoadingState("Loading defaults…")
    return
  }

  LazyColumn(
    Modifier.fillMaxSize().padding(horizontal = 16.dp),
    contentPadding = PaddingValues(bottom = 16.dp)
  ) {
    item {
      SectionTitle("Model defaults")
      TextButton(onClick = { next = requested; editing = true }, modifier = Modifier.fillMaxWidth()) {
        Text("Context window", modifier = Modifier.weight(1f))
        Text(requested?.let { "%,d".format(it) } ?: "AutoFit")
      }
      Text("Minimum AutoFit context length", style = MaterialTheme.typography.bodyMedium)
      Text(
        "Require AutoFit to provide at least this many tokens of context. Models that cannot meet this minimum will fail to load.",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant
      )
      Row(verticalAlignment = Alignment.CenterVertically) {
        Slider(
          value = d.minAutoFitCtx.toFloat(),
          onValueChange = { value -> vm.update { it.copy(minAutoFitCtx = value.toInt()) } },
          valueRange = 512f..32768f,
          steps = 127,
          modifier = Modifier.weight(1f)
        )
        Text("%,d".format(d.minAutoFitCtx), modifier = Modifier.padding(start = 8.dp))
      }
    }
    item {
      SectionTitle("Model loading guardrails")
      Text(
        "Loading models beyond system resource limits may cause system instability or freezing. Guardrails prevent accidental overloading. Adjust these limits here if necessary, but be aware that loading models near the system's limit may reduce stability.",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant
      )
      Spacer(Modifier.height(8.dp))
      listOf("Off", "Relaxed", "Balanced", "Strict").forEach { guardrail ->
        Row(
          Modifier.fillMaxWidth()
            .clickable { vm.update { it.copy(guardrail = guardrail) } }
            .padding(vertical = 6.dp),
          verticalAlignment = Alignment.CenterVertically
        ) {
          RadioButton(selected = d.guardrail == guardrail, onClick = null)
          Text(if (guardrail == "Off") "Off (not recommended)" else guardrail)
        }
      }
    }
    item {
      SectionTitle("KV cache")
      Row(
        Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp)
      ) {
        listOf("q8_0", "q4_0", "f16").forEach { kv ->
          FilterChip(
            selected = d.kvType == kv,
            onClick = { vm.update { it.copy(kvType = kv) } },
            label = { Text(kv.uppercase()) }
          )
        }
      }
      Text(
        "Q8_0 is the default: half the KV memory of F16.",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.padding(top = 4.dp)
      )
    }
    item {
      SectionTitle("Threads")
      Text("Inference threads: ${if (d.threads == 0) "Auto" else d.threads.toString()}", style = MaterialTheme.typography.bodyMedium)
      Slider(
        value = d.threads.toFloat(),
        onValueChange = { value -> vm.update { it.copy(threads = value.toInt()) } },
        valueRange = 0f..16f,
        steps = 15
      )
    }
    item {
      SectionTitle("Sampling defaults")
      Text("Temperature: ${"%.2f".format(d.temperature)}")
      Slider(
        value = d.temperature,
        onValueChange = { value -> vm.update { it.copy(temperature = value) } },
        valueRange = 0f..2f
      )
      Text("Top-p: ${"%.2f".format(d.topP)}")
      Slider(
        value = d.topP,
        onValueChange = { value -> vm.update { it.copy(topP = value) } },
        valueRange = .01f..1f
      )
      Text("Top-k: ${d.topK}")
      Slider(
        value = d.topK.toFloat(),
        onValueChange = { value -> vm.update { it.copy(topK = value.toInt()) } },
        valueRange = 1f..200f,
        steps = 198
      )
    }
    item {
      Text("Max output tokens: ${d.maxTokens}")
      Slider(
        value = d.maxTokens.toFloat(),
        onValueChange = { value -> vm.update { it.copy(maxTokens = value.toInt()) } },
        valueRange = 1f..32768f
      )
      Text("Prefetch: ${if (d.prefetch) "saved on" else "saved off"} (not active in this engine)")
      FilterChip(
        selected = d.prefetch,
        onClick = { vm.update { it.copy(prefetch = !it.prefetch) } },
        label = { Text("Save prefetch preference") },
      )
    }
    item {
      SectionTitle("Hugging Face")
      OutlinedTextField(
        value = d.hfToken,
        onValueChange = { value -> vm.update { it.copy(hfToken = value) } },
        label = { Text("Hugging Face token (for gated repos)") },
        modifier = Modifier.fillMaxWidth(),
        singleLine = true,
        visualTransformation = PasswordVisualTransformation()
      )
      Spacer(Modifier.height(16.dp))
      OutlinedButton(
        onClick = { vm.reset() },
        modifier = Modifier.fillMaxWidth()
      ) { Text("Reset to defaults") }
      Text(
        "Defaults are managed by the engine.",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.padding(top = 8.dp)
      )
    }
  }
  if (editing) AlertDialog(
    onDismissRequest = { editing = false },
    title = { Text("Context window") },
    text = {
      Column {
        Text("Applies at the next model load. The engine will reject values above its safe limit.")
        listOf<Int?>(null, 2048, 4096, 8192).forEach { item ->
          Row(Modifier.fillMaxWidth().clickable { next = item }, verticalAlignment = Alignment.CenterVertically) {
            RadioButton(selected = item == next, onClick = { next = item })
            Text(item?.let { "%,d tokens".format(it) } ?: "AutoFit")
          }
        }
      }
    },
    confirmButton = { TextButton(onClick = { vm.requestContext(next); editing = false }) { Text("Apply on next load") } },
    dismissButton = { TextButton(onClick = { editing = false }) { Text("Cancel") } }
  )
}
