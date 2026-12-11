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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material3.Card
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.universalllm.app.AppViewModelFactory
import com.universalllm.app.viewmodel.TaskManagerViewModel

@Composable
fun TaskManagerScreen(factory: AppViewModelFactory) {
  val vm: TaskManagerViewModel = viewModel(factory = factory)
  val snapshot by vm.snapshot.collectAsStateWithLifecycle()

  val s = snapshot
  if (s == null) {
    LoadingState("Reading device telemetry…")
    return
  }

  LazyColumn(
    Modifier.fillMaxSize().padding(horizontal = 12.dp),
    contentPadding = PaddingValues(vertical = 8.dp),
    verticalArrangement = Arrangement.spacedBy(12.dp)
  ) {
    item {
      Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp)) {
          Text("CPU", style = MaterialTheme.typography.titleMedium)
          StatRow("Name", s.cpuName)
          StatRow("Temperature", "%.1f °C".format(s.cpuTempC))
          StatRow("Thermal status", s.thermalStatus)
        }
      }
    }
    item {
      Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp)) {
          Text("RAM", style = MaterialTheme.typography.titleMedium)
          Spacer(Modifier.height(8.dp))
          RamBar(s.memUsedByOsMb, s.memUsedByModelMb, s.memFreeMb)
          Spacer(Modifier.height(8.dp))
          Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            LegendDot(Color(0xFF5B6B8C), "OS + apps ${formatMb(s.memUsedByOsMb)}")
            LegendDot(Color(0xFF2F7CF6), "Model ${formatMb(s.memUsedByModelMb)}")
            LegendDot(Color(0xFF2A2E38), "Free ${formatMb(s.memFreeMb)}")
          }
          Text(
            "Total ${formatMb(s.memTotalMb)}",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.padding(top = 4.dp)
          )
        }
      }
    }
    item {
      Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp)) {
          Text("Model memory", style = MaterialTheme.typography.titleMedium)
          StatRow("Resident", formatMb(s.modelResidentMb))
          StatRow("Mapped", formatMb(s.modelMappedMb))
          LinearProgressIndicator(
            progress = {
              if (s.modelMappedMb > 0) s.modelResidentMb.toFloat() / s.modelMappedMb else 0f
            },
            modifier = Modifier.fillMaxWidth().padding(top = 8.dp)
          )
        }
      }
    }
    item {
      Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp)) {
          Text("Flash I/O", style = MaterialTheme.typography.titleMedium)
          StatRow("Read speed", "%.0f MB/s".format(s.flashReadMBps))
          StatRow("Major faults", "%.0f /s".format(s.majorFaultsPerSec))
          // BUILD_SPEC §6.7: sustained >~1,000 major faults per token means
          // "streaming from flash" — surface it in the HUD.
          if (s.majorFaultsPerSec > 1000) {
            Spacer(Modifier.height(8.dp))
            TagChip(
              "Streaming from flash",
              color = Color(0xFF8A3D00),
              textColor = Color(0xFFFFC48A)
            )
          }
        }
      }
    }
    item {
      Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp)) {
          Text("Process", style = MaterialTheme.typography.titleMedium)
          StatRow("CPU usage", "%.0f%%".format(s.processCpuPct))
          StatRow("Battery temperature", "%.1f °C".format(s.batteryTempC))
          StatRow("Decode speed", "%.1f tok/s".format(s.tokPerSec))
        }
      }
    }
  }
}
