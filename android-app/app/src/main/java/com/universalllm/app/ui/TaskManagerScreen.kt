package com.universalllm.app.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.width
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Surface
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import com.universalllm.app.cpuBand
import com.universalllm.app.engine.contract.TelemetrySnapshot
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
  val history by vm.history.collectAsStateWithLifecycle()
  var metric by rememberSaveable { mutableIntStateOf(0) }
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
    item { PerformancePanel(s, history, metric) { metric = it } }
    item { Text("Device details", style = MaterialTheme.typography.titleMedium, modifier = Modifier.padding(top = 8.dp)) }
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

private val LoadColors = listOf(Color(0xFF83AE94), Color(0xFFDEC47B), Color(0xFFDF9298))
private val LoadNames = listOf("Low", "Medium", "High")
private val MetricNames = listOf("Process CPU", "System RAM", "Storage read")

private fun metricValue(s: TelemetrySnapshot, metric: Int): Float = when (metric) {
  0 -> s.processCpuPct
  1 -> if (s.memTotalMb <= 0L) 0f else (s.memTotalMb - s.memFreeMb).toFloat() / s.memTotalMb * 100f
  else -> s.flashReadMBps
}

@Composable
private fun PerformancePanel(s: TelemetrySnapshot, history: List<TaskManagerViewModel.Sample>, metric: Int, select: (Int) -> Unit) {
  val colors = MaterialTheme.colorScheme
  val band = cpuBand(s.processCpuPct)
  val plotColor = when (metric) { 0 -> LoadColors[band]; 1 -> colors.primary; else -> colors.onSurfaceVariant }
  fun label(i: Int) = when (i) {
    0 -> "%.0f%%".format(s.processCpuPct)
    1 -> "${formatMb((s.memTotalMb - s.memFreeMb).coerceAtLeast(0))} / ${formatMb(s.memTotalMb)}"
    else -> "%.0f MB/s".format(s.flashReadMBps)
  }
  val maximum = if (metric == 2) {
    val peak = history.maxOfOrNull { it.value.flashReadMBps }?.takeIf { it.isFinite() } ?: 0f
    maxOf(100f, kotlin.math.ceil(peak / 100f) * 100f)
  } else 100f
  Column {
    Text("Performance", style = MaterialTheme.typography.titleMedium, modifier = Modifier.padding(vertical = 8.dp))
    Card(Modifier.fillMaxWidth(), shape = RoundedCornerShape(16.dp)) {
      Column(Modifier.padding(16.dp)) {
        Text(MetricNames[metric], style = MaterialTheme.typography.titleMedium)
        Row(Modifier.fillMaxWidth().padding(top = 8.dp), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.Bottom) {
          Text(label(metric), style = MaterialTheme.typography.headlineMedium, modifier = Modifier.weight(1f))
          Text("Last 60 seconds", style = MaterialTheme.typography.labelSmall, color = colors.onSurfaceVariant)
        }
        Row(Modifier.fillMaxWidth().padding(top = 16.dp), verticalAlignment = Alignment.CenterVertically) {
          HistoryChart(history, metric, maximum, plotColor, Modifier.weight(1f).height(132.dp).semantics {
            contentDescription = "${MetricNames[metric]} history, last 60 seconds. Current ${label(metric)}."
          }, grid = true)
          Column(Modifier.height(132.dp).padding(start = 8.dp), verticalArrangement = Arrangement.SpaceBetween) {
            listOf(maximum, maximum / 2, 0f).forEach { n ->
              Text(if (metric == 2) n.toInt().toString() else "${n.toInt()}%", style = MaterialTheme.typography.labelSmall, color = colors.onSurfaceVariant)
            }
          }
        }
        Row(Modifier.fillMaxWidth().padding(top = 9.dp), horizontalArrangement = Arrangement.SpaceBetween) {
          Text("60s ago", style = MaterialTheme.typography.labelSmall)
          Text("Now", style = MaterialTheme.typography.labelSmall)
        }
        if (metric == 0) Row(Modifier.fillMaxWidth().padding(top = 10.dp), horizontalArrangement = Arrangement.SpaceBetween) {
          LoadNames.forEachIndexed { i, name -> LegendDot(LoadColors[i], name) }
        }
      }
    }
    Text("Select a metric", style = MaterialTheme.typography.titleSmall, modifier = Modifier.padding(top = 16.dp, bottom = 5.dp))
    MetricNames.forEachIndexed { i, name ->
      Surface(color = if (i == metric) colors.primaryContainer else colors.background, shape = RoundedCornerShape(10.dp)) {
        Row(Modifier.fillMaxWidth().clickable { select(i) }.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
          Column(Modifier.weight(1f)) {
            Text(name, style = MaterialTheme.typography.titleSmall)
            Text(label(i), style = MaterialTheme.typography.bodySmall, color = colors.onSurfaceVariant)
          }
          HistoryChart(history, i, if (i == 2) maxOf(100f, history.maxOfOrNull { it.value.flashReadMBps } ?: 100f) else 100f,
            if (i == 0) LoadColors[band] else if (i == 1) colors.primary else colors.onSurfaceVariant,
            Modifier.width(92.dp).height(24.dp))
        }
      }
      if (i != metric) HorizontalDivider()
    }
  }
}

@Composable
private fun HistoryChart(
  samples: List<TaskManagerViewModel.Sample>, metric: Int, max: Float,
  tint: Color, modifier: Modifier, grid: Boolean = false
) {
  val gridColor = MaterialTheme.colorScheme.outlineVariant
  Canvas(modifier) {
    if (grid) {
      for (i in 0..4) drawLine(gridColor, Offset(0f, size.height * i / 4), Offset(size.width, size.height * i / 4))
      for (i in 0..6) drawLine(gridColor, Offset(size.width * i / 6, 0f), Offset(size.width * i / 6, size.height))
    }
    val now = samples.lastOrNull()?.atMs ?: return@Canvas
    val points = samples.mapNotNull { sample ->
      val value = metricValue(sample.value, metric)
      if (!value.isFinite() || !max.isFinite() || max <= 0f) null
      else Offset(size.width * (1f - (now - sample.atMs) / 60_000f).coerceIn(0f, 1f),
        size.height * (1f - (value / max).coerceIn(0f, 1f)))
    }
    if (points.isEmpty()) return@Canvas
    val line = Path().apply {
      moveTo(points.first().x, points.first().y)
      points.drop(1).forEach { lineTo(it.x, it.y) }
    }
    if (grid && points.size > 1) {
      val area = Path().apply { addPath(line); lineTo(points.last().x, size.height); lineTo(points.first().x, size.height); close() }
      drawPath(area, tint.copy(alpha = .14f))
    }
    drawPath(line, tint, style = Stroke(if (grid) 2.dp.toPx() else 1.dp.toPx()))
    if (grid) drawCircle(tint, radius = 3.dp.toPx(), center = points.last().copy(x = points.last().x.coerceAtMost(size.width - 3.dp.toPx())))
  }
}
