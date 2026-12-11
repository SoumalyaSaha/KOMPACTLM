package com.universalllm.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.universalllm.app.engine.contract.Badge

fun formatBytes(bytes: Long): String {
  val gb = bytes.toDouble() / (1024 * 1024 * 1024)
  if (gb >= 1) return "%.2f GB".format(gb)
  val mb = bytes.toDouble() / (1024 * 1024)
  if (mb >= 1) return "%.2f MB".format(mb)
  return "%.0f KB".format(bytes.toDouble() / 1024)
}

fun formatCount(n: Long): String = "%,d".format(n)

fun formatMb(mb: Long): String =
  if (mb >= 1024) "%.1f GB".format(mb / 1024.0) else "$mb MB"

@Composable
fun TagChip(
  text: String,
  color: Color = MaterialTheme.colorScheme.surfaceVariant,
  textColor: Color = MaterialTheme.colorScheme.onSurfaceVariant
) {
  Surface(color = color, shape = RoundedCornerShape(4.dp)) {
    Text(
      text,
      modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
      style = MaterialTheme.typography.labelSmall,
      color = textColor
    )
  }
}

private fun badgeColors(badge: Badge): Pair<Color, Color> = when (badge) {
  Badge.FullRamFit -> Color(0xFF1F6F3B) to Color(0xFFB7F0C9)
  Badge.PartialOffload -> Color(0xFF7A5A00) to Color(0xFFFFE08A)
  Badge.HeavyOffload -> Color(0xFF8A3D00) to Color(0xFFFFC48A)
  Badge.LoadsButStreams -> Color(0xFF8A3D00) to Color(0xFFFFC48A)
  Badge.TooLarge -> Color(0xFF7A1F1F) to Color(0xFFFFB3B3)
}

@Composable
fun BadgeChip(badge: Badge?) {
  if (badge == null) { TagChip("Not checked"); return }
  val (bg, fg) = badgeColors(badge)
  val label = when (badge) {
    Badge.FullRamFit -> "Fully offloadable on RAM"
    Badge.PartialOffload -> "Partially offloadable (RAM + storage)"
    Badge.HeavyOffload -> "Partially offloadable (RAM + storage) — slow"
    Badge.LoadsButStreams -> "Loads but streams from storage"
    Badge.TooLarge -> "Likely too large for this phone"
  }
  TagChip(text = label, color = bg, textColor = fg)
}

@Composable
fun SectionTitle(text: String) {
  Text(
    text,
    style = MaterialTheme.typography.titleMedium,
    modifier = Modifier.padding(top = 16.dp, bottom = 8.dp)
  )
}

@Composable
fun StatRow(label: String, value: String) {
  Row(
    Modifier.fillMaxWidth().padding(vertical = 4.dp),
    horizontalArrangement = Arrangement.SpaceBetween
  ) {
    Text(label, color = MaterialTheme.colorScheme.onSurfaceVariant)
    Text(value)
  }
}

/** Three-segment RAM bar: OS + apps (grey-blue), model (blue), free (dark). */
@Composable
fun RamBar(osMb: Long, modelMb: Long, freeMb: Long) {
  val os = osMb.coerceAtLeast(0L).toFloat()
  val model = modelMb.coerceAtLeast(0L).toFloat()
  val free = freeMb.coerceAtLeast(0L).toFloat()
  val total = os + model + free
  val segments = buildList {
    if (os > 0f) add(os to Color(0xFF5B6B8C))
    if (model > 0f) add(model to Color(0xFF2F7CF6))
    if (free > 0f) add(free to Color(0xFF2A2E38))
  }
  Row(Modifier.fillMaxWidth().height(16.dp).clip(RoundedCornerShape(8.dp))) {
    if (segments.isEmpty() || !total.isFinite() || total <= 0f) {
      Box(Modifier.fillMaxWidth().fillMaxHeight().background(Color(0xFF2A2E38)))
    } else {
      segments.forEach { (value, color) ->
        Box(Modifier.weight(value / total).fillMaxHeight().background(color))
      }
    }
  }
}

@Composable
fun LegendDot(color: Color, text: String) {
  Row(verticalAlignment = Alignment.CenterVertically) {
    Box(Modifier.size(10.dp).background(color, RoundedCornerShape(5.dp)))
    Spacer(Modifier.width(4.dp))
    Text(text, style = MaterialTheme.typography.bodySmall)
  }
}

@Composable
fun EmptyState(
  icon: ImageVector,
  title: String,
  body: String,
  actionLabel: String? = null,
  onAction: (() -> Unit)? = null
) {
  Column(
    Modifier.fillMaxSize().padding(32.dp),
    horizontalAlignment = Alignment.CenterHorizontally,
    verticalArrangement = Arrangement.Center
  ) {
    Icon(icon, contentDescription = null, modifier = Modifier.size(48.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
    Spacer(Modifier.height(16.dp))
    Text(title, style = MaterialTheme.typography.titleMedium)
    Spacer(Modifier.height(8.dp))
    Text(body, color = MaterialTheme.colorScheme.onSurfaceVariant, textAlign = TextAlign.Center)
    if (actionLabel != null && onAction != null) {
      Spacer(Modifier.height(16.dp))
      Button(onClick = onAction) { Text(actionLabel) }
    }
  }
}

@Composable
fun LoadingState(text: String = "Loading…") {
  Column(
    Modifier.fillMaxSize(),
    horizontalAlignment = Alignment.CenterHorizontally,
    verticalArrangement = Arrangement.Center
  ) {
    CircularProgressIndicator()
    Spacer(Modifier.height(12.dp))
    Text(text, color = MaterialTheme.colorScheme.onSurfaceVariant)
  }
}
