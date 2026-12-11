package com.universalllm.app.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

// LM Studio-like dark theme (UI_BRIEF §3): near-black background (#0F1115),
// blue accent (#2F7CF6) for the selected nav item and primary buttons.
private val DarkColors = darkColorScheme(
  primary = Color(0xFF2F7CF6),
  onPrimary = Color.White,
  primaryContainer = Color(0xFF1D4E9E),
  onPrimaryContainer = Color(0xFFD6E4FF),
  secondary = Color(0xFF7AA5F8),
  background = Color(0xFF0F1115),
  onBackground = Color(0xFFE8EAED),
  surface = Color(0xFF171A21),
  onSurface = Color(0xFFE8EAED),
  surfaceVariant = Color(0xFF1F232D),
  onSurfaceVariant = Color(0xFF9AA0AE),
  error = Color(0xFFE5484D),
  onError = Color.White,
  outline = Color(0xFF2A2E38)
)

@Composable
fun UniversalLlmTheme(content: @Composable () -> Unit) {
  MaterialTheme(
    colorScheme = DarkColors,
    typography = Typography(),
    content = content
  )
}
