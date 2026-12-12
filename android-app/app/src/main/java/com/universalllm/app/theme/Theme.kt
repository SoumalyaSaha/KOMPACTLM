package com.universalllm.app.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

// Approved near-black surfaces with a restrained violet selection color.
private val DarkColors = darkColorScheme(
  primary = Color(0xFFC6AEE8),
  onPrimary = Color(0xFF271737),
  primaryContainer = Color(0xFF342A41),
  onPrimaryContainer = Color(0xFFF3E6FF),
  secondary = Color(0xFFC5ADC9),
  secondaryContainer = Color(0xFF342A41),
  onSecondaryContainer = Color(0xFFE9DAFA),
  background = Color(0xFF080809),
  onBackground = Color(0xFFF4F4F5),
  surface = Color(0xFF151516),
  surfaceContainer = Color(0xFF151516),
  surfaceContainerHigh = Color(0xFF1B191D),
  outlineVariant = Color(0xFF303033),
  onSurface = Color(0xFFF4F4F5),
  surfaceVariant = Color(0xFF212024),
  onSurfaceVariant = Color(0xFFBABABC),
  error = Color(0xFFFFB4AB),
  onError = Color(0xFF690005),
  outline = Color(0xFF535058)
)

@Composable
fun UniversalLlmTheme(content: @Composable () -> Unit) {
  MaterialTheme(
    colorScheme = DarkColors,
    typography = Typography(),
    content = content
  )
}
