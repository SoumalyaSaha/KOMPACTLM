package com.universalllm.app.ui

import android.graphics.BitmapFactory
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp

@Composable
internal fun ModelArtwork(repoId: String?) {
  val asset = when (repoId?.substringBefore('/')?.lowercase()) {
    "qwen" -> "qwen"
    "google" -> "google"
    "huggingfacetb" -> "smollm"
    else -> null
  }
  val assets = LocalContext.current.assets
  val logo = remember(asset, assets) {
    asset?.let { runCatching { assets.open("universal-ui/$it.jpg").use { BitmapFactory.decodeStream(it)?.asImageBitmap() } }.getOrNull() }
  }
  Box(
    Modifier.size(42.dp).clip(RoundedCornerShape(9.dp)).background(MaterialTheme.colorScheme.primaryContainer),
    contentAlignment = Alignment.Center
  ) {
    if (logo != null) Image(logo, null, Modifier.size(42.dp))
    else Icon(Icons.Filled.Memory, null, tint = MaterialTheme.colorScheme.primary)
  }
}
