package com.universalllm.app.ui

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.universalllm.app.engine.hf.HfParsing
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request

/** Small company/author avatar beside Explore model names. Falls back to an initial. */
@Composable
fun CompanyLogo(repoId: String, name: String, modifier: Modifier = Modifier) {
  val org = repoId.substringBefore('/').ifBlank { name }.trim()
  var bitmap by remember(repoId) { mutableStateOf<Bitmap?>(CompanyImageCache.bitmap(org)) }

  LaunchedEffect(repoId) { bitmap = CompanyImageCache.load(org) }

  Box(
    modifier
      .size(32.dp)
      .clip(RoundedCornerShape(8.dp))
      .background(MaterialTheme.colorScheme.surfaceVariant),
    contentAlignment = Alignment.Center
  ) {
    val image = bitmap
    if (image != null) {
      Image(
        bitmap = image.asImageBitmap(),
        contentDescription = "$name company logo",
        contentScale = ContentScale.Crop,
        modifier = Modifier.size(32.dp)
      )
    } else {
      Text(
        org.take(1).uppercase().ifBlank { "?" },
        fontWeight = FontWeight.Bold,
        fontSize = 14.sp,
        color = MaterialTheme.colorScheme.onSurfaceVariant
      )
    }
  }
}

private object CompanyImageCache {
  private val http = OkHttpClient.Builder()
    .callTimeout(8, TimeUnit.SECONDS)
    .connectTimeout(5, TimeUnit.SECONDS)
    .readTimeout(8, TimeUnit.SECONDS)
    .build()
  private val imageUrls = ConcurrentHashMap<String, String>()
  private val images = ConcurrentHashMap<String, Bitmap>()
  private val misses = ConcurrentHashMap<String, Boolean>()
  private val lock = Any()

  fun bitmap(org: String): Bitmap? = images[org.trim().removePrefix("@").lowercase()]

  suspend fun load(org: String): Bitmap? = withContext(Dispatchers.IO) {
    val key = org.trim().removePrefix("@").lowercase()
    if (key.isEmpty()) return@withContext null
    images[key]?.let { return@withContext it }
    if (misses.containsKey(key)) return@withContext null
    try {
      val imageUrl = cachedImageUrl(key) ?: discoverImageUrl(key)?.also { imageUrls[key] = it }
      if (imageUrl == null) { misses[key] = true; return@withContext null }
      val bytes = httpGet(imageUrl) ?: run { misses[key] = true; return@withContext null }
      val decoded = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        ?: run { misses[key] = true; return@withContext null }
      synchronized(lock) { images[key] = decoded }
      decoded
    } catch (_: Exception) {
      misses[key] = true
      null
    } catch (_: OutOfMemoryError) {
      misses[key] = true
      null
    }
  }

  private fun cachedImageUrl(key: String): String? =
    imageUrls[key]?.ifBlank { null }

  private fun discoverImageUrl(org: String): String? {
    val request = Request.Builder()
      .url("https://huggingface.co/$org")
      .header("Accept", "text/html, */*")
      .header("User-Agent", "KOMPACTLM/0.1")
      .build()
    val html = http.newCall(request).execute().use { response ->
      if (!response.isSuccessful) return null
      response.body?.string().orEmpty()
    }
    return HfParsing.companyImageUrl(html)
  }

  private fun httpGet(url: String): ByteArray? {
    val request = Request.Builder().url(url).header("User-Agent", "KOMPACTLM/0.1").build()
    return http.newCall(request).execute().use { response ->
      if (!response.isSuccessful) return null
      response.body?.bytes()
    }
  }
}
