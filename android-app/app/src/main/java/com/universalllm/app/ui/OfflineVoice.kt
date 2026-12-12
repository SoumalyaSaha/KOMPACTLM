package com.universalllm.app.ui

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.*
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner

internal data class OfflineVoice(
  val listening: Boolean, val error: String?, val energy: Float, val partial: String,
  val start: () -> Unit, val finish: () -> Unit, val cancel: () -> Unit
)

@Composable
internal fun rememberOfflineVoice(onText: (String) -> Unit): OfflineVoice {
  val context = LocalContext.current
  val owner = LocalLifecycleOwner.current
  val callback by rememberUpdatedState(onText)
  var recognizer by remember { mutableStateOf<SpeechRecognizer?>(null) }
  var listening by remember { mutableStateOf(false) }
  var feedback by remember { mutableStateOf<String?>(null) }
  var energy by remember { mutableFloatStateOf(0f) }
  var partial by remember { mutableStateOf("") }
  fun release() {
    val active = recognizer
    recognizer = null
    listening = false
    active?.destroy()
  }
  fun begin() {
    if (recognizer != null) return
    if (Build.VERSION.SDK_INT < 31 || !SpeechRecognizer.isOnDeviceRecognitionAvailable(context)) {
      feedback = "On-device speech recognition is unavailable."
      return
    }
    try {
      val active = SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
      recognizer = active
      partial = ""
      energy = 0f
      active.setRecognitionListener(object : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) {}
        override fun onBeginningOfSpeech() {}
        override fun onRmsChanged(rmsdB: Float) { if (recognizer === active) energy = ((rmsdB + 2) / 12).coerceIn(0f, 1f) }
        override fun onBufferReceived(buffer: ByteArray?) {}
        override fun onEndOfSpeech() {}
        override fun onEvent(eventType: Int, params: Bundle?) {}
        override fun onError(error: Int) {
          if (recognizer !== active) return
          release()
          feedback = if (error == SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS) "Microphone permission is unavailable."
          else "On-device speech could not transcribe the recording. Try again."
        }
        override fun onPartialResults(results: Bundle?) {
          if (recognizer === active) partial = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull().orEmpty()
        }
        override fun onResults(results: Bundle?) {
          if (recognizer !== active) return
          val text = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()
          release()
          if (!text.isNullOrBlank()) callback(text)
          else feedback = "No speech recognized."
        }
      })
      listening = true
      active.startListening(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
        .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
        .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
        .putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true))
    } catch (_: RuntimeException) {
      release()
      feedback = "On-device voice input is unavailable."
    }
  }
  val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
    if (granted && owner.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) begin()
    else if (!granted) feedback = "Microphone permission is required for voice input."
  }
  DisposableEffect(owner) {
    val observer = LifecycleEventObserver { _, event -> if (event == Lifecycle.Event.ON_STOP) release() }
    owner.lifecycle.addObserver(observer)
    onDispose { owner.lifecycle.removeObserver(observer); release() }
  }
  return OfflineVoice(listening, feedback, energy, partial,
    start = {
      feedback = null
      if (Build.VERSION.SDK_INT < 31 || !SpeechRecognizer.isOnDeviceRecognitionAvailable(context))
        feedback = "On-device speech recognition is unavailable."
      else if (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) begin()
      else permission.launch(Manifest.permission.RECORD_AUDIO)
    },
    finish = { recognizer?.stopListening() }, cancel = { recognizer?.cancel(); release() }
  )
}
