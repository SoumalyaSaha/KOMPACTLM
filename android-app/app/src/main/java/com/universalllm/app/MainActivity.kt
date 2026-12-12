package com.universalllm.app

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import com.universalllm.app.engine.RealEngine

/**
 * Compose host. The engine is constructed once per ViewModelStore, not per recomposition.
 * KOMPACTLM app identity, native initialization, launch intent and permissions remain host-owned.
 */
class MainActivity : ComponentActivity() {

    private val requestNotifications = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { /* FGS works without notification visibility; inference does not depend on it. */ }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // Create the app-owned external models dir early. If adb creates it instead, the
        // directory is owned by shell and the app cannot traverse it on some ROMs.
        getExternalFilesDir("models")?.mkdirs()

        // Turnip spike: must precede any Vulkan use (version() below initialises ggml's
        // Vulkan instance exactly once). No-op when no bundled driver is present.
        runCatching { Native.prepareTurnip(filesDir.absolutePath) }

        val info = runCatching { Native.version() }
            .getOrElse { "JNI failure: ${it::class.java.simpleName}: ${it.message}" }
        Log.i(TAG, "engine version: $info")

        enableEdgeToEdge()

        val owner = ViewModelProvider(this, viewModelFactory {
            initializer { FriendUiOwner(RealEngine(applicationContext)) }
        })[FriendUiOwner::class.java]

        setContent { FriendUi(owner) }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            requestNotifications.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
    }

    private companion object {
        const val TAG = "ULLM"
    }
}