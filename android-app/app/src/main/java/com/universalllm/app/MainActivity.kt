package com.universalllm.app

import android.app.Activity
import android.os.Bundle
import android.util.Log
import android.widget.TextView

/**
 * M1 placeholder screen: proves the native library loads and answers a JNI call.
 * The real screens belong to the UI track (BUILD_SPEC §12B) — do not grow this.
 */
class MainActivity : Activity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // Create the app-owned external models dir early. If adb creates it instead, the
        // directory is owned by shell and the app cannot traverse it on some ROMs.
        getExternalFilesDir("models")?.mkdirs()

        val info = runCatching { Native.version() }
            .getOrElse { "JNI failure: ${it::class.java.simpleName}: ${it.message}" }

        Log.i(TAG, "engine version: $info")

        setContentView(
            TextView(this).apply {
                text = info
                textSize = 14f
                setPadding(56, 120, 56, 56)
                setTextIsSelectable(true)
            }
        )
    }

    private companion object {
        const val TAG = "ULLM"
    }
}
