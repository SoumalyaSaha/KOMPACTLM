package com.universalllm.app.service

import android.app.ActivityManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.util.Log
import com.universalllm.app.engine.LoadedModel
import com.universalllm.app.engine.NativeEngine
import java.util.concurrent.Executors

/**
 * Foreground service that owns the process while a model is loaded (BUILD_SPEC §8).
 *
 * It deliberately does **not** hold a wake-lock: inference runs only while the user is using
 * the app, and a stale wake-lock is exactly how an offline LLM gets an OEM battery warning.
 * What it does hold is `specialUse` foreground status, which is what keeps the process out of
 * Android's cached-app freezer during a long generation.
 *
 * Memory watchdog: `TRIM_MEMORY_RUNNING_*` has not been delivered since Android 14, so this
 * polls `ActivityManager.getMemoryInfo()` every 2 s instead and ejects below a hard floor.
 */
class InferenceService : Service() {

    private val handler = Handler(Looper.getMainLooper())
    private val watchdog = object : Runnable {
        override fun run() {
            if (watchMemory()) return
            handler.postDelayed(this, CHECK_INTERVAL_MS)
        }
    }

    private var watching = false

    // Step 0 (#3): eject waits on the native engine mutex, which generate() holds for
    // its whole duration. Service callbacks run on the main thread, so ejecting here
    // risks an ANR; it always goes through this dedicated thread instead.
    private val ejectExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "ullm-eject").apply { isDaemon = true }
    }

    override fun onCreate() {
        super.onCreate()
        createChannels()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_EJECT -> {
                ejectAsync(reason = null, alert = false)
                return START_NOT_STICKY
            }
            else -> startForeground(NOTIFICATION_ID, buildOngoingNotification())
        }
        startWatchdog()
        return START_NOT_STICKY
    }

    override fun onLowMemory() {
        Log.w(TAG, "onLowMemory: ejecting model")
        autoEject("System reported low memory")
    }

    override fun onTrimMemory(level: Int) {
        if (level >= TRIM_MEMORY_COMPLETE) {
            Log.w(TAG, "onTrimMemory($level): ejecting model")
            autoEject("The system needs this process's memory")
        }
    }

    override fun onDestroy() {
        watching = false
        handler.removeCallbacksAndMessages(null)
        ejectExecutor.shutdown()
        super.onDestroy()
    }

    /** Eject off the main thread; state changes return to the main handler afterwards. */
    private fun ejectAsync(reason: String?, alert: Boolean) {
        try {
            ejectExecutor.execute {
                val result = try {
                    NativeEngine.eject()
                } catch (t: Throwable) {
                    Log.w(TAG, "eject failed: ${t.javaClass.simpleName}: ${t.message}")
                    null
                }
                handler.post {
                    LoadedModel.clear()
                    if (result != null) {
                        Log.i(
                            TAG,
                            if (reason == null) {
                                "notification EJECT wasLoaded=${result.wasLoaded} ${result.ms} ms"
                            } else {
                                "auto-eject reason=\"$reason\" wasLoaded=${result.wasLoaded}"
                            },
                        )
                        if (alert && result.wasLoaded && reason != null) postAlert(reason)
                    }
                    stopSelf()
                }
            }
        } catch (t: Throwable) {
            // Executor shut down during teardown; nothing sensible left to do.
            Log.w(TAG, "cannot queue eject: ${t.javaClass.simpleName}: ${t.message}")
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    /** Returns true when it ejected and the loop must stop. */
    private fun watchMemory(): Boolean {
        val manager = getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return false
        val info = ActivityManager.MemoryInfo()
        manager.getMemoryInfo(info)
        if (!info.lowMemory && info.availMem > FLOOR_BYTES) return false
        Log.w(
            TAG,
            "watchdog: availMem=${info.availMem / MIB} MiB lowMemory=${info.lowMemory} " +
                "threshold=${FLOOR_BYTES / MIB} MiB",
        )
        autoEject("Low memory (${info.availMem / MIB} MiB available)")
        return true
    }

    private fun startWatchdog() {
        if (watching) return
        watching = true
        handler.postDelayed(watchdog, CHECK_INTERVAL_MS)
    }

    private fun autoEject(reason: String) {
        ejectAsync(reason = reason, alert = true)
    }

    private fun buildOngoingNotification(): Notification {
        val eject = PendingIntent.getService(
            this,
            1,
            ejectIntent(this),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val open = packageManager.getLaunchIntentForPackage(packageName)?.let {
            PendingIntent.getActivity(
                this,
                2,
                it,
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
            )
        }
        return Notification.Builder(this, CHANNEL_ONGOING)
            .setSmallIcon(android.R.drawable.stat_notify_sync)
            .setContentTitle("Model ready")
            .setContentText("KOMPACTLM is keeping the model loaded for offline chat.")
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .addAction(
                Notification.Action.Builder(null, "Eject", eject).build(),
            )
            .apply { if (open != null) setContentIntent(open) }
            .build()
    }

    private fun postAlert(reason: String) {
        val notification = Notification.Builder(this, CHANNEL_ALERTS)
            .setSmallIcon(android.R.drawable.stat_notify_error)
            .setContentTitle("Model ejected")
            .setContentText(reason)
            .setAutoCancel(true)
            .build()
        try {
            val manager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            manager.notify(ALERT_ID, notification)
        } catch (t: Throwable) {
            Log.w(TAG, "cannot post eject alert: ${t.message}")
        }
    }

    private fun createChannels() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val manager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        manager.createNotificationChannel(
            NotificationChannel(
                CHANNEL_ONGOING,
                "Loaded model",
                NotificationManager.IMPORTANCE_LOW,
            ).apply {
                description = "Keeps the on-device model resident while you chat."
                setShowBadge(false)
            },
        )
        manager.createNotificationChannel(
            NotificationChannel(
                CHANNEL_ALERTS,
                "Model alerts",
                NotificationManager.IMPORTANCE_DEFAULT,
            ).apply { description = "For example, when the model is ejected for low memory." },
        )
    }

    companion object {
        private const val TAG = "ULLM"
        private const val CHANNEL_ONGOING = "ullm_inference"
        private const val CHANNEL_ALERTS = "ullm_alerts"
        private const val NOTIFICATION_ID = 1001
        private const val ALERT_ID = 1002
        private const val ACTION_START = "com.universalllm.app.service.START"
        const val ACTION_EJECT = "com.universalllm.app.service.EJECT"
        private const val CHECK_INTERVAL_MS = 2_000L
        private const val TRIM_MEMORY_COMPLETE = 80
        private const val MIB = 1024L * 1024L

        /**
         * Hard floor, below the planner's Balanced reserve: the planner decides whether a load
         * may *start*, this decides when an already-loaded model must go so the process is not
         * killed. 320 MiB leaves room for the UI and a transient allocation spike.
         */
        private const val FLOOR_BYTES = 320L * MIB

        fun ejectIntent(context: Context): Intent =
            Intent(context, InferenceService::class.java).setAction(ACTION_EJECT)

        fun start(context: Context) {
            val intent = Intent(context, InferenceService::class.java).setAction(ACTION_START)
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    context.startForegroundService(intent)
                } else {
                    context.startService(intent)
                }
            } catch (t: Throwable) {
                // Background-start restrictions on Android 12+ can refuse this when the UI is
                // not visible. Loading still works; the service is a lifetime guarantee, not
                // an inference requirement.
                Log.w(TAG, "cannot start InferenceService: ${t.javaClass.simpleName}: ${t.message}")
            }
        }

        fun stop(context: Context) {
            try {
                context.stopService(Intent(context, InferenceService::class.java))
            } catch (_: Throwable) {
                // Nothing to stop.
            }
        }
    }
}
