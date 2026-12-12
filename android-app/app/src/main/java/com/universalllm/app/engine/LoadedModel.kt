package com.universalllm.app.engine

/**
 * Process-wide "what is loaded" flag.
 *
 * The notification's EJECT action and the memory watchdog both free the model from
 * `InferenceService`, which is a different component from whichever `RealEngine` instance the UI
 * holds. Without a shared holder the engine would keep reporting a model that native code has
 * already freed, and `generate()` would only fail deep inside JNI. This is deliberately tiny and
 * volatile rather than a second state machine: native llama.cpp is the single source of truth for
 * *whether* a model exists at a given instant, and this only tells Kotlin to stop asking.
 */
internal object LoadedModel {
    @Volatile
    var path: String? = null

    @Volatile
    var bytes: Long = 0L

    @Volatile
    var ctx: Int = 0

    /**
     * Bytes pinned outside the process RSS by a GPU backend (Step 0 #6). Phones are
     * UMA: driver allocations consume the same system RAM but never appear in
     * RssAnon, so telemetry must add this ledger to avoid under-reporting the model.
     * Zero for the CPU backend; grown by the backend allocation wrapper if/when one
     * is enabled, and cleared with the model.
     */
    @Volatile
    var pinnedGpuBytes: Long = 0L

    fun clear() {
        path = null
        bytes = 0L
        ctx = 0
        pinnedGpuBytes = 0L
    }
}
