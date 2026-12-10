package com.universalllm.app

/**
 * JNI entry point. Loaded once per process.
 *
 * Only loadModel/generate/cancel/eject will cross JNI in the finished engine
 * (BUILD_SPEC §7); version() is the M1 build-chain probe.
 */
object Native {

    init {
        System.loadLibrary("universal_llm")
    }

    /**
     * Returns JSON: {"v":1,"llama":"<version>","system":"<cpu backend info>"}
     */
    external fun version(): String
}
