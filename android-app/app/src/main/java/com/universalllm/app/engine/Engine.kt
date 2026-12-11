package com.universalllm.app.engine

import com.universalllm.app.engine.gguf.GgufInspector
import com.universalllm.app.engine.planner.Guardrail
import com.universalllm.app.engine.planner.Planner
import com.universalllm.app.engine.profiler.DeviceProfile
import com.universalllm.app.engine.profiler.Profiler
import java.io.File

/**
 * The §7 Kotlin-side surface: string in, JSON out.
 *
 * Every entry point returns a JSON object and never throws — the contract is that a caller can
 * render an error string instead of crashing. The heavy typed work stays in
 * [GgufInspector], [Profiler] and [Planner]; this object only adapts types to strings.
 */
object EngineFacade {

    /** §7 `inspectLocal(path)`: GGUF header as JSON, shard totals included. */
    fun inspectLocal(path: String): String = try {
        val file = File(path)
        val info = GgufInspector.withShards(GgufInspector.inspectFile(path), file)
        GgufInspector.toJson(info)
    } catch (t: Throwable) {
        errorJson("inspectLocal: ${t.message ?: t.javaClass.simpleName}")
    }

    /**
     * §7 `profileDevice(modelsDir, force)`.
     *
     * The benchmark cache lives beside the models so the signature stays exactly as specified;
     * if that location is not writable the profiler simply re-measures.
     */
    fun profileDevice(modelsDir: String, force: Boolean): String = try {
        val cache = File(modelsDir, ".ullm-bench.json")
        Profiler.profile(modelsDir = modelsDir, cacheFile = cache, force = force).toJson()
    } catch (t: Throwable) {
        errorJson("profileDevice: ${t.message ?: t.javaClass.simpleName}")
    }

    /**
     * §7 `plan(infoJson, deviceJson, guardJson)`.
     *
     * `guardJson` may be empty or `{}` to get the Balanced default.
     */
    fun plan(infoJson: String, deviceJson: String, guardJson: String): String = try {
        val info = GgufInspector.fromJson(Json.parse(infoJson))
            ?: return errorJson("plan: infoJson is not a parsed GGUF")
        val device = DeviceProfile.fromJson(Json.parse(deviceJson))
            ?: return errorJson("plan: deviceJson is not a device profile")
        val guardrail = if (guardJson.isBlank() || guardJson.trim() == "{}") {
            Guardrail.balanced
        } else {
            Guardrail.fromJson(Json.parse(guardJson))
        }
        Planner.plan(info, device, guardrail).toJson()
    } catch (t: Throwable) {
        errorJson("plan: ${t.message ?: t.javaClass.simpleName}")
    }

    fun errorJson(message: String): String =
        Json.obj("v" to 1, "ok" to false, "error" to message)
}
