// Thin JNI wrapper around llama.cpp (Route B, BUILD_SPEC §1/§6.5/§7).
//
// Rules that apply to every function here:
//   * validate arguments before touching llama.cpp (a C++ abort cannot be caught across JNI),
//   * never let an exception, abort or crash escape: every entry point is try/catch(...),
//   * return JSON with a "v": 1 field; failures are {"v":1,"ok":false,"error":"..."}.
//
// The engine owns at most one model at a time. load/generate/eject are serialised with a
// mutex; cancel() only flips an atomic so it can be called from another thread while a
// generation is running. Never call eject() from inside a TokenSink callback — it would
// deadlock on that mutex (documented in SCHEMAS.md).

#include <jni.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#include <malloc.h>
#endif
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "json.h"
#include "llama.h"

// Turnip spike (experiment branch only): probe a bundled Mesa Turnip driver
// through libadrenotools without touching the ggml loader yet.
#include <dlfcn.h>
#include <fstream>
#include <vulkan/vulkan.h>
#include "adrenotools/driver.h"

namespace {

using Clock = std::chrono::steady_clock;

struct EngineState {
    std::mutex mu;

    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    bool backendReady = false;

    // Tokens currently occupying sequence 0 (prompt + everything generated so far).
    // Kept on the Kotlin side of the cache so a follow-up turn can reuse its KV prefix.
    std::vector<llama_token> cachedTokens;

    int nCtx = 0;
    int nBatch = 512;

    std::atomic<bool> cancel{false};
};

EngineState g;

// Turnip spike: libvulkan handle pre-loaded through libadrenotools with the bundled
// Mesa Turnip driver from filesDir. ggml-vulkan picks it up via the weak symbol
// ullm_turnip_libvulkan_handle() (patch 0004). Null = vendor driver path.
void * g_turnipHandle = nullptr;

// NOTE: ullm_turnip_libvulkan_handle() is defined after the anonymous namespace
// closes (external linkage), or ggml-vulkan's weak reference cannot bind to it.

// ---- small helpers ----------------------------------------------------------------------

std::string toStd(JNIEnv * env, jstring value) {
    if (value == nullptr) return std::string();
    const char * chars = env->GetStringUTFChars(value, nullptr);
    if (chars == nullptr) return std::string();
    std::string out(chars);
    env->ReleaseStringUTFChars(value, chars);
    return out;
}

jstring toJava(JNIEnv * env, const std::string & value) {
    return env->NewStringUTF(value.c_str());
}

std::string errorJson(const std::string & message) {
    return "{\"v\":1,\"ok\":false,\"error\":" + ullm::jsonString(message) + "}";
}

std::string okJson() { return "{\"v\":1,\"ok\":true}"; }

std::string jsonBool(bool value) { return value ? "true" : "false"; }

double msSince(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

#if defined(__ANDROID__)
// llama.cpp logs to stderr, which Android discards for apps. Route it to logcat instead so the
// load log (buffer sizes, offload decisions) is available as evidence (BUILD_SPEC §6.4).
void androidLogCallback(enum ggml_log_level level, const char * text, void * /*userData*/) {
    int priority = ANDROID_LOG_DEFAULT;
    switch (level) {
        case GGML_LOG_LEVEL_ERROR: priority = ANDROID_LOG_ERROR; break;
        case GGML_LOG_LEVEL_WARN:  priority = ANDROID_LOG_WARN;  break;
        case GGML_LOG_LEVEL_INFO:  priority = ANDROID_LOG_INFO;  break;
        case GGML_LOG_LEVEL_DEBUG: priority = ANDROID_LOG_DEBUG; break;
        default:                   priority = ANDROID_LOG_VERBOSE; break;
    }
    __android_log_write(priority, "ULLM-native", text);
}
#endif

bool cancelled(JNIEnv * env) {
    return g.cancel.load(std::memory_order_relaxed) || env->ExceptionCheck();
}

// Returns true and fills `out` on success. A negative first call means "buffer too small".
bool tokenizeText(const llama_vocab * vocab,
                  const std::string & text,
                  bool addSpecial,
                  std::vector<llama_token> & out,
                  std::string & error) {
    const int needed = -llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                       nullptr, 0, addSpecial, true);
    if (needed <= 0) {
        out.clear();
        if (needed == 0) return true;
        error = "tokenizer rejected the prompt";
        return false;
    }
    out.resize(static_cast<size_t>(needed));
    const int written = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                       out.data(), needed, addSpecial, true);
    if (written < 0) {
        error = "tokenizer failed to encode the prompt";
        return false;
    }
    out.resize(static_cast<size_t>(written));
    return true;
}

ggml_type kvTypeFromString(const std::string & name) {
    if (name == "f16" || name == "fp16") return GGML_TYPE_F16;
    if (name == "q4_0") return GGML_TYPE_Q4_0;
    return GGML_TYPE_Q8_0; // default per BUILD_SPEC §6.8
}

// ---- load config ------------------------------------------------------------------------

struct LoadConfig {
    int nCtx = 4096;
    int nBatch = 512;
    int nThreads = 4;
    int nThreadsBatch = 4;
    bool mlock = false;
    bool verbose = false; // route llama.cpp's log to logcat (evidence, not the default)
    ggml_type kvType = GGML_TYPE_Q8_0;
};

bool parseLoadConfig(const std::string & text, LoadConfig & cfg, std::string & error) {
    if (text.empty()) return true;
    ullm::Json root;
    std::string parseError;
    if (!ullm::jsonParse(text, root, parseError)) {
        error = "bad config JSON: " + parseError;
        return false;
    }
    if (const ullm::Json * v = root.get("nCtx")) cfg.nCtx = v->integer(cfg.nCtx);
    if (const ullm::Json * v = root.get("nBatch")) cfg.nBatch = v->integer(cfg.nBatch);
    if (const ullm::Json * v = root.get("nThreads")) cfg.nThreads = v->integer(cfg.nThreads);
    if (const ullm::Json * v = root.get("nThreadsBatch")) cfg.nThreadsBatch = v->integer(cfg.nThreadsBatch);
    if (const ullm::Json * v = root.get("mlock")) cfg.mlock = v->booleanOr(false);
    if (const ullm::Json * v = root.get("verbose")) cfg.verbose = v->booleanOr(false);
    if (const ullm::Json * v = root.get("kvType")) cfg.kvType = kvTypeFromString(v->str("q8_0"));

    cfg.nCtx = std::max(256, std::min(cfg.nCtx, 131072));
    cfg.nBatch = std::max(32, std::min(cfg.nBatch, 4096));
    cfg.nThreads = std::max(1, std::min(cfg.nThreads, 16));
    cfg.nThreadsBatch = std::max(1, std::min(cfg.nThreadsBatch, 16));
    return true;
}

// ---- generation config ------------------------------------------------------------------

struct GenConfig {
    int maxTokens = 64;
    float temperature = 0.7f;
    int topK = 40;
    float topP = 0.95f;
    float minP = 0.05f;
    float repeatPenalty = 1.1f;
    int repeatLastN = 64;
    uint32_t seed = LLAMA_DEFAULT_SEED;
    bool ignoreEos = false; // benchmark-only: keep generating past EOG
};

struct Message {
    std::string role;
    std::string content;
};

bool parseGenerateRequest(const std::string & messagesJson,
                          const std::string & paramsJson,
                          std::vector<Message> & messages,
                          GenConfig & cfg,
                          std::string & error) {
    ullm::Json root;
    std::string parseError;
    if (!ullm::jsonParse(messagesJson, root, parseError)) {
        error = "bad messages JSON: " + parseError;
        return false;
    }
    const ullm::Json * list = root.get("messages");
    if (list == nullptr || !list->isArray() || list->array.empty()) {
        error = "messages must be a non-empty array";
        return false;
    }
    for (const auto & item : list->array) {
        const ullm::Json * role = item.get("role");
        const ullm::Json * content = item.get("content");
        if (role == nullptr || content == nullptr) {
            error = "each message needs role and content";
            return false;
        }
        messages.push_back({role->str(), content->str()});
    }

    if (paramsJson.empty()) return true;
    ullm::Json params;
    if (!ullm::jsonParse(paramsJson, params, parseError)) {
        error = "bad params JSON: " + parseError;
        return false;
    }
    if (const ullm::Json * v = params.get("maxTokens")) cfg.maxTokens = v->integer(cfg.maxTokens);
    if (const ullm::Json * v = params.get("temperature")) cfg.temperature = static_cast<float>(v->num(cfg.temperature));
    if (const ullm::Json * v = params.get("topK")) cfg.topK = v->integer(cfg.topK);
    if (const ullm::Json * v = params.get("topP")) cfg.topP = static_cast<float>(v->num(cfg.topP));
    if (const ullm::Json * v = params.get("minP")) cfg.minP = static_cast<float>(v->num(cfg.minP));
    if (const ullm::Json * v = params.get("repeatPenalty")) cfg.repeatPenalty = static_cast<float>(v->num(cfg.repeatPenalty));
    if (const ullm::Json * v = params.get("repeatLastN")) cfg.repeatLastN = v->integer(cfg.repeatLastN);
    if (const ullm::Json * v = params.get("seed")) cfg.seed = static_cast<uint32_t>(v->num(static_cast<double>(cfg.seed)));
    if (const ullm::Json * v = params.get("ignoreEos")) cfg.ignoreEos = v->booleanOr(false);

    cfg.maxTokens = std::max(1, std::min(cfg.maxTokens, 8192));
    return true;
}

// ---- chat template ----------------------------------------------------------------------

bool applyChatTemplate(llama_model * model,
                       const std::vector<Message> & messages,
                       std::string & out,
                       bool & usedFallback,
                       std::string & error) {
    std::vector<llama_chat_message> chat;
    chat.reserve(messages.size());
    for (const auto & m : messages) {
        chat.push_back({m.role.c_str(), m.content.c_str()});
    }

    const char * tmpl = llama_model_chat_template(model, nullptr);
    usedFallback = false;

    int32_t needed = llama_chat_apply_template(tmpl, chat.data(), chat.size(), true, nullptr, 0);
    if (needed < 0) {
        // The embedded template is missing or not one llama.cpp understands.
        // nullptr selects the built-in ChatML template (§6.5).
        tmpl = nullptr;
        usedFallback = true;
        needed = llama_chat_apply_template(tmpl, chat.data(), chat.size(), true, nullptr, 0);
    }
    if (needed < 0) {
        error = "no usable chat template";
        return false;
    }

    out.resize(static_cast<size_t>(needed));
    int32_t written = llama_chat_apply_template(tmpl, chat.data(), chat.size(), true,
                                                out.data(), needed);
    if (written < 0) {
        error = "chat template application failed";
        return false;
    }
    out.resize(static_cast<size_t>(written));
    return true;
}

// Drops the oldest non-system turn(s) until the token count fits. Returns how many were dropped.
int trimToFit(std::vector<Message> & messages, size_t budgetTokens,
              llama_model * model, const llama_vocab * vocab,
              std::vector<llama_token> & tokens) {
    int dropped = 0;
    while (true) {
        std::string prompt;
        bool fallback = false;
        std::string error;
        if (!applyChatTemplate(model, messages, prompt, fallback, error)) return dropped;
        if (!tokenizeText(vocab, prompt, true, tokens, error)) return dropped;
        if (tokens.size() + 1 <= budgetTokens) return dropped;

        // Find the oldest non-system message. If the next one is an assistant reply,
        // drop it too so the remaining history still alternates roles.
        size_t first = messages.size();
        for (size_t i = 0; i < messages.size(); ++i) {
            if (messages[i].role != "system") { first = i; break; }
        }
        if (first >= messages.size()) return dropped;
        messages.erase(messages.begin() + static_cast<long>(first));
        dropped++;
        if (first < messages.size() && messages[first].role == "assistant") {
            messages.erase(messages.begin() + static_cast<long>(first));
            dropped++;
        }
    }
}

// ---- KV / batch -------------------------------------------------------------------------

int decodeChunk(llama_context * ctx, const llama_token * tokens, int count,
                int startPos, bool logitsOnLast) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (batch == nullptr) return -1;

    for (int i = 0; i < count; ++i) {
        llama_pos pos = startPos + i;
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            llama_batch_ext_free(batch);
            return -1;
        }
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, logitsOnLast && (i == count - 1));
    }

    const int32_t ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    return ret;
}

// Turnip spike: pre-load libvulkan through libadrenotools when the bundled
// driver <filesDir>/libvulkan_freedreno.so exists. Must run before ggml's
// one-shot Vulkan instance init (it is called from Kotlin at app start, and
// again from loadModel as a fallback). No-op when the driver is absent.
bool ensureTurnip(const std::string & filesDir) {
    if (g_turnipHandle != nullptr) return true;
    const std::string driverPath = filesDir + "/libvulkan_freedreno.so";
    struct stat st {};
    if (::stat(driverPath.c_str(), &st) != 0) return false;

    Dl_info info {};
    if (!dladdr(reinterpret_cast<void *>(&ensureTurnip), &info) || info.dli_fname == nullptr) return false;
    const std::string libPath = info.dli_fname;
    const size_t libSlash = libPath.rfind('/');
    if (libSlash == std::string::npos) return false;
    const std::string nativeLibDir = libPath.substr(0, libSlash);

    g_turnipHandle = adrenotools_open_libvulkan(RTLD_NOW, ADRENOTOOLS_DRIVER_CUSTOM, nullptr,
                                                nativeLibDir.c_str(), (filesDir + "/").c_str(),
                                                "libvulkan_freedreno.so", nullptr, nullptr);
#if defined(__ANDROID__)
    __android_log_print(ANDROID_LOG_INFO, "ULLM-native",
                        "turnip spike: handle=%p nativeLibDir=%s filesDir=%s",
                        g_turnipHandle, nativeLibDir.c_str(), filesDir.c_str());
#endif
    return g_turnipHandle != nullptr;
}

// Fallback: derive filesDir from the model path (<filesDir>/models/<file>).
void ensureTurnipLocked(const std::string & modelPath) {
    const size_t slash = modelPath.rfind('/');
    if (slash == std::string::npos) return;
    const size_t dirSlash = modelPath.rfind('/', slash - 1);
    if (dirSlash == std::string::npos) return;
    ensureTurnip(modelPath.substr(0, dirSlash));
}

void freeEngineLocked() {
    if (g.ctx != nullptr) {
        llama_free(g.ctx);
        g.ctx = nullptr;
    }
    if (g.model != nullptr) {
        llama_model_free(g.model);
        g.model = nullptr;
    }
    g.cachedTokens.clear();
    g.nCtx = 0;
    if (g.backendReady) {
        llama_backend_free();
        g.backendReady = false;
    }
#if defined(__ANDROID__) && defined(M_PURGE)
    // Explicit allocator purge. Dropping the model does not necessarily return the
    // allocator's arenas to the OS; this is the §6.5 "allocator purge" step.
    mallopt(M_PURGE, 0);
#endif
}

std::string emitPiece(JNIEnv * env, const llama_vocab * vocab, llama_token token,
                      jobject sink, jmethodID onTokenBytes) {
    char buffer[256];
    int32_t n = llama_token_to_piece(vocab, token, buffer, sizeof(buffer), 0, false);
    if (n < 0) {
        // Buffer too small: allocate exactly what the token needs.
        std::vector<char> bigger(static_cast<size_t>(-n));
        n = llama_token_to_piece(vocab, token, bigger.data(), static_cast<int32_t>(bigger.size()), 0, false);
        if (n <= 0) return std::string();
        jbyteArray array = env->NewByteArray(n);
        if (array == nullptr) return "oom";
        env->SetByteArrayRegion(array, 0, n, reinterpret_cast<const jbyte *>(bigger.data()));
        env->CallVoidMethod(sink, onTokenBytes, array);
        env->DeleteLocalRef(array);
        return std::string();
    }
    if (n == 0) return std::string();
    jbyteArray array = env->NewByteArray(n);
    if (array == nullptr) return "oom";
    env->SetByteArrayRegion(array, 0, n, reinterpret_cast<const jbyte *>(buffer));
    env->CallVoidMethod(sink, onTokenBytes, array);
    env->DeleteLocalRef(array);
    return std::string();
}

} // namespace

// Turnip spike: strong definition for ggml-vulkan's weak reference. Must stay
// outside the anonymous namespace (external linkage) or the weak bind fails.
extern "C" __attribute__((visibility("default"))) void * ullm_turnip_libvulkan_handle() {
    return g_turnipHandle;
}

// ---- JNI entry points -------------------------------------------------------------------

// Turnip spike: called by Kotlin at app start, before any other native Vulkan use,
// because ggml initialises its Vulkan instance exactly once and the first caller wins.
extern "C" JNIEXPORT jboolean JNICALL
Java_com_universalllm_app_Native_prepareTurnip(JNIEnv * env, jobject /*thiz*/, jstring filesDir) {
    try {
        return ensureTurnip(toStd(env, filesDir)) ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_universalllm_app_Native_version(JNIEnv * env, jobject /*thiz*/) {
    try {
        std::string json = "{\"v\":1,\"llama\":\"";
        json += ullm::jsonEscape(llama_version());
        json += "\",\"system\":\"";
        json += ullm::jsonEscape(llama_print_system_info());
        json += "\"}";
        return toJava(env, json);
    } catch (...) {
        return toJava(env, errorJson("version() failed"));
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_universalllm_app_Native_loadModel(JNIEnv * env, jobject /*thiz*/,
                                           jstring path, jstring configJson) {
    try {
        const std::string modelPath = toStd(env, path);
        if (modelPath.empty()) return toJava(env, errorJson("model path is empty"));

        LoadConfig cfg;
        std::string error;
        if (!parseLoadConfig(toStd(env, configJson), cfg, error)) {
            return toJava(env, errorJson(error));
        }

        std::lock_guard<std::mutex> lock(g.mu);
        freeEngineLocked();
        g.cancel.store(false);

        const Clock::time_point start = Clock::now();

        if (!g.backendReady) {
            ensureTurnipLocked(modelPath);
            llama_backend_init();
            g.backendReady = true;
        }

#if defined(__ANDROID__)
        // Global in llama.cpp; set before the load so the buffer-size lines are captured.
        llama_log_set(cfg.verbose ? androidLogCallback : nullptr, nullptr);
#endif

        llama_model_params modelParams = llama_model_default_params();
        modelParams.n_gpu_layers = -1; // experimental: offload all supported layers; tune later
        modelParams.load_mode = cfg.mlock ? LLAMA_LOAD_MODE_MMAP_MLOCK : LLAMA_LOAD_MODE_MMAP;
        modelParams.check_tensors = false;

        g.model = llama_model_load_from_file(modelPath.c_str(), modelParams);
        if (g.model == nullptr) {
            freeEngineLocked();
            return toJava(env, errorJson("failed to load model: " + modelPath));
        }

        llama_context_params ctxParams = llama_context_default_params();
        ctxParams.n_ctx = static_cast<uint32_t>(cfg.nCtx);
        ctxParams.n_batch = static_cast<uint32_t>(cfg.nBatch);
        ctxParams.n_ubatch = static_cast<uint32_t>(std::min(cfg.nBatch, 512));
        ctxParams.n_seq_max = 1;
        ctxParams.n_threads = cfg.nThreads;
        ctxParams.n_threads_batch = cfg.nThreadsBatch;
        ctxParams.type_k = cfg.kvType;
        ctxParams.type_v = cfg.kvType;
        // EXPERIMENT (Vulkan on Adreno 710 / Vulkan 1.1): the driver returns
        // VK_ERROR_UNKNOWN when compiling the flash-attention compute pipeline, so
        // do not let llama.cpp select the FA path. FA is also required for a
        // quantised V cache, so use F16 KV in this experimental configuration.
        ctxParams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctxParams.type_k = GGML_TYPE_F16;
        ctxParams.type_v = GGML_TYPE_F16;

        bool kvFallback = false;
        g.ctx = llama_init_from_model(g.model, ctxParams);
        if (g.ctx == nullptr && cfg.kvType != GGML_TYPE_F16) {
            // Quantised V-cache requires flash attention; if this CPU backend cannot do it,
            // fall back to f16 KV rather than failing the load (§6.5).
            ctxParams.type_k = GGML_TYPE_F16;
            ctxParams.type_v = GGML_TYPE_F16;
            ctxParams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            g.ctx = llama_init_from_model(g.model, ctxParams);
            kvFallback = g.ctx != nullptr;
        }

        if (g.ctx == nullptr) {
            freeEngineLocked();
            return toJava(env, errorJson("failed to create context (ctx=" + std::to_string(cfg.nCtx) + ")"));
        }

        g.nCtx = static_cast<int>(llama_n_ctx(g.ctx));
        g.nBatch = cfg.nBatch;
        g.cachedTokens.clear();

        llama_set_abort_callback(g.ctx, [](void *) -> bool {
            return g.cancel.load(std::memory_order_relaxed);
        }, nullptr);

        const double loadMs = msSince(start);

        std::string json = "{\"v\":1,\"ok\":true";
        json += ",\"loadMs\":" + ullm::jsonNumber(loadMs);
        json += ",\"ctx\":" + std::to_string(g.nCtx);
        json += ",\"nBatch\":" + std::to_string(g.nBatch);
        json += ",\"nThreads\":" + std::to_string(cfg.nThreads);
        json += ",\"nThreadsBatch\":" + std::to_string(cfg.nThreadsBatch);
        json += ",\"kvFallback\":" + jsonBool(kvFallback);
        json += ",\"mmap\":true";
        json += "}";
        return toJava(env, json);
    } catch (...) {
        std::lock_guard<std::mutex> lock(g.mu);
        freeEngineLocked();
        return toJava(env, errorJson("native loadModel failed"));
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_universalllm_app_Native_generate(JNIEnv * env, jobject /*thiz*/,
                                          jstring messagesJson, jstring paramsJson, jobject sink) {
    try {
        if (sink == nullptr) return toJava(env, errorJson("token sink is null"));

        std::vector<Message> messages;
        GenConfig cfg;
        std::string error;
        if (!parseGenerateRequest(toStd(env, messagesJson), toStd(env, paramsJson),
                                  messages, cfg, error)) {
            return toJava(env, errorJson(error));
        }

        jclass sinkClass = env->GetObjectClass(sink);
        if (sinkClass == nullptr) return toJava(env, errorJson("cannot inspect token sink"));
        jmethodID onTokenBytes = env->GetMethodID(sinkClass, "onTokenBytes", "([B)V");
        env->DeleteLocalRef(sinkClass);
        if (onTokenBytes == nullptr) {
            env->ExceptionClear();
            return toJava(env, errorJson("token sink has no onTokenBytes(byte[])"));
        }

        std::lock_guard<std::mutex> lock(g.mu);
        if (g.ctx == nullptr || g.model == nullptr) {
            return toJava(env, errorJson("no model loaded"));
        }
        g.cancel.store(false);

        const llama_vocab * vocab = llama_model_get_vocab(g.model);

        // ---- prompt, with context trimming -------------------------------------------
        int dropped = 0;
        std::vector<llama_token> promptTokens;
        {
            std::string prompt;
            bool fallback = false;
            if (!applyChatTemplate(g.model, messages, prompt, fallback, error)) {
                return toJava(env, errorJson(error));
            }
            if (!tokenizeText(vocab, prompt, true, promptTokens, error)) {
                return toJava(env, errorJson(error));
            }
            if (static_cast<int>(promptTokens.size()) + cfg.maxTokens > g.nCtx) {
                dropped = trimToFit(messages, static_cast<size_t>(std::max(1, g.nCtx - cfg.maxTokens)),
                                    g.model, vocab, promptTokens);
            }
            if (promptTokens.empty()) return toJava(env, errorJson("prompt tokenised to nothing"));
            if (static_cast<int>(promptTokens.size()) + 1 > g.nCtx) {
                return toJava(env, errorJson("prompt does not fit in the context"));
            }
            cfg.maxTokens = std::min(cfg.maxTokens,
                                     g.nCtx - static_cast<int>(promptTokens.size()));
            if (cfg.maxTokens <= 0) return toJava(env, errorJson("no room left for generation"));
        }

        // ---- KV prefix reuse (§6.5) --------------------------------------------------
        size_t common = 0;
        while (common < g.cachedTokens.size() && common < promptTokens.size() &&
               g.cachedTokens[common] == promptTokens[common]) {
            ++common;
        }
        // Always leave at least one token to decode so logits exist for sampling.
        if (common >= promptTokens.size()) common = promptTokens.size() - 1;

        const size_t reused = common;
        llama_memory_t memory = llama_get_memory(g.ctx);
        if (!llama_memory_seq_rm(memory, 0, static_cast<llama_pos>(common), -1)) {
            // M-RoPE / recurrent models cannot remove a suffix: start over.
            llama_memory_clear(memory, true);
            common = 0;
        }

        int nPast = static_cast<int>(common);
        const Clock::time_point prefillStart = Clock::now();
        bool wasCancelled = false;

        for (size_t i = common; i < promptTokens.size();) {
            if (cancelled(env)) { wasCancelled = true; break; }
            const int chunk = static_cast<int>(std::min<size_t>(
                static_cast<size_t>(g.nBatch), promptTokens.size() - i));
            const bool lastChunk = (i + static_cast<size_t>(chunk) == promptTokens.size());
            const int ret = decodeChunk(g.ctx, promptTokens.data() + i, chunk, nPast, lastChunk);
            if (ret != 0) {
                if (ret == 2 || g.cancel.load()) { wasCancelled = true; break; }
                freeEngineLocked();
                return toJava(env, errorJson("prompt decode failed (" + std::to_string(ret) + ")"));
            }
            nPast += chunk;
            i += static_cast<size_t>(chunk);
        }

        if (wasCancelled) {
            g.cachedTokens = promptTokens;
            std::string json = "{\"v\":1,\"ok\":true,\"cancelled\":true";
            json += ",\"promptTokens\":" + std::to_string(promptTokens.size());
            json += ",\"generatedTokens\":0,\"prefillMs\":0,\"decodeMs\":0,\"tokPerSec\":0";
            json += ",\"kvReused\":" + std::to_string(reused) + "}";
            return toJava(env, json);
        }

        const double prefillMs = msSince(prefillStart);
        g.cachedTokens = promptTokens;

        // ---- sampler chain (§6.5) ----------------------------------------------------
        llama_sampler_chain_params chainParams = llama_sampler_chain_default_params();
        chainParams.no_perf = false;
        llama_sampler * sampler = llama_sampler_chain_init(chainParams);
        if (sampler == nullptr) {
            freeEngineLocked();
            return toJava(env, errorJson("could not create sampler chain"));
        }

        if (cfg.temperature <= 0.0f) {
            llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
        } else {
            if (cfg.repeatLastN > 0 && cfg.repeatPenalty > 0.0f) {
                llama_sampler_chain_add(sampler, llama_sampler_init_penalties(
                    llama_vocab_n_tokens(vocab), cfg.repeatLastN, cfg.repeatPenalty, 0.0f, 0.0f));
            }
            if (cfg.topK > 0) llama_sampler_chain_add(sampler, llama_sampler_init_top_k(cfg.topK));
            if (cfg.topP > 0.0f && cfg.topP < 1.0f) {
                llama_sampler_chain_add(sampler, llama_sampler_init_top_p(cfg.topP, 1));
            }
            if (cfg.minP > 0.0f) llama_sampler_chain_add(sampler, llama_sampler_init_min_p(cfg.minP, 1));
            llama_sampler_chain_add(sampler, llama_sampler_init_temp(cfg.temperature));
            llama_sampler_chain_add(sampler, llama_sampler_init_dist(cfg.seed));
        }

        // ---- decode loop --------------------------------------------------------------
        int generated = 0;
        const Clock::time_point decodeStart = Clock::now();
        double lastSampleMs = 0.0;
        int lastSampleTokens = 0;
        std::vector<double> windowRates;
        bool emitFailed = false;

        for (;;) {
            if (cancelled(env)) { wasCancelled = true; break; }
            if (generated >= cfg.maxTokens) break;

            const llama_token token = llama_sampler_sample(sampler, g.ctx, -1);
            if (token == LLAMA_TOKEN_NULL) break;
            llama_sampler_accept(sampler, token);

            if (!cfg.ignoreEos && llama_vocab_is_eog(vocab, token)) break;

            emitPiece(env, vocab, token, sink, onTokenBytes);
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
                wasCancelled = true;
                emitFailed = true;
                break;
            }

            generated++;
            g.cachedTokens.push_back(token);

            const int ret = decodeChunk(g.ctx, &token, 1, nPast, true);
            if (ret != 0) {
                if (ret == 2 || g.cancel.load()) { wasCancelled = true; break; }
                llama_sampler_free(sampler);
                freeEngineLocked();
                return toJava(env, errorJson("decode failed (" + std::to_string(ret) + ")"));
            }
            nPast++;

            // 5-second throughput windows: sustained tok/s, not a burst figure (§12 M2).
            const double elapsedMs = msSince(decodeStart);
            if (elapsedMs - lastSampleMs >= 5000.0) {
                const double dt = elapsedMs - lastSampleMs;
                if (dt > 0.0) {
                    windowRates.push_back((generated - lastSampleTokens) * 1000.0 / dt);
                }
                lastSampleMs = elapsedMs;
                lastSampleTokens = generated;
            }
        }

        llama_sampler_free(sampler);

        const double decodeMs = msSince(decodeStart);
        const double tokPerSec = decodeMs > 0.0 ? (generated * 1000.0 / decodeMs) : 0.0;

        std::string json = "{\"v\":1,\"ok\":true";
        json += ",\"cancelled\":" + jsonBool(wasCancelled);
        json += ",\"sinkError\":" + jsonBool(emitFailed);
        json += ",\"promptTokens\":" + std::to_string(promptTokens.size());
        json += ",\"generatedTokens\":" + std::to_string(generated);
        json += ",\"prefillMs\":" + ullm::jsonNumber(prefillMs);
        json += ",\"decodeMs\":" + ullm::jsonNumber(decodeMs);
        json += ",\"tokPerSec\":" + ullm::jsonNumber(tokPerSec);
        json += ",\"kvReused\":" + std::to_string(reused);
        json += ",\"turnsDropped\":" + std::to_string(dropped);
        const double finalMs = msSince(decodeStart);
        if (generated > lastSampleTokens && finalMs - lastSampleMs > 0.0) {
            windowRates.push_back((generated - lastSampleTokens) * 1000.0 / (finalMs - lastSampleMs));
        }
        json += ",\"windowTokPerSec\":[";
        for (size_t i = 0; i < windowRates.size(); ++i) {
            if (i > 0) json += ",";
            json += ullm::jsonNumber(windowRates[i]);
        }
        json += "]}";
        return toJava(env, json);
    } catch (const std::exception & e) {
        __android_log_print(ANDROID_LOG_ERROR, "ULLM-native", "generate exception: %s", e.what());
        return toJava(env, errorJson("native generate failed"));
    } catch (...) {
        return toJava(env, errorJson("native generate failed"));
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_universalllm_app_Native_cancel(JNIEnv * /*env*/, jobject /*thiz*/) {
    // Deliberately lock-free: generate() holds the mutex for its whole duration.
    g.cancel.store(true, std::memory_order_relaxed);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_universalllm_app_Native_eject(JNIEnv * env, jobject /*thiz*/) {
    try {
        const Clock::time_point start = Clock::now();
        std::lock_guard<std::mutex> lock(g.mu);

        const bool wasLoaded = (g.ctx != nullptr) || (g.model != nullptr);
        g.cancel.store(true);
        freeEngineLocked();

        const double ms = msSince(start);
        std::string json = "{\"v\":1,\"ok\":true";
        json += ",\"wasLoaded\":" + jsonBool(wasLoaded);
        json += ",\"ms\":" + ullm::jsonNumber(ms);
        json += "}";
        return toJava(env, json);
    } catch (...) {
        return toJava(env, errorJson("native eject failed"));
    }
}

// Best-effort eviction of a model file's clean page-cache pages.
//
// After eject() the weights are unmapped, but the kernel may still hold hundreds of MB of
// clean cache from reading them. POSIX_FADV_DONTNEED lets us hand that back immediately
// instead of waiting for memory pressure. Never throws; returns false when it cannot help.
extern "C" JNIEXPORT jboolean JNICALL
Java_com_universalllm_app_Native_dropFileCache(JNIEnv * env, jobject /*thiz*/, jstring path) {
    try {
        const std::string file = toStd(env, path);
        if (file.empty()) return JNI_FALSE;

        const int fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return JNI_FALSE;

        struct stat st {};
        bool ok = false;
        if (::fstat(fd, &st) == 0 && st.st_size > 0) {
            ok = ::posix_fadvise(fd, 0, st.st_size, POSIX_FADV_DONTNEED) == 0;
        }
        ::close(fd);
        return ok ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

// RAM bandwidth: `memcpy` over a 256 MB buffer, best of N rounds (BUILD_SPEC §6.3).
//
// This is native, not Kotlin, on purpose: a 256 MB ByteArray pair does not fit ART's 384 MB
// heap on this device, and the failure would be an OutOfMemoryError instead of a measurement.
extern "C" JNIEXPORT jstring JNICALL
Java_com_universalllm_app_Native_benchRamBandwidth(JNIEnv * env, jobject /*thiz*/,
                                                   jint bytes, jint rounds) {
    try {
        int size = bytes;
        if (size < (1 << 20)) size = 1 << 20;
        if (size > (512 << 20)) size = 512 << 20;

        int count = rounds;
        if (count < 1) count = 1;
        if (count > 10) count = 10;

        auto * source = static_cast<char *>(::malloc(static_cast<size_t>(size)));
        auto * destination = static_cast<char *>(::malloc(static_cast<size_t>(size)));
        if (source == nullptr || destination == nullptr) {
            ::free(source);
            ::free(destination);
            return toJava(env, errorJson("cannot allocate RAM benchmark buffers"));
        }
        std::memset(source, 1, static_cast<size_t>(size));
        std::memset(destination, 0, static_cast<size_t>(size));

        double best = 0.0;
        std::uint64_t checksum = 0;
        for (int i = 0; i < count; ++i) {
            const Clock::time_point start = Clock::now();
            std::memcpy(destination, source, static_cast<size_t>(size));
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();

            // The copy must be *read* or -O3 deletes it: destination is otherwise only freed, and
            // a dead memcpy turns this benchmark into the cost of two clock calls (measured
            // 1.0e10 "MB/s" on the test phone before this line existed).
            checksum = checksum * 31u + static_cast<unsigned char>(destination[size / 2]);

            if (seconds > 0.0) {
                // Counted twice: the copy reads and writes.
                const double mbps = (static_cast<double>(size) * 2.0 / seconds) / 1e6;
                if (mbps > best) best = mbps;
            }
        }

        ::free(source);
        ::free(destination);

        std::string json = "{\"v\":1,\"ok\":true";
        json += ",\"mbps\":" + ullm::jsonNumber(best);
        json += ",\"bytes\":" + std::to_string(size);
        json += ",\"rounds\":" + std::to_string(count);
        json += ",\"checksum\":" + std::to_string(checksum);
        json += "}";
        return toJava(env, json);
    } catch (...) {
        return toJava(env, errorJson("benchRamBandwidth failed"));
    }
}

// Sequential and random read throughput of a real file (BUILD_SPEC §6.3 "flash bandwidth").
// Tries O_DIRECT first; if the filesystem refuses it (some FUSE paths do), falls back to a
// buffered read after POSIX_FADV_DONTNEED so the numbers are not measuring page cache.
// Returns {"v":1,"ok":true,"direct":bool,"seqMBps":..,"randMBps":..,"bytesRead":..}.
extern "C" JNIEXPORT jstring JNICALL
Java_com_universalllm_app_Native_benchFileRead(JNIEnv * env, jobject /*thiz*/,
                                               jstring path, jlong totalBytes,
                                               jint blockSize, jint randomPercent) {
    try {
        const std::string file = toStd(env, path);
        if (file.empty()) return toJava(env, errorJson("benchmark path is empty"));

        jlong want = totalBytes;
        if (want < (1LL << 20)) want = 1LL << 20;
        if (want > (512LL << 20)) want = 512LL << 20;

        int block = blockSize;
        if (block < 4096) block = 4096;
        if (block > (4 << 20)) block = 4 << 20;
        block -= block % 4096;
        if (block <= 0) block = 4096;

        int randomised = randomPercent;
        if (randomised < 0) randomised = 0;
        if (randomised > 100) randomised = 100;

        int fd = ::open(file.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        bool direct = fd >= 0;
        if (fd < 0) fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return toJava(env, errorJson("cannot open " + file));

        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            return toJava(env, errorJson("cannot stat " + file));
        }

        const jlong fileSize = static_cast<jlong>(st.st_size);
        const jlong usable = std::min<jlong>(want, fileSize - (fileSize % block));
        if (usable < block) {
            ::close(fd);
            return toJava(env, errorJson("file too small to benchmark"));
        }

        // Aligned buffer for O_DIRECT; aligned attributes are not available pre-C++17 here.
        void * raw = nullptr;
        if (::posix_memalign(&raw, static_cast<size_t>(block), static_cast<size_t>(block)) != 0 || raw == nullptr) {
            ::close(fd);
            return toJava(env, errorJson("cannot allocate benchmark buffer"));
        }
        auto * buffer = static_cast<char *>(raw);

        // ---- sequential (best of two, cache evicted before each) ----
        // Two passes because the first can overlap with writeback of a freshly generated
        // scratch file; the eviction keeps neither pass reading from page cache.
        jlong readSeq = 0;
        double seqSec = 0.0;
        for (int pass = 0; pass < 2; ++pass) {
            ::posix_fadvise(fd, 0, static_cast<off_t>(usable), POSIX_FADV_DONTNEED);
            ::lseek(fd, 0, SEEK_SET);
            jlong thisPass = 0;
            const Clock::time_point seqStart = Clock::now();
            while (thisPass + block <= usable) {
                const ssize_t n = ::read(fd, buffer, static_cast<size_t>(block));
                if (n <= 0) break;
                thisPass += n;
            }
            const double seconds = std::chrono::duration<double>(Clock::now() - seqStart).count();
            if (thisPass > 0 && (readSeq == 0 || (seconds > 0.0 && seconds < seqSec))) {
                readSeq = thisPass;
                seqSec = seconds;
            }
        }

        // ---- random (same number of bytes, random block order) ----
        // Equal read volume is what makes this comparable to the sequential figure: reading only
        // a fraction of the range made "random" look faster than sequential on the test phone.
        ::posix_fadvise(fd, 0, static_cast<off_t>(usable), POSIX_FADV_DONTNEED);
        const jlong blocks = usable / block;
        const jlong targetBlocks = std::max<jlong>(1, blocks * randomised / 100);
        jlong readRand = 0;
        const Clock::time_point randStart = Clock::now();
        {
            uint64_t state = 0x9E3779B97F4A7C15ull;
            for (jlong i = 0; i < targetBlocks; ++i) {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                const jlong b = static_cast<jlong>(state % static_cast<uint64_t>(blocks));
                const ssize_t n = ::pread(fd, buffer, static_cast<size_t>(block),
                                          static_cast<off_t>(b * block));
                if (n <= 0) break;
                readRand += n;
            }
        }
        const double randSec = std::chrono::duration<double>(Clock::now() - randStart).count();

        ::free(raw);
        ::close(fd);

        const double seqMBps = seqSec > 0.0 ? (static_cast<double>(readSeq) / seqSec) / 1e6 : 0.0;
        const double randMBps = randSec > 0.0 ? (static_cast<double>(readRand) / randSec) / 1e6 : 0.0;

        std::string json = "{\"v\":1,\"ok\":true";
        json += ",\"direct\":";
        json += direct ? "true" : "false";
        json += ",\"seqMBps\":" + ullm::jsonNumber(seqMBps);
        json += ",\"randMBps\":" + ullm::jsonNumber(randMBps);
        json += ",\"bytesRead\":" + std::to_string(readSeq);
        json += ",\"randomBytesRead\":" + std::to_string(readRand);
        json += ",\"blockSize\":" + std::to_string(block);
        json += "}";
        return toJava(env, json);
    } catch (...) {
        return toJava(env, errorJson("benchFileRead failed"));
    }
}

// ---- Turnip spike probe ---------------------------------------------------------------
// Loads libvulkan through libadrenotools with a custom driver (customDriverName inside
// filesDir), enumerates the device, and tries to create a compute pipeline from the SPIR-V
// at spvPath. This isolates "does the bundled Turnip compile the quantised shader" from any
// ggml integration. Debug/experiment only; not part of the production contract.
extern "C" JNIEXPORT jstring JNICALL
Java_com_universalllm_app_Native_probeTurnip(JNIEnv * env, jobject /*thiz*/,
                                             jstring nativeLibDir, jstring filesDir,
                                             jstring driverName, jstring spvPath) {
    try {
        const std::string libDir = toStd(env, nativeLibDir);
        const std::string files = toStd(env, filesDir);
        const std::string drv = toStd(env, driverName);
        const std::string spv = toStd(env, spvPath);
        if (libDir.empty() || files.empty() || drv.empty()) {
            return toJava(env, errorJson("probeTurnip: empty dir/driver argument"));
        }

        void * handle = adrenotools_open_libvulkan(RTLD_NOW, ADRENOTOOLS_DRIVER_CUSTOM,
                                                   nullptr, libDir.c_str(), files.c_str(),
                                                   drv.c_str(), nullptr, nullptr);
        if (handle == nullptr) {
            return toJava(env, errorJson("adrenotools_open_libvulkan returned null (dlerror: " +
                                         std::string(dlerror() ? dlerror() : "?") + ")"));
        }
        if (g_turnipHandle == nullptr) g_turnipHandle = handle;
        auto sym = [&](const char * name) -> void * { return dlsym(handle, name); };
        auto pCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(sym("vkCreateInstance"));
        auto pEnumerateInstanceVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(sym("vkEnumerateInstanceVersion"));
        auto pEnumeratePhysicalDevices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(sym("vkEnumeratePhysicalDevices"));
        auto pGetPhysicalDeviceProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(sym("vkGetPhysicalDeviceProperties2"));
        auto pGetPhysicalDeviceFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(sym("vkGetPhysicalDeviceFeatures2"));
        auto pEnumerateDeviceExtensionProperties = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(sym("vkEnumerateDeviceExtensionProperties"));
        auto pGetPhysicalDeviceQueueFamilyProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(sym("vkGetPhysicalDeviceQueueFamilyProperties"));
        auto pCreateDevice = reinterpret_cast<PFN_vkCreateDevice>(sym("vkCreateDevice"));
        auto pCreateShaderModule = reinterpret_cast<PFN_vkCreateShaderModule>(sym("vkCreateShaderModule"));
        auto pCreatePipelineLayout = reinterpret_cast<PFN_vkCreatePipelineLayout>(sym("vkCreatePipelineLayout"));
        auto pCreateComputePipeline = reinterpret_cast<PFN_vkCreateComputePipelines>(sym("vkCreateComputePipelines"));
        if (!pCreateInstance || !pEnumeratePhysicalDevices || !pGetPhysicalDeviceProperties2 ||
            !pCreateDevice || !pCreateShaderModule || !pCreatePipelineLayout || !pCreateComputePipeline) {
            return toJava(env, errorJson("probeTurnip: missing Vulkan symbols on adrenotools handle"));
        }

        uint32_t loaderApi = 0;
        if (pEnumerateInstanceVersion) pEnumerateInstanceVersion(&loaderApi);

        VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        appInfo.pApplicationName = "kompactlm-turnip-probe";
        appInfo.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo instInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        instInfo.pApplicationInfo = &appInfo;
        VkInstance instance = VK_NULL_HANDLE;
        VkResult res = pCreateInstance(&instInfo, nullptr, &instance);
        if (res != VK_SUCCESS) {
            return toJava(env, errorJson("vkCreateInstance(1.3) failed: " + std::to_string(res)));
        }

        uint32_t devCount = 0;
        pEnumeratePhysicalDevices(instance, &devCount, nullptr);
        std::vector<VkPhysicalDevice> devices(devCount);
        if (devCount) pEnumeratePhysicalDevices(instance, &devCount, devices.data());
        if (devices.empty()) {
            return toJava(env, errorJson("probeTurnip: no physical devices"));
        }
        VkPhysicalDevice dev = devices[0];

        VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        VkPhysicalDeviceDriverProperties driverProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        props2.pNext = &driverProps;
        pGetPhysicalDeviceProperties2(dev, &props2);

        // Device extensions actually advertised.
        uint32_t extCount = 0;
        pEnumerateDeviceExtensionProperties(dev, nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> exts(extCount);
        if (extCount) pEnumerateDeviceExtensionProperties(dev, nullptr, &extCount, exts.data());
        auto hasExt = [&](const char * name) {
            for (const auto & e : exts) if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };
        const char * wanted[] = {VK_KHR_8BIT_STORAGE_EXTENSION_NAME, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME,
                                 VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME, VK_KHR_16BIT_STORAGE_EXTENSION_NAME};
        std::vector<const char *> enabled;
        for (const char * w : wanted) if (hasExt(w)) enabled.push_back(w);

        // Feature support for the chained structs.
        VkPhysicalDevice16BitStorageFeatures f16s{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        VkPhysicalDeviceShaderFloat16Int8Features ff16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDevice8BitStorageFeatures f8s{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
        VkPhysicalDeviceBufferDeviceAddressFeaturesKHR fbda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 feats2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        if (hasExt(VK_KHR_16BIT_STORAGE_EXTENSION_NAME)) { f16s.pNext = &ff16; feats2.pNext = &f16s; }
        if (hasExt(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)) { ff16.pNext = &f8s; if (!feats2.pNext) feats2.pNext = &ff16; }
        if (hasExt(VK_KHR_8BIT_STORAGE_EXTENSION_NAME)) { f8s.pNext = &fbda; if (!feats2.pNext) feats2.pNext = &f8s; }
        if (hasExt(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)) { if (!feats2.pNext) feats2.pNext = &fbda; }
        if (pGetPhysicalDeviceFeatures2) pGetPhysicalDeviceFeatures2(dev, &feats2);

        VkPhysicalDeviceFeatures wantedFeatures = feats2.features;  // core 1.0 bits as queried
        VkPhysicalDeviceFeatures2 createFeats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        createFeats.features = wantedFeatures;
        VkPhysicalDevice16BitStorageFeatures c16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        c16.storageBuffer16BitAccess = f16s.storageBuffer16BitAccess;
        VkPhysicalDeviceShaderFloat16Int8Features cf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        cf.shaderFloat16 = ff16.shaderFloat16;
        cf.shaderInt8 = ff16.shaderInt8;
        VkPhysicalDevice8BitStorageFeatures c8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
        c8.storageBuffer8BitAccess = f8s.storageBuffer8BitAccess;
        VkPhysicalDeviceBufferDeviceAddressFeaturesKHR cb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_KHR};
        cb.bufferDeviceAddress = fbda.bufferDeviceAddress;
        createFeats.pNext = &c16;
        c16.pNext = &cf;
        cf.pNext = &c8;
        c8.pNext = &cb;

        uint32_t qfCount = 0;
        pGetPhysicalDeviceQueueFamilyProperties(dev, &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCount);
        if (qfCount) pGetPhysicalDeviceQueueFamilyProperties(dev, &qfCount, qfs.data());
        uint32_t queueFamily = 0;
        for (uint32_t i = 0; i < qfCount; i++) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { queueFamily = i; break; }
        }
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qInfo.queueFamilyIndex = queueFamily;
        qInfo.queueCount = 1;
        qInfo.pQueuePriorities = &prio;
        VkDeviceCreateInfo devInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        devInfo.queueCreateInfoCount = 1;
        devInfo.pQueueCreateInfos = &qInfo;
        devInfo.enabledExtensionCount = static_cast<uint32_t>(enabled.size());
        devInfo.ppEnabledExtensionNames = enabled.empty() ? nullptr : enabled.data();
        devInfo.pNext = &createFeats;
        VkDevice device = VK_NULL_HANDLE;
        res = pCreateDevice(dev, &devInfo, nullptr, &device);
        std::string createDeviceStr = std::to_string(res);

        std::string spvRead = "skipped";
        std::string pipelineStr = "skipped (no device)";
        if (res == VK_SUCCESS && !spv.empty()) {
            std::ifstream in(spv, std::ios::binary | std::ios::ate);
            if (!in) {
                spvRead = "cannot open";
            } else {
                spvRead = "open";
                const std::streamoff size = in.tellg();
                in.seekg(0);
                std::vector<uint32_t> words(static_cast<size_t>(size) / 4);
                in.read(reinterpret_cast<char *>(words.data()), static_cast<std::streamsize>(words.size() * 4));
                auto pDestroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(sym("vkDestroyDevice"));
                auto pDestroyShaderModule = reinterpret_cast<PFN_vkDestroyShaderModule>(sym("vkDestroyShaderModule"));
                auto pDestroyPipelineLayout = reinterpret_cast<PFN_vkDestroyPipelineLayout>(sym("vkDestroyPipelineLayout"));
                auto pDestroyPipeline = reinterpret_cast<PFN_vkDestroyPipeline>(sym("vkDestroyPipeline"));
                auto pGetDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(sym("vkGetDeviceProcAddr"));
                if (pGetDeviceProcAddr) {
                    pCreateShaderModule = reinterpret_cast<PFN_vkCreateShaderModule>(pGetDeviceProcAddr(device, "vkCreateShaderModule"));
                    pCreatePipelineLayout = reinterpret_cast<PFN_vkCreatePipelineLayout>(pGetDeviceProcAddr(device, "vkCreatePipelineLayout"));
                    pCreateComputePipeline = reinterpret_cast<PFN_vkCreateComputePipelines>(pGetDeviceProcAddr(device, "vkCreateComputePipelines"));
                    pDestroyShaderModule = reinterpret_cast<PFN_vkDestroyShaderModule>(pGetDeviceProcAddr(device, "vkDestroyShaderModule"));
                    pDestroyPipelineLayout = reinterpret_cast<PFN_vkDestroyPipelineLayout>(pGetDeviceProcAddr(device, "vkDestroyPipelineLayout"));
                    pDestroyPipeline = reinterpret_cast<PFN_vkDestroyPipeline>(pGetDeviceProcAddr(device, "vkDestroyPipeline"));
                    pDestroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(pGetDeviceProcAddr(device, "vkDestroyDevice"));
                }
                VkShaderModuleCreateInfo smInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
                smInfo.codeSize = words.size() * 4;
                smInfo.pCode = words.data();
                VkShaderModule module = VK_NULL_HANDLE;
                (void)pCreateShaderModule(device, &smInfo, nullptr, &module);
                VkPipelineLayoutCreateInfo plInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
                VkPipelineLayout layout = VK_NULL_HANDLE;
                (void)pCreatePipelineLayout(device, &plInfo, nullptr, &layout);
                VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
                stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                stage.module = module;
                stage.pName = "main";
                VkComputePipelineCreateInfo cpInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                cpInfo.stage = stage;
                cpInfo.layout = layout;
                VkPipeline pipeline = VK_NULL_HANDLE;
                VkResult pres = pCreateComputePipeline(device, VK_NULL_HANDLE, 1, &cpInfo, nullptr, &pipeline);
                pipelineStr = std::to_string(pres) + (pres == VK_SUCCESS ? " (OK)" : " (FAILED)");
                if (pipeline && pDestroyPipeline) pDestroyPipeline(device, pipeline, nullptr);
                if (layout && pDestroyPipelineLayout) pDestroyPipelineLayout(device, layout, nullptr);
                if (module && pDestroyShaderModule) pDestroyShaderModule(device, module, nullptr);
                if (pDestroyDevice) pDestroyDevice(device, nullptr);
            }
        }

        const VkPhysicalDeviceProperties & props = props2.properties;
        std::string json = "{\"v\":1,\"ok\":true";
        json += ",\"loaderApi\":" + std::to_string(loaderApi);
        json += ",\"device\":\"" + ullm::jsonEscape(props.deviceName) + "\"";
        json += ",\"apiVersion\":" + std::to_string(props.apiVersion);
        json += ",\"driverName\":\"" + ullm::jsonEscape(driverProps.driverName ? driverProps.driverName : "") + "\"";
        json += ",\"driverInfo\":\"" + ullm::jsonEscape(driverProps.driverInfo ? driverProps.driverInfo : "") + "\"";
        json += ",\"driverVersion\":" + std::to_string(props.driverVersion);
        json += ",\"conformanceVersion\":\"" + std::to_string(driverProps.conformanceVersion.major) + "." +
                std::to_string(driverProps.conformanceVersion.minor) + "." +
                std::to_string(driverProps.conformanceVersion.patch) + "\"";
        json += ",\"extensions\":" + std::to_string(extCount);
        json += ",\"feat16\":" + std::to_string(f16s.storageBuffer16BitAccess);
        json += ",\"featFloat16\":" + std::to_string(ff16.shaderFloat16);
        json += ",\"featInt8\":" + std::to_string(ff16.shaderInt8);
        json += ",\"feat8bit\":" + std::to_string(f8s.storageBuffer8BitAccess);
        json += ",\"featBda\":" + std::to_string(fbda.bufferDeviceAddress);
        json += ",\"createDevice\":" + createDeviceStr;
        json += ",\"spv\":\"" + spvRead + "\"";
        json += ",\"pipeline\":\"" + pipelineStr + "\"}";
        return toJava(env, json);
    } catch (...) {
        return toJava(env, errorJson("probeTurnip failed"));
    }
}
