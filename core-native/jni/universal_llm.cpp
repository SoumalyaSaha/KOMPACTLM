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
#include <mutex>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#include <malloc.h>
#endif
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "json.h"
#include "llama.h"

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

// ---- JNI entry points -------------------------------------------------------------------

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
            llama_backend_init();
            g.backendReady = true;
        }

        llama_model_params modelParams = llama_model_default_params();
        modelParams.n_gpu_layers = 0;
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
        ctxParams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;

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
