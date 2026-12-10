// Thin JNI wrapper around llama.cpp (Route B, BUILD_SPEC §1/§7).
//
// M1 scope: library load + version/system info only.
// Rules that apply to every function added here:
//   * validate arguments before touching llama.cpp (a C++ abort cannot be
//     caught across JNI),
//   * never let an exception/abort escape,
//   * return JSON with a "v": 1 field where the call has a payload.

#include <jni.h>

#include <string>

#include "llama.h"

namespace {

std::string jsonEscape(const char * s) {
    std::string out;
    if (s == nullptr) {
        return out;
    }
    for (const char * p = s; *p != '\0'; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    static const char * hex = "0123456789abcdef";
                    out += "\\u00";
                    out += hex[(c >> 4) & 0x0F];
                    out += hex[c & 0x0F];
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

jstring toJString(JNIEnv * env, const std::string & s) {
    return env->NewStringUTF(s.c_str());
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_universalllm_app_Native_version(JNIEnv * env, jobject /*thiz*/) {
    std::string json = "{\"v\":1,\"llama\":\"";
    json += jsonEscape(llama_version());
    json += "\",\"system\":\"";
    json += jsonEscape(llama_print_system_info());
    json += "\"}";
    return toJString(env, json);
}
