// Minimal JSON reader/writer for the JNI boundary (BUILD_SPEC §7).
//
// Why hand-rolled: the engine must not gain a third-party dependency, and the payloads are
// small and fully under our control (Kotlin builds the request, native builds the reply).
// This parser is strict about structure but tolerant about whitespace, and it never throws.
//
// This is data-plane code: it only ever sees strings produced by our own Kotlin wrapper or by
// the caller of the public Engine API. It must still be robust, because a malformed payload
// must produce an error reply, not a crash across JNI.

#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace ullm {

struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    std::vector<Json> array;
    std::vector<std::pair<std::string, Json>> object;

    bool isNull() const { return type == Type::Null; }
    bool isObject() const { return type == Type::Object; }
    bool isArray() const { return type == Type::Array; }

    const Json * get(const char * key) const {
        if (type != Type::Object) return nullptr;
        for (const auto & kv : object) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    std::string str(const std::string & fallback = std::string()) const {
        return type == Type::String ? string : fallback;
    }

    double num(double fallback = 0.0) const {
        return type == Type::Number ? number : fallback;
    }

    int integer(int fallback = 0) const {
        if (type != Type::Number) return fallback;
        return static_cast<int>(number);
    }

    bool booleanOr(bool fallback) const {
        return type == Type::Bool ? boolean : fallback;
    }

    size_t size() const { return type == Type::Array ? array.size() : 0; }
};

namespace detail {

class Parser {
public:
    Parser(const char * data, size_t size) : p(data), end(data + size) {}

    bool parse(Json & out, std::string & err) {
        skipWs();
        if (!parseValue(out, err)) return false;
        skipWs();
        if (p != end) {
            err = "trailing data after JSON value";
            return false;
        }
        return true;
    }

private:
    const char * p;
    const char * end;
    int depth = 0;

    void skipWs() {
        while (p < end) {
            const char c = *p;
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++p;
            } else {
                break;
            }
        }
    }

    bool consume(char c) {
        if (p < end && *p == c) { ++p; return true; }
        return false;
    }

    bool parseValue(Json & out, std::string & err) {
        if (++depth > 64) { err = "JSON nested too deeply"; return false; }
        skipWs();
        if (p >= end) { err = "unexpected end of JSON"; return false; }

        bool ok = false;
        const char c = *p;
        if (c == '{') {
            ok = parseObject(out, err);
        } else if (c == '[') {
            ok = parseArray(out, err);
        } else if (c == '"') {
            out.type = Json::Type::String;
            ok = parseString(out.string, err);
        } else if (c == 't' || c == 'f') {
            ok = parseBool(out, err);
        } else if (c == 'n') {
            ok = parseNull(out, err);
        } else {
            ok = parseNumber(out, err);
        }
        --depth;
        return ok;
    }

    bool parseObject(Json & out, std::string & err) {
        out.type = Json::Type::Object;
        ++p; // '{'
        skipWs();
        if (consume('}')) return true;
        for (;;) {
            skipWs();
            std::string key;
            if (!parseString(key, err)) return false;
            skipWs();
            if (!consume(':')) { err = "expected ':' in object"; return false; }
            Json value;
            if (!parseValue(value, err)) return false;
            out.object.emplace_back(std::move(key), std::move(value));
            skipWs();
            if (consume(',')) continue;
            if (consume('}')) return true;
            err = "expected ',' or '}' in object";
            return false;
        }
    }

    bool parseArray(Json & out, std::string & err) {
        out.type = Json::Type::Array;
        ++p; // '['
        skipWs();
        if (consume(']')) return true;
        for (;;) {
            Json value;
            if (!parseValue(value, err)) return false;
            out.array.push_back(std::move(value));
            skipWs();
            if (consume(',')) continue;
            if (consume(']')) return true;
            err = "expected ',' or ']' in array";
            return false;
        }
    }

    bool parseString(std::string & out, std::string & err) {
        if (!consume('"')) { err = "expected string"; return false; }
        out.clear();
        while (p < end) {
            const unsigned char c = static_cast<unsigned char>(*p++);
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) { err = "unterminated escape"; return false; }
                const char e = *p++;
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parseHex4(cp, err)) return false;
                        // Surrogate pair.
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (p + 1 < end && p[0] == '\\' && p[1] == 'u') {
                                p += 2;
                                uint32_t lo = 0;
                                if (!parseHex4(lo, err)) return false;
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                } else {
                                    cp = 0xFFFD;
                                }
                            } else {
                                cp = 0xFFFD;
                            }
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            cp = 0xFFFD;
                        }
                        appendUtf8(out, cp);
                        break;
                    }
                    default:
                        err = "invalid escape sequence";
                        return false;
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parseHex4(uint32_t & out, std::string & err) {
        if (end - p < 4) { err = "truncated \\u escape"; return false; }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p++;
            int d;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
            else { err = "bad hex digit in \\u escape"; return false; }
            v = (v << 4) | static_cast<uint32_t>(d);
        }
        out = v;
        return true;
    }

    static void appendUtf8(std::string & out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parseBool(Json & out, std::string & err) {
        if (end - p >= 4 && std::string(p, p + 4) == "true") {
            p += 4; out.type = Json::Type::Bool; out.boolean = true; return true;
        }
        if (end - p >= 5 && std::string(p, p + 5) == "false") {
            p += 5; out.type = Json::Type::Bool; out.boolean = false; return true;
        }
        err = "invalid literal";
        return false;
    }

    bool parseNull(Json & out, std::string & err) {
        if (end - p >= 4 && std::string(p, p + 4) == "null") {
            p += 4; out.type = Json::Type::Null; return true;
        }
        err = "invalid literal";
        return false;
    }

    bool parseNumber(Json & out, std::string & err) {
        const char * start = p;
        if (p < end && (*p == '-' || *p == '+')) ++p;
        bool digits = false;
        while (p < end && *p >= '0' && *p <= '9') { ++p; digits = true; }
        if (p < end && *p == '.') {
            ++p;
            while (p < end && *p >= '0' && *p <= '9') { ++p; digits = true; }
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            ++p;
            if (p < end && (*p == '-' || *p == '+')) ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        if (!digits) { err = "invalid number"; return false; }
        const std::string text(start, p);
        out.type = Json::Type::Number;
        out.number = std::strtod(text.c_str(), nullptr);
        return true;
    }
};

} // namespace detail

inline bool jsonParse(const std::string & text, Json & out, std::string & err) {
    detail::Parser parser(text.data(), text.size());
    return parser.parse(out, err);
}

inline std::string jsonEscape(const std::string & value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (unsigned char c : value) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    static const char * hex = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(hex[(c >> 4) & 0x0F]);
                    out.push_back(hex[c & 0x0F]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

inline std::string jsonString(const std::string & value) {
    return "\"" + jsonEscape(value) + "\"";
}

inline std::string jsonNumber(double value) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", value);
    return std::string(buf);
}

} // namespace ullm
