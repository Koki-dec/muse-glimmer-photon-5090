#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>

inline std::wstring win_path_to_wide(const std::string& path) {
    if (path.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, nullptr, 0);
    UINT cp = CP_UTF8;
    DWORD flags = MB_ERR_INVALID_CHARS;
    if (n <= 0) {
        cp = CP_ACP;
        flags = 0;
        n = MultiByteToWideChar(cp, flags, path.c_str(), -1, nullptr, 0);
    }
    if (n <= 0) return L"";
    std::wstring w(n - 1, L'\0');
    MultiByteToWideChar(cp, flags, path.c_str(), -1, &w[0], n);
    return w;
}

inline FILE* win_fopen_rb(const std::string& path) {
    std::wstring wp = win_path_to_wide(path);
    if (!wp.empty()) {
        FILE* fp = _wfopen(wp.c_str(), L"rb");
        if (fp) return fp;
    }
    return fopen(path.c_str(), "rb");
}

struct STTensorInfo {
    std::string shard;
    std::string dtype; // "U8", "BF16", "F32", "F8_E4M3", "F16"
    std::vector<int64_t> shape;
    uint64_t data_offset = 0; // relative to shard base after header
    uint64_t nbytes = 0;
};

struct MappedFile {
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap = nullptr;
    const uint8_t* ptr = nullptr;
    uint64_t size = 0;

    bool open(const std::string& path) {
        std::wstring wp = win_path_to_wide(path);
        if (!wp.empty()) {
            hFile = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        }
        if (hFile == INVALID_HANDLE_VALUE) {
            hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        }
        if (hFile == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER li;
        if (!GetFileSizeEx(hFile, &li)) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; return false; }
        size = (uint64_t)li.QuadPart;
        hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; return false; }
        ptr = (const uint8_t*)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        if (!ptr) { CloseHandle(hMap); hMap = nullptr; CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; return false; }
        return true;
    }

    void close() {
        if (ptr) { UnmapViewOfFile(ptr); ptr = nullptr; }
        if (hMap) { CloseHandle(hMap); hMap = nullptr; }
        if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
        size = 0;
    }
    ~MappedFile() { close(); }
};

// Minimal JSON tokenizer for safetensors header (zero external deps!)
namespace st_json {
inline void skip_ws(const char* s, size_t& i, size_t n) {
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}
inline std::string parse_str(const char* s, size_t& i, size_t n) {
    skip_ws(s, i, n);
    if (i >= n || s[i] != '"') return "";
    ++i;
    std::string out;
    while (i < n && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < n) { ++i; out.push_back(s[i++]); }
        else out.push_back(s[i++]);
    }
    if (i < n) ++i;
    return out;
}
inline int64_t parse_int(const char* s, size_t& i, size_t n) {
    skip_ws(s, i, n);
    int64_t sign = 1;
    if (i < n && s[i] == '-') { sign = -1; ++i; }
    int64_t v = 0;
    while (i < n && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i++] - '0'); }
    return v * sign;
}
inline void skip_val(const char* s, size_t& i, size_t n) {
    skip_ws(s, i, n);
    if (i >= n) return;
    if (s[i] == '"') { parse_str(s, i, n); return; }
    if (s[i] == '{') {
        int d = 1; ++i;
        while (i < n && d > 0) {
            if (s[i] == '"') parse_str(s, i, n);
            else if (s[i] == '{') { ++d; ++i; }
            else if (s[i] == '}') { --d; ++i; }
            else ++i;
        }
        return;
    }
    if (s[i] == '[') {
        int d = 1; ++i;
        while (i < n && d > 0) {
            if (s[i] == '"') parse_str(s, i, n);
            else if (s[i] == '[') { ++d; ++i; }
            else if (s[i] == ']') { --d; ++i; }
            else ++i;
        }
        return;
    }
    while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
}
} // namespace st_json

class SafetensorsDir {
public:
    std::string dir;
    std::unordered_map<std::string, STTensorInfo> tensors;
    std::unordered_map<std::string, MappedFile*> shards;
    std::unordered_map<std::string, uint64_t> data_base;

    ~SafetensorsDir() {
        for (auto& kv : shards) delete kv.second;
    }

    bool open_dir(const std::string& d, const std::vector<std::string>& shard_files) {
        dir = d;
        for (const auto& sf : shard_files) {
            std::string path = d + "\\" + sf;
            auto* mf = new MappedFile();
            if (!mf->open(path)) {
                fprintf(stderr, "Failed to mmap %s\n", path.c_str());
                delete mf;
                return false;
            }
            if (mf->size < 8) { delete mf; return false; }
            uint64_t hlen = 0;
            memcpy(&hlen, mf->ptr, 8);
            if (hlen > mf->size - 8) {
                fprintf(stderr, "Invalid safetensors header length in %s\n", path.c_str());
                delete mf;
                return false;
            }
            const char* hs = (const char*)(mf->ptr + 8);
            uint64_t base = 8 + hlen;
            shards[sf] = mf;
            data_base[sf] = base;

            size_t i = 0, n = (size_t)hlen;
            st_json::skip_ws(hs, i, n);
            if (i >= n || hs[i] != '{') return false;
            ++i;
            while (i < n) {
                st_json::skip_ws(hs, i, n);
                if (i >= n || hs[i] == '}') break;
                if (hs[i] == ',') { ++i; continue; }
                std::string name = st_json::parse_str(hs, i, n);
                st_json::skip_ws(hs, i, n);
                if (i < n && hs[i] == ':') ++i;
                st_json::skip_ws(hs, i, n);
                if (name == "__metadata__" || i >= n || hs[i] != '{') {
                    st_json::skip_val(hs, i, n);
                    continue;
                }
                STTensorInfo info;
                info.shard = sf;
                uint64_t off0 = 0, off1 = 0;
                ++i;
                while (i < n) {
                    st_json::skip_ws(hs, i, n);
                    if (i >= n || hs[i] == '}') { ++i; break; }
                    if (hs[i] == ',') { ++i; continue; }
                    std::string field = st_json::parse_str(hs, i, n);
                    st_json::skip_ws(hs, i, n);
                    if (i < n && hs[i] == ':') ++i;
                    st_json::skip_ws(hs, i, n);
                    if (field == "dtype") {
                        info.dtype = st_json::parse_str(hs, i, n);
                    } else if (field == "shape" && hs[i] == '[') {
                        ++i;
                        while (i < n) {
                            st_json::skip_ws(hs, i, n);
                            if (hs[i] == ']') { ++i; break; }
                            if (hs[i] == ',') { ++i; continue; }
                            info.shape.push_back(st_json::parse_int(hs, i, n));
                        }
                    } else if (field == "data_offsets" && hs[i] == '[') {
                        ++i;
                        off0 = (uint64_t)st_json::parse_int(hs, i, n);
                        st_json::skip_ws(hs, i, n);
                        if (i < n && hs[i] == ',') ++i;
                        off1 = (uint64_t)st_json::parse_int(hs, i, n);
                        while (i < n && hs[i] != ']') ++i;
                        if (i < n) ++i;
                    } else {
                        st_json::skip_val(hs, i, n);
                    }
                }
                if (off1 < off0 || off1 > mf->size - base) {
                    fprintf(stderr, "Out-of-bounds tensor offset for %s in %s\n", name.c_str(), path.c_str());
                    return false;
                }
                info.data_offset = off0;
                info.nbytes = off1 - off0;
                tensors[name] = std::move(info);
            }
        }
        return true;
    }

    bool has(const std::string& name) const {
        return tensors.find(name) != tensors.end();
    }

    const STTensorInfo& info(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            fprintf(stderr, "Missing safetensor: %s\n", name.c_str());
            std::exit(1);
        }
        return it->second;
    }

    const uint8_t* ptr(const std::string& name) const {
        const auto& ti = info(name);
        const auto* mf = shards.at(ti.shard);
        return mf->ptr + data_base.at(ti.shard) + ti.data_offset;
    }

    float read_f32_scalar(const std::string& name) const {
        const auto& ti = info(name);
        if (ti.nbytes != 4) {
            fprintf(stderr, "Expected 4-byte F32 scalar for %s, got %llu\n", name.c_str(), (unsigned long long)ti.nbytes);
            std::exit(1);
        }
        float v = 0.0f;
        memcpy(&v, ptr(name), 4);
        return v;
    }
};
