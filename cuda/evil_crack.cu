// CUDA-accelerated evil_hash bruteforcer & combinator with persistent pause/resume checkpointing.
// Target: Blitz3D (ZiYueCommentary fork) symbol hash (`evil_hash`).
//
// Key optimization:
//   evil_hash_finalize(h) = 32769 * ((9*h >> 11) ^ (9*h)) is 2-to-1 invertible on u32.
//   We precompute the 2 pre-finalizer hashes for every target on the host and hoist
//   `base = 1025 * h_prefix` out of the innermost character loop, reducing each GPU
//   candidate check to: 1 ADD + 1 SAR + 1 XOR + 1 constant-memory Bloom bit-test.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>
#include <unistd.h>

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                          \
                    cudaGetErrorString(err__));                                                    \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

// ---------------------------------------------------------------------------
// Signal handling for clean pause & checkpoint save
// ---------------------------------------------------------------------------
static volatile sig_atomic_t g_stop = 0;

static void handle_signal(int) {
    g_stop = 1;
}

// ---------------------------------------------------------------------------
// Exact evil_hash (host + device) & finalizer inversion
// ---------------------------------------------------------------------------
static constexpr uint32_t INV_32769 = 0x3FFF8001u;
static constexpr uint32_t INV_9     = 0x38E38E39u;

static inline uint32_t evil_hash_cpu(const char* s, size_t len) {
    int32_t hash = 0;
    for (size_t i = 0; i < len; ++i) {
        int32_t a = 1025 * (hash + (int32_t)(int8_t)s[i]);
        hash = (a >> 6) ^ a;
    }
    int32_t a = 9 * hash;
    hash = (a >> 11) ^ a;
    hash = 32769 * hash;
    return (uint32_t)hash;
}

static inline uint32_t evil_hash_cpu(const std::string& s) {
    return evil_hash_cpu(s.data(), s.size());
}

static inline int32_t evil_hash_pre_cpu(const char* s, size_t len, int32_t init = 0) {
    int32_t hash = init;
    for (size_t i = 0; i < len; ++i) {
        int32_t a = 1025 * (hash + (int32_t)(int8_t)s[i]);
        hash = (a >> 6) ^ a;
    }
    return hash;
}

// Inverts evil_hash_finalize: returns count (0 or 2) of pre-finalizer u32 values.
static int unfinalize_target(uint32_t target, uint32_t out_pre[2]) {
    uint32_t x = target * INV_32769;
    if ((x >> 31) != 0) {
        return 0; // Unreachable output of evil_hash
    }
    uint32_t a = x ^ (x >> 11);
    a = x ^ (a >> 11);
    uint32_t a_neg = ~a;
    out_pre[0] = a * INV_9;
    out_pre[1] = a_neg * INV_9;
    return 2;
}

// Decode obfuscated Blitz3D suffix (e.g. "X00202DX0" or "_fX00202DX0")
static bool decode_evil_str(const std::string& raw, uint32_t& out_hash) {
    std::string s = raw;
    if (s.size() >= 3 && s[0] == '_' &&
        (s[1] == 'a' || s[1] == 't' || s[1] == 'f' || s[1] == 'v')) {
        s = s.substr(2);
    }
    if (s.empty() || s.size() > 11) return false;
    bool neg = (s[0] == 'T');
    size_t start = neg ? 1 : 0;
    if (start >= s.size()) return false;
    int32_t sh = 0;
    for (size_t i = start; i < s.size(); ++i) {
        char c = s[i];
        int d = -1;
        if (c >= '0' && c <= '9') d = c - '0';
        else {
            switch (c) {
                case 'W': d = 0; break;
                case 'X': d = 1; break;
                case 'Y': d = 2; break;
                case 'Z': d = 3; break;
                case 'A': d = 4; break;
                case 'B': d = 5; break;
                case 'C': d = 6; break;
                case 'D': d = 7; break;
                case 'E': d = 8; break;
                case 'F': d = 9; break;
                default: return false;
            }
        }
        sh = sh * 10 + d;
    }
    if (neg) sh = -sh;
    out_hash = (uint32_t)sh;
    return true;
}

static uint64_t fnv1a_u32_vec(const std::vector<uint32_t>& v) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t x : v) {
        h ^= (uint64_t)x;
        h *= 1099511628211ULL;
    }
    return h;
}

// ---------------------------------------------------------------------------
// GPU Constant Memory & Lookup Table
// ---------------------------------------------------------------------------
// 262,144-bit Bloom filter (32 KB in constant memory)
static constexpr uint32_t BLOOM_WORDS = 8192;
static constexpr uint32_t BLOOM_MASK  = BLOOM_WORDS - 1; // low 13 bits = word, next 5 bits = bit

// Open-addressed hash table for pre-finalizer targets in constant memory (up to 4096 slots = 16 KB)
static constexpr uint32_t HT_SIZE = 4096;
static constexpr uint32_t HT_MASK = HT_SIZE - 1;

static constexpr int MAX_CHARSET = 128;
static constexpr int MAX_LEN = 24;
static constexpr uint32_t MAX_HITS_PER_BATCH = 65536;

__constant__ uint32_t c_bloom[BLOOM_WORDS];
__constant__ uint32_t c_ht_keys[HT_SIZE];
__constant__ uint8_t  c_ht_occ[HT_SIZE]; // 4 KB: 0 = empty, 1 = occupied
__constant__ uint32_t c_use_global_ht;

__constant__ int8_t  c_charset[MAX_CHARSET];
__constant__ int32_t c_charset_mul1025[MAX_CHARSET];
__constant__ int8_t  c_first_charset[MAX_CHARSET];
__constant__ int32_t c_first_mul1025[MAX_CHARSET];
__constant__ uint32_t c_charset_len;
__constant__ uint32_t c_first_len;

struct BruteHit {
    uint32_t pre_hash;
    uint64_t prefix_idx;
    uint8_t  c_second_last;
    uint8_t  c_last;
    uint8_t  len;
    uint8_t  pad;
};

struct ComboHit {
    uint32_t pre_hash;
    uint32_t w1;
    uint32_t w2;
    uint32_t w3;
    uint8_t  sep1; // 0=none, 1='_'
    uint8_t  sep2; // 0=none, 1='_'
    uint8_t  parts;
    uint8_t  pad;
};

__device__ __forceinline__ bool probe_const_ht(uint32_t h) {
    uint32_t slot = (h ^ (h >> 16)) & HT_MASK;
    while (c_ht_occ[slot]) {
        if (c_ht_keys[slot] == h) return true;
        slot = (slot + 1) & HT_MASK;
    }
    return false;
}

__device__ __forceinline__ bool probe_global_ht(
    uint32_t h, const uint32_t* __restrict__ g_keys,
    const uint8_t* __restrict__ g_occ, uint32_t g_mask
) {
    uint32_t slot = (h ^ (h >> 16)) & g_mask;
    while (g_occ[slot]) {
        if (g_keys[slot] == h) return true;
        slot = (slot + 1) & g_mask;
    }
    return false;
}

__device__ __forceinline__ bool check_target_pre(
    uint32_t h,
    const uint32_t* __restrict__ g_keys,
    const uint8_t* __restrict__ g_occ,
    uint32_t g_mask
) {
    uint32_t word = c_bloom[h & BLOOM_MASK];
    if (((word >> ((h >> 13) & 31u)) & 1u) == 0u) {
        return false;
    }
    if (!c_use_global_ht) {
        return probe_const_ht(h);
    }
    return probe_global_ht(h, g_keys, g_occ, g_mask);
}

// ---------------------------------------------------------------------------
// Brute-force CUDA kernel:
//   len >= 3: Each thread decodes a (len - 2)-char prefix index, computes its
//             hash ONCE, then loops over c1 (second-to-last) and c0 (last).
//   len == 1, 2: Handled in a tiny launch (or host).
// ---------------------------------------------------------------------------
__global__ void brute_kernel_len_ge3(
    uint64_t prefix_start,
    uint64_t prefix_count,
    int prefix_len, // = total_len - 2 (>= 1)
    const uint32_t* __restrict__ g_keys,
    const uint8_t* __restrict__ g_occ,
    uint32_t g_mask,
    BruteHit* __restrict__ hits,
    uint32_t* __restrict__ hit_count
) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint32_t clen = c_charset_len;
    uint32_t flen = c_first_len;

    for (uint64_t idx = tid; idx < prefix_count; idx += stride) {
        uint64_t p_idx = prefix_start + idx;

        // Decode prefix characters in base-clen (with first char in base-flen).
        int8_t chars[MAX_LEN];
        uint64_t tmp = p_idx;
        for (int pos = prefix_len - 1; pos >= 1; --pos) {
            uint64_t q = tmp / clen;
            uint32_t r = (uint32_t)(tmp - q * clen);
            chars[pos] = c_charset[r];
            tmp = q;
        }
        chars[0] = c_first_charset[(uint32_t)(tmp % flen)];

        // Compute prefix hash once.
        int32_t h_pref = 0;
        for (int pos = 0; pos < prefix_len; ++pos) {
            int32_t a = 1025 * (h_pref + (int32_t)chars[pos]);
            h_pref = (a >> 6) ^ a;
        }

        // Loop over second-to-last char c1, hoisting 1025 * h_pref.
        int32_t base1 = 1025 * h_pref;
        for (uint32_t k1 = 0; k1 < clen; ++k1) {
            int32_t a1 = base1 + c_charset_mul1025[k1];
            int32_t h1 = (a1 >> 6) ^ a1;
            int32_t base0 = 1025 * h1;

            // Innermost loop: 1 ADD + 1 SAR + 1 XOR + 1 bit-test!
            for (uint32_t k0 = 0; k0 < clen; ++k0) {
                int32_t a0 = base0 + c_charset_mul1025[k0];
                uint32_t h0 = (uint32_t)((a0 >> 6) ^ a0);

                if (check_target_pre(h0, g_keys, g_occ, g_mask)) {
                    uint32_t slot = atomicAdd(hit_count, 1u);
                    if (slot < MAX_HITS_PER_BATCH) {
                        BruteHit bh;
                        bh.pre_hash      = h0;
                        bh.prefix_idx    = p_idx;
                        bh.c_second_last = (uint8_t)k1;
                        bh.c_last        = (uint8_t)k0;
                        bh.len           = (uint8_t)(prefix_len + 2);
                        bh.pad           = 0;
                        hits[slot]       = bh;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Combinator CUDA kernel:
//   Word table packed in global memory; tests 2-word (`w1 + sep + w2`) or
//   3-word (`w1 + sep1 + w2 + sep2 + w3`) combinations.
// ---------------------------------------------------------------------------
struct WordSpan {
    uint32_t offset;
    uint32_t len;
};

__device__ __forceinline__ int32_t feed_word(
    int32_t h, const char* __restrict__ blob, WordSpan ws
) {
    const char* p = blob + ws.offset;
    for (uint32_t i = 0; i < ws.len; ++i) {
        int32_t a = 1025 * (h + (int32_t)(int8_t)p[i]);
        h = (a >> 6) ^ a;
    }
    return h;
}

__global__ void combo2_kernel(
    uint64_t pair_start,
    uint64_t pair_count,
    uint32_t num_words,
    const char* __restrict__ word_blob,
    const WordSpan* __restrict__ spans,
    const int32_t* __restrict__ word_pre_hash, // hash of word from init=0
    const uint32_t* __restrict__ g_keys,
    const uint8_t* __restrict__ g_occ,
    uint32_t g_mask,
    ComboHit* __restrict__ hits,
    uint32_t* __restrict__ hit_count
) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t idx = tid; idx < pair_count; idx += stride) {
        uint64_t p = pair_start + idx;
        uint32_t w1 = (uint32_t)(p / num_words);
        uint32_t w2 = (uint32_t)(p - (uint64_t)w1 * num_words);

        int32_t h1 = word_pre_hash[w1];
        WordSpan s2 = spans[w2];

        // Variant A: w1 + w2 (no separator)
        uint32_t ha = (uint32_t)feed_word(h1, word_blob, s2);
        if (check_target_pre(ha, g_keys, g_occ, g_mask)) {
            uint32_t slot = atomicAdd(hit_count, 1u);
            if (slot < MAX_HITS_PER_BATCH) {
                hits[slot] = {ha, w1, w2, 0, 0, 0, 2, 0};
            }
        }

        // Variant B: w1 + "_" + w2
        int32_t a_u = 1025 * (h1 + (int32_t)'_');
        int32_t h1u = (a_u >> 6) ^ a_u;
        uint32_t hb = (uint32_t)feed_word(h1u, word_blob, s2);
        if (check_target_pre(hb, g_keys, g_occ, g_mask)) {
            uint32_t slot = atomicAdd(hit_count, 1u);
            if (slot < MAX_HITS_PER_BATCH) {
                hits[slot] = {hb, w1, w2, 0, 1, 0, 2, 0};
            }
        }
    }
}

__global__ void combo3_kernel(
    uint64_t prefix_pair_start,
    uint64_t prefix_pair_count,
    uint32_t num_words,
    const char* __restrict__ word_blob,
    const WordSpan* __restrict__ spans,
    const int32_t* __restrict__ word_pre_hash,
    const uint32_t* __restrict__ g_keys,
    const uint8_t* __restrict__ g_occ,
    uint32_t g_mask,
    ComboHit* __restrict__ hits,
    uint32_t* __restrict__ hit_count
) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t idx = tid; idx < prefix_pair_count; idx += stride) {
        uint64_t p = prefix_pair_start + idx;
        uint32_t w1 = (uint32_t)(p / num_words);
        uint32_t w2 = (uint32_t)(p - (uint64_t)w1 * num_words);

        int32_t h1 = word_pre_hash[w1];
        WordSpan s2 = spans[w2];

        // Two prefix states: w1+w2 and w1+"_"+w2
        int32_t h12[2];
        h12[0] = feed_word(h1, word_blob, s2);
        int32_t a_u = 1025 * (h1 + (int32_t)'_');
        h12[1] = feed_word((a_u >> 6) ^ a_u, word_blob, s2);

        for (uint8_t sep1 = 0; sep1 < 2; ++sep1) {
            int32_t base = h12[sep1];
            int32_t au2 = 1025 * (base + (int32_t)'_');
            int32_t base_u = (au2 >> 6) ^ au2;

            for (uint32_t w3 = 0; w3 < num_words; ++w3) {
                WordSpan s3 = spans[w3];
                uint32_t ha = (uint32_t)feed_word(base, word_blob, s3);
                if (check_target_pre(ha, g_keys, g_occ, g_mask)) {
                    uint32_t slot = atomicAdd(hit_count, 1u);
                    if (slot < MAX_HITS_PER_BATCH) {
                        hits[slot] = {ha, w1, w2, w3, sep1, 0, 3, 0};
                    }
                }
                uint32_t hb = (uint32_t)feed_word(base_u, word_blob, s3);
                if (check_target_pre(hb, g_keys, g_occ, g_mask)) {
                    uint32_t slot = atomicAdd(hit_count, 1u);
                    if (slot < MAX_HITS_PER_BATCH) {
                        hits[slot] = {hb, w1, w2, w3, sep1, 1, 3, 0};
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Checkpoint persistence (atomic tmp + fsync + rename)
// ---------------------------------------------------------------------------
struct Checkpoint {
    int version = 1;
    std::string mode = "brute";
    std::string charset;
    std::string first_charset;
    int min_len = 1;
    int max_len = 7;
    int cur_len = 1;
    int combo_parts = 2;
    uint64_t next_index = 0;
    uint64_t total_tested = 0;
    double elapsed_sec = 0.0;
    uint64_t targets_fnv64 = 0;
};

static bool load_checkpoint(const std::string& path, Checkpoint& ckpt) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    std::string line;
    while (std::getline(f, line)) {
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq);
        std::string v = line.substr(eq + 1);
        if (k == "version") ckpt.version = std::stoi(v);
        else if (k == "mode") ckpt.mode = v;
        else if (k == "charset") ckpt.charset = v;
        else if (k == "first_charset") ckpt.first_charset = v;
        else if (k == "min_len") ckpt.min_len = std::stoi(v);
        else if (k == "max_len") ckpt.max_len = std::stoi(v);
        else if (k == "cur_len") ckpt.cur_len = std::stoi(v);
        else if (k == "combo_parts") ckpt.combo_parts = std::stoi(v);
        else if (k == "next_index") ckpt.next_index = std::stoull(v);
        else if (k == "total_tested") ckpt.total_tested = std::stoull(v);
        else if (k == "elapsed_sec") ckpt.elapsed_sec = std::stod(v);
        else if (k == "targets_fnv64") ckpt.targets_fnv64 = std::stoull(v, nullptr, 16);
    }
    return true;
}

static bool save_checkpoint_atomic(const std::string& path, const Checkpoint& ckpt) {
    std::string tmp = path + ".tmp";
    FILE* fp = fopen(tmp.c_str(), "wb");
    if (!fp) {
        fprintf(stderr, "error: failed to open checkpoint temp file '%s'\n", tmp.c_str());
        return false;
    }
    fprintf(fp,
            "version=%d\n"
            "mode=%s\n"
            "charset=%s\n"
            "first_charset=%s\n"
            "min_len=%d\n"
            "max_len=%d\n"
            "cur_len=%d\n"
            "combo_parts=%d\n"
            "next_index=%llu\n"
            "total_tested=%llu\n"
            "elapsed_sec=%.3f\n"
            "targets_fnv64=%016llx\n",
            ckpt.version,
            ckpt.mode.c_str(),
            ckpt.charset.c_str(),
            ckpt.first_charset.c_str(),
            ckpt.min_len,
            ckpt.max_len,
            ckpt.cur_len,
            ckpt.combo_parts,
            (unsigned long long)ckpt.next_index,
            (unsigned long long)ckpt.total_tested,
            ckpt.elapsed_sec,
            (unsigned long long)ckpt.targets_fnv64);
    fflush(fp);
    fsync(fileno(fp));
    fclose(fp);
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        fprintf(stderr, "error: rename '%s' -> '%s' failed\n", tmp.c_str(), path.c_str());
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Target & Found-Output I/O
// ---------------------------------------------------------------------------
static std::vector<uint32_t> load_targets(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) {
        fprintf(stderr, "error: cannot open targets file '%s'\n", path.c_str());
        exit(1);
    }
    std::vector<uint32_t> out;
    std::string line;
    while (std::getline(f, line)) {
        // Strip comments & whitespace
        auto hash_pos = line.find('#');
        if (hash_pos != std::string::npos) line.resize(hash_pos);
        auto slash_pos = line.find("//");
        if (slash_pos != std::string::npos) line.resize(slash_pos);
        std::istringstream iss(line);
        std::string tok;
        while (iss >> tok) {
            uint32_t h = 0;
            if (tok.size() > 2 && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X')) {
                h = (uint32_t)std::stoul(tok.substr(2), nullptr, 16);
                out.push_back(h);
            } else if (!tok.empty() && std::isdigit((unsigned char)tok[0])) {
                h = (uint32_t)std::stoul(tok, nullptr, 10);
                out.push_back(h);
            } else if (decode_evil_str(tok, h)) {
                out.push_back(h);
            }
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

static std::vector<std::string> load_words(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) {
        fprintf(stderr, "error: cannot open words file '%s'\n", path.c_str());
        exit(1);
    }
    std::unordered_set<std::string> seen;
    std::vector<std::string> words;
    std::string line;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
            line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        if (seen.insert(line).second) {
            words.push_back(line);
        }
    }
    return words;
}

static std::unordered_set<std::string> load_existing_found(const std::string& path) {
    std::unordered_set<std::string> found;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        auto q1 = line.find('"');
        auto q2 = line.rfind('"');
        if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1) {
            found.insert(line.substr(q1 + 1, q2 - q1 - 1));
        }
    }
    return found;
}

static void record_hit(
    FILE* out_fp,
    bool quiet_hits,
    std::unordered_set<std::string>& seen_found,
    const std::unordered_set<uint32_t>& target_set,
    const std::string& cand
) {
    uint32_t h = evil_hash_cpu(cand);
    if (target_set.find(h) == target_set.end()) {
        return; // Bloom/hash false positive
    }
    if (!seen_found.insert(cand).second) {
        return;
    }
    if (!quiet_hits) {
        printf("\n[HIT] m[%u] = \"%s\";  (0x%08X)\n", h, cand.c_str(), h);
        fflush(stdout);
    }
    if (out_fp) {
        fprintf(out_fp, "m[%u] = \"%s\";\n", h, cand.c_str());
    }
}

// ---------------------------------------------------------------------------
// Upload target pre-finalizer Bloom filter + open-addressed table to GPU
// ---------------------------------------------------------------------------
struct GpuTargetTables {
    uint32_t* d_keys = nullptr;
    uint8_t*  d_occ  = nullptr;
    uint32_t  g_mask = 0;
    bool      use_global = false;
    size_t    pre_count = 0;
    size_t    unreachable = 0;

    void build_and_upload(const std::vector<uint32_t>& targets) {
        std::vector<uint32_t> pre_hashes;
        pre_hashes.reserve(targets.size() * 2);
        unreachable = 0;
        for (uint32_t t : targets) {
            uint32_t pair[2];
            int n = unfinalize_target(t, pair);
            if (n == 0) {
                unreachable++;
            } else {
                pre_hashes.push_back(pair[0]);
                pre_hashes.push_back(pair[1]);
            }
        }
        std::sort(pre_hashes.begin(), pre_hashes.end());
        pre_hashes.erase(std::unique(pre_hashes.begin(), pre_hashes.end()), pre_hashes.end());
        pre_count = pre_hashes.size();

        std::vector<uint32_t> bloom(BLOOM_WORDS, 0u);
        for (uint32_t h : pre_hashes) {
            bloom[h & BLOOM_MASK] |= (1u << ((h >> 13) & 31u));
        }
        CUDA_CHECK(cudaMemcpyToSymbol(c_bloom, bloom.data(), bloom.size() * sizeof(uint32_t)));

        if (pre_hashes.size() * 2 <= HT_SIZE) {
            use_global = false;
            std::vector<uint32_t> keys(HT_SIZE, 0u);
            std::vector<uint8_t> occ(HT_SIZE, 0u);
            for (uint32_t h : pre_hashes) {
                uint32_t slot = (h ^ (h >> 16)) & HT_MASK;
                while (occ[slot]) slot = (slot + 1) & HT_MASK;
                keys[slot] = h;
                occ[slot] = 1;
            }
            uint32_t flag = 0;
            CUDA_CHECK(cudaMemcpyToSymbol(c_ht_keys, keys.data(), HT_SIZE * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpyToSymbol(c_ht_occ, occ.data(), HT_SIZE * sizeof(uint8_t)));
            CUDA_CHECK(cudaMemcpyToSymbol(c_use_global_ht, &flag, sizeof(uint32_t)));
        } else {
            use_global = true;
            uint32_t sz = 8192;
            while (sz < pre_hashes.size() * 3) sz <<= 1;
            g_mask = sz - 1;
            std::vector<uint32_t> keys(sz, 0u);
            std::vector<uint8_t> occ(sz, 0u);
            for (uint32_t h : pre_hashes) {
                uint32_t slot = (h ^ (h >> 16)) & g_mask;
                while (occ[slot]) slot = (slot + 1) & g_mask;
                keys[slot] = h;
                occ[slot] = 1;
            }
            CUDA_CHECK(cudaMalloc(&d_keys, sz * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_occ, sz * sizeof(uint8_t)));
            CUDA_CHECK(cudaMemcpy(d_keys, keys.data(), sz * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_occ, occ.data(), sz * sizeof(uint8_t), cudaMemcpyHostToDevice));
            uint32_t flag = 1;
            CUDA_CHECK(cudaMemcpyToSymbol(c_use_global_ht, &flag, sizeof(uint32_t)));
        }
    }

    ~GpuTargetTables() {
        if (d_keys) cudaFree(d_keys);
        if (d_occ) cudaFree(d_occ);
    }
};

static void upload_charsets(const std::string& charset, const std::string& first_charset) {
    if (charset.empty() || charset.size() > MAX_CHARSET || first_charset.empty() ||
        first_charset.size() > MAX_CHARSET) {
        fprintf(stderr, "error: charset size must be in 1..%d\n", MAX_CHARSET);
        exit(1);
    }
    int8_t cs[MAX_CHARSET] = {};
    int32_t cs_mul[MAX_CHARSET] = {};
    int8_t fcs[MAX_CHARSET] = {};
    int32_t fcs_mul[MAX_CHARSET] = {};
    for (size_t i = 0; i < charset.size(); ++i) {
        cs[i] = (int8_t)charset[i];
        cs_mul[i] = 1025 * (int32_t)cs[i];
    }
    for (size_t i = 0; i < first_charset.size(); ++i) {
        fcs[i] = (int8_t)first_charset[i];
        fcs_mul[i] = 1025 * (int32_t)fcs[i];
    }
    uint32_t clen = (uint32_t)charset.size();
    uint32_t flen = (uint32_t)first_charset.size();
    CUDA_CHECK(cudaMemcpyToSymbol(c_charset, cs, sizeof(cs)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_charset_mul1025, cs_mul, sizeof(cs_mul)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_first_charset, fcs, sizeof(fcs)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_first_mul1025, fcs_mul, sizeof(fcs_mul)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_charset_len, &clen, sizeof(clen)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_first_len, &flen, sizeof(flen)));
}

static uint64_t ipow_checked(uint64_t base, int exp) {
    uint64_t r = 1;
    for (int i = 0; i < exp; ++i) {
        if (r > UINT64_MAX / base) return UINT64_MAX;
        r *= base;
    }
    return r;
}

static std::string decode_prefix_str(
    uint64_t p_idx, int prefix_len, const std::string& charset, const std::string& first_charset
) {
    std::string out(prefix_len, '\0');
    uint64_t tmp = p_idx;
    uint64_t clen = charset.size();
    for (int pos = prefix_len - 1; pos >= 1; --pos) {
        out[pos] = charset[(size_t)(tmp % clen)];
        tmp /= clen;
    }
    out[0] = first_charset[(size_t)(tmp % first_charset.size())];
    return out;
}

// ---------------------------------------------------------------------------
// Self-test: verify GPU kernel matches CPU evil_hash on known samples
// ---------------------------------------------------------------------------
static int run_self_test() {
    const std::vector<std::string> samples = {
        "a", "x1", "rand", "scp", "door", "use294", "playstepsound", "m_096"
    };
    std::vector<uint32_t> targets;
    for (const auto& s : samples) {
        uint32_t h = evil_hash_cpu(s);
        targets.push_back(h);
        uint32_t pre[2];
        int n = unfinalize_target(h, pre);
        int32_t actual_pre = evil_hash_pre_cpu(s.data(), s.size());
        if (n != 2 || (pre[0] != (uint32_t)actual_pre && pre[1] != (uint32_t)actual_pre)) {
            fprintf(stderr, "SELF-TEST FAIL: unfinalize mismatch for '%s'\n", s.c_str());
            return 1;
        }
    }

    // Verify brute_kernel_len_ge3 finds "rand" (len 4) and "scp" (len 3) on GPU!
    std::string cs = "abcdefghijklmnopqrstuvwxyz0123456789_";
    std::string fcs = "abcdefghijklmnopqrstuvwxyz_";
    upload_charsets(cs, fcs);

    GpuTargetTables tables;
    tables.build_and_upload(targets);

    BruteHit* d_hits = nullptr;
    uint32_t* d_hit_count = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hits, MAX_HITS_PER_BATCH * sizeof(BruteHit)));
    CUDA_CHECK(cudaMalloc(&d_hit_count, sizeof(uint32_t)));

    // Test length 3 (prefix_len = 1 -> 27 prefixes * 37 * 37 = 36,963 candidates)
    uint32_t zero = 0;
    CUDA_CHECK(cudaMemcpy(d_hit_count, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice));
    brute_kernel_len_ge3<<<1, 128>>>(
        0, fcs.size(), 1, tables.d_keys, tables.d_occ, tables.g_mask, d_hits, d_hit_count
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    uint32_t hcount = 0;
    CUDA_CHECK(cudaMemcpy(&hcount, d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    std::vector<BruteHit> h_hits(std::min(hcount, MAX_HITS_PER_BATCH));
    if (!h_hits.empty()) {
        CUDA_CHECK(cudaMemcpy(h_hits.data(), d_hits, h_hits.size() * sizeof(BruteHit),
                              cudaMemcpyDeviceToHost));
    }

    bool found_scp = false;
    uint32_t scp_hash = evil_hash_cpu("scp");
    for (const auto& bh : h_hits) {
        std::string cand = decode_prefix_str(bh.prefix_idx, 1, cs, fcs);
        cand.push_back(cs[bh.c_second_last]);
        cand.push_back(cs[bh.c_last]);
        if (cand == "scp" && evil_hash_cpu(cand) == scp_hash) {
            found_scp = true;
        }
    }

    // Also test length 4 ("rand", "door") -> prefix_len = 2 -> 27*37 = 999 prefixes
    CUDA_CHECK(cudaMemcpy(d_hit_count, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice));
    brute_kernel_len_ge3<<<8, 256>>>(
        0, fcs.size() * cs.size(), 2, tables.d_keys, tables.d_occ, tables.g_mask, d_hits,
        d_hit_count
    );
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&hcount, d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    h_hits.resize(std::min(hcount, MAX_HITS_PER_BATCH));
    if (!h_hits.empty()) {
        CUDA_CHECK(cudaMemcpy(h_hits.data(), d_hits, h_hits.size() * sizeof(BruteHit),
                              cudaMemcpyDeviceToHost));
    }
    bool found_rand = false, found_door = false;
    for (const auto& bh : h_hits) {
        std::string cand = decode_prefix_str(bh.prefix_idx, 2, cs, fcs);
        cand.push_back(cs[bh.c_second_last]);
        cand.push_back(cs[bh.c_last]);
        if (cand == "rand") found_rand = true;
        if (cand == "door") found_door = true;
    }

    cudaFree(d_hits);
    cudaFree(d_hit_count);

    if (!found_scp || !found_rand || !found_door) {
        fprintf(stderr, "SELF-TEST FAIL: found_scp=%d found_rand=%d found_door=%d\n",
                found_scp, found_rand, found_door);
        return 1;
    }
    printf("SELF-TEST PASSED: CPU/GPU evil_hash + unfinalize + len3/len4 hits verified!\n");
    return 0;
}

static void print_usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s [OPTIONS]\n"
            "\n"
            "  --targets <file>        Target hashes file (decimal, 0xhex, or _f... symbols)\n"
            "  --out <file>            Output file for cracked names in .inl format (default: found.inl)\n"
            "  --checkpoint <file>     Persistent progress file for pause/resume (default: evil_crack.ckpt)\n"
            "  --mode <brute|combo>    Search mode (default: brute)\n"
            "  --min-len <N>           Brute min length (default: 1)\n"
            "  --max-len <N>           Brute max length (default: 7)\n"
            "  --charset <str>         Brute non-first charset (default: a-z0-9_)\n"
            "  --first-charset <str>   Brute first-char charset (default: a-z_)\n"
            "  --words <file>          Wordlist for combo mode\n"
            "  --parts <2|3>           Word count in combo mode (default: 2)\n"
            "  --batch <N>             Prefixes/pairs per kernel launch (default: auto)\n"
            "  --save-interval <sec>   Seconds between automatic checkpoint saves (default: 5)\n"
            "  --max-seconds <sec>     Optional time limit before clean pause & save (0 = unlimited)\n"
            "  --force-resume          Resume checkpoint even if target hash list changed\n"
            "  --quiet-hits            Do not print every hit to stdout (still writes all hits to --out)\n"
            "  --self-test             Run GPU/CPU verification self-test and exit\n",
            prog);
}

int main(int argc, char** argv) {
    std::string targets_path;
    std::string out_path = "found.inl";
    std::string ckpt_path = "evil_crack.ckpt";
    std::string mode = "brute";
    std::string charset = "abcdefghijklmnopqrstuvwxyz0123456789_";
    std::string first_charset = "abcdefghijklmnopqrstuvwxyz_";
    std::string words_path;
    int min_len = 1;
    int max_len = 7;
    int combo_parts = 2;
    uint64_t batch_override = 0;
    double save_interval = 5.0;
    double max_seconds = 0.0;
    bool force_resume = false;
    bool quiet_hits = false;
    bool self_test = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: %s requires an argument\n", flag);
                exit(1);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--targets") targets_path = need("--targets");
        else if (a == "--out") out_path = need("--out");
        else if (a == "--checkpoint") ckpt_path = need("--checkpoint");
        else if (a == "--mode") mode = need("--mode");
        else if (a == "--min-len") min_len = std::stoi(need("--min-len"));
        else if (a == "--max-len") max_len = std::stoi(need("--max-len"));
        else if (a == "--charset") charset = need("--charset");
        else if (a == "--first-charset") first_charset = need("--first-charset");
        else if (a == "--words") words_path = need("--words");
        else if (a == "--parts") combo_parts = std::stoi(need("--parts"));
        else if (a == "--batch") batch_override = std::stoull(need("--batch"));
        else if (a == "--save-interval") save_interval = std::stod(need("--save-interval"));
        else if (a == "--max-seconds") max_seconds = std::stod(need("--max-seconds"));
        else if (a == "--force-resume") force_resume = true;
        else if (a == "--quiet-hits") quiet_hits = true;
        else if (a == "--self-test") self_test = true;
        else {
            fprintf(stderr, "error: unknown flag '%s'\n", a.c_str());
            return 1;
        }
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("GPU: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor,
           prop.multiProcessorCount);

    if (self_test) {
        return run_self_test();
    }

    if (targets_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);

    auto targets = load_targets(targets_path);
    if (targets.empty()) {
        fprintf(stderr, "error: no valid target hashes found in '%s'\n", targets_path.c_str());
        return 1;
    }
    std::unordered_set<uint32_t> target_set(targets.begin(), targets.end());
    uint64_t targets_sig = fnv1a_u32_vec(targets);

    GpuTargetTables tables;
    tables.build_and_upload(targets);
    printf("Targets: %zu unique hashes -> %zu pre-finalizer keys (%zu unreachable), table=%s\n",
           targets.size(), tables.pre_count, tables.unreachable,
           tables.use_global ? "global" : "constant");

    auto seen_found = load_existing_found(out_path);
    if (!seen_found.empty()) {
        printf("Loaded %zu existing hits from %s\n", seen_found.size(), out_path.c_str());
    }

    Checkpoint ckpt;
    bool resumed = load_checkpoint(ckpt_path, ckpt);
    if (resumed) {
        bool mismatch = (ckpt.mode != mode) ||
                        (mode == "brute" &&
                         (ckpt.charset != charset || ckpt.first_charset != first_charset)) ||
                        (mode == "combo" && ckpt.combo_parts != combo_parts) ||
                        (ckpt.targets_fnv64 != targets_sig);
        if (mismatch && !force_resume) {
            fprintf(stderr,
                    "error: checkpoint '%s' config/targets differ from CLI flags.\n"
                    "       Pass --force-resume to resume anyway, or use a different --checkpoint.\n",
                    ckpt_path.c_str());
            return 1;
        }
        ckpt.targets_fnv64 = targets_sig;
        if (mode == "brute" && ckpt.max_len < max_len) {
            ckpt.max_len = max_len;
        }
        printf("Resuming checkpoint '%s': mode=%s cur_len=%d next_index=%llu tested=%llu (%.1fs)\n",
               ckpt_path.c_str(), ckpt.mode.c_str(), ckpt.cur_len,
               (unsigned long long)ckpt.next_index, (unsigned long long)ckpt.total_tested,
               ckpt.elapsed_sec);
    } else {
        ckpt.mode = mode;
        ckpt.charset = charset;
        ckpt.first_charset = first_charset;
        ckpt.min_len = min_len;
        ckpt.max_len = max_len;
        ckpt.cur_len = min_len;
        ckpt.combo_parts = combo_parts;
        ckpt.next_index = 0;
        ckpt.total_tested = 0;
        ckpt.elapsed_sec = 0.0;
        ckpt.targets_fnv64 = targets_sig;
        save_checkpoint_atomic(ckpt_path, ckpt);
    }
    FILE* out_fp = nullptr;
    if (!out_path.empty()) {
        out_fp = fopen(out_path.c_str(), "ab");
        if (!out_fp) {
            fprintf(stderr, "error: cannot open output file '%s'\n", out_path.c_str());
            return 1;
        }
    }

    auto t_start = std::chrono::steady_clock::now();
    auto t_last_save = t_start;
    auto t_last_print = t_start;
    uint64_t session_tested = 0;
    double base_elapsed = ckpt.elapsed_sec;

    auto elapsed_now = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    if (mode == "brute") {
        upload_charsets(charset, first_charset);

        // Length 1 & 2 are tiny — run directly on CPU if not yet past them.
        while (!g_stop && ckpt.cur_len <= ckpt.max_len && ckpt.cur_len <= 2) {
            if (ckpt.cur_len == 1) {
                for (uint64_t i = ckpt.next_index; i < first_charset.size(); ++i) {
                    std::string s(1, first_charset[(size_t)i]);
                    record_hit(out_fp, quiet_hits, seen_found, target_set, s);
                    ckpt.total_tested++;
                    session_tested++;
                }
            } else {
                uint64_t total2 = (uint64_t)first_charset.size() * charset.size();
                for (uint64_t i = ckpt.next_index; i < total2; ++i) {
                    std::string s;
                    s.push_back(first_charset[(size_t)(i / charset.size())]);
                    s.push_back(charset[(size_t)(i % charset.size())]);
                    record_hit(out_fp, quiet_hits, seen_found, target_set, s);
                    ckpt.total_tested++;
                    session_tested++;
                }
            }
            ckpt.cur_len++;
            ckpt.next_index = 0;
            ckpt.elapsed_sec = base_elapsed + elapsed_now();
            if (out_fp) fflush(out_fp);
            save_checkpoint_atomic(ckpt_path, ckpt);
        }

        BruteHit* d_hits = nullptr;
        uint32_t* d_hit_count = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hits, MAX_HITS_PER_BATCH * sizeof(BruteHit)));
        CUDA_CHECK(cudaMalloc(&d_hit_count, sizeof(uint32_t)));
        std::vector<BruteHit> h_hits;

        const uint64_t tail_work = (uint64_t)charset.size() * charset.size();
        // Default ~2M prefixes/batch -> ~2.7B hashes/batch (~30-80ms on RTX 5060 Ti).
        const uint64_t default_batch = batch_override ? batch_override : 2097152ULL;
        const int threads = 256;
        const int blocks = prop.multiProcessorCount * 32;

        while (!g_stop && ckpt.cur_len <= ckpt.max_len) {
            int prefix_len = ckpt.cur_len - 2;
            uint64_t total_prefixes =
                (uint64_t)first_charset.size() * ipow_checked(charset.size(), prefix_len - 1);

            while (!g_stop && ckpt.next_index < total_prefixes) {
                uint64_t batch = std::min(default_batch, total_prefixes - ckpt.next_index);
                uint32_t zero = 0;
                CUDA_CHECK(cudaMemcpy(d_hit_count, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice));

                brute_kernel_len_ge3<<<blocks, threads>>>(
                    ckpt.next_index, batch, prefix_len,
                    tables.d_keys, tables.d_occ, tables.g_mask,
                    d_hits, d_hit_count
                );
                CUDA_CHECK(cudaDeviceSynchronize());

                uint32_t hcount = 0;
                CUDA_CHECK(cudaMemcpy(&hcount, d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (hcount > 0) {
                    if (hcount > MAX_HITS_PER_BATCH) {
                        fprintf(stderr, "\nwarning: batch hit buffer overflow (%u > %u); lower --batch\n",
                                hcount, MAX_HITS_PER_BATCH);
                    }
                    uint32_t capped = std::min(hcount, MAX_HITS_PER_BATCH);
                    h_hits.resize(capped);
                    CUDA_CHECK(cudaMemcpy(h_hits.data(), d_hits, capped * sizeof(BruteHit),
                                          cudaMemcpyDeviceToHost));
                    for (const auto& bh : h_hits) {
                        std::string cand =
                            decode_prefix_str(bh.prefix_idx, prefix_len, charset, first_charset);
                        cand.push_back(charset[bh.c_second_last]);
                        cand.push_back(charset[bh.c_last]);
                        record_hit(out_fp, quiet_hits, seen_found, target_set, cand);
                    }
                }

                ckpt.next_index += batch;
                uint64_t tested_batch = batch * tail_work;
                ckpt.total_tested += tested_batch;
                session_tested += tested_batch;

                auto now = std::chrono::steady_clock::now();
                double dt_print = std::chrono::duration<double>(now - t_last_print).count();
                double dt_save = std::chrono::duration<double>(now - t_last_save).count();
                double run_sec = elapsed_now();

                if (dt_print >= 1.0) {
                    double pct = 100.0 * (double)ckpt.next_index / (double)total_prefixes;
                    double ghs = (run_sec > 0.0) ? ((double)session_tested / run_sec / 1e9) : 0.0;
                    printf("\r[len %d] %6.2f%% | %.2f GH/s | tested %.3fB | hits %zu   ",
                           ckpt.cur_len, pct, ghs, (double)ckpt.total_tested / 1e9,
                           seen_found.size());
                    fflush(stdout);
                    t_last_print = now;
                }
                if (dt_save >= save_interval) {
                    if (out_fp) fflush(out_fp);
                    ckpt.elapsed_sec = base_elapsed + run_sec;
                    save_checkpoint_atomic(ckpt_path, ckpt);
                    t_last_save = now;
                }
                if (max_seconds > 0.0 && run_sec >= max_seconds) {
                    g_stop = 1;
                    break;
                }
            }

            if (!g_stop && ckpt.next_index >= total_prefixes) {
                double run_sec = elapsed_now();
                double ghs = (run_sec > 0.0) ? ((double)session_tested / run_sec / 1e9) : 0.0;
                printf("\r[len %d] 100.00%% DONE | %.2f GH/s | total tested %.3fB | hits %zu\n",
                       ckpt.cur_len, ghs, (double)ckpt.total_tested / 1e9, seen_found.size());
                ckpt.cur_len++;
                ckpt.next_index = 0;
                if (out_fp) fflush(out_fp);
                ckpt.elapsed_sec = base_elapsed + run_sec;
                save_checkpoint_atomic(ckpt_path, ckpt);
            }
        }

        cudaFree(d_hits);
        cudaFree(d_hit_count);
    } else if (mode == "combo") {
        if (words_path.empty()) {
            fprintf(stderr, "error: --mode combo requires --words <file>\n");
            return 1;
        }
        auto words = load_words(words_path);
        if (words.empty()) {
            fprintf(stderr, "error: wordlist '%s' is empty\n", words_path.c_str());
            return 1;
        }
        printf("Combo mode: %zu unique words, parts=%d\n", words.size(), combo_parts);

        // First test single words on CPU if starting fresh.
        if (ckpt.next_index == 0) {
            for (const auto& w : words) {
                record_hit(out_fp, quiet_hits, seen_found, target_set, w);
                ckpt.total_tested++;
                session_tested++;
            }
        }

        // Pack words + precompute word hashes for GPU.
        std::string blob;
        std::vector<WordSpan> spans(words.size());
        std::vector<int32_t> pre_h(words.size());
        for (size_t i = 0; i < words.size(); ++i) {
            spans[i] = {(uint32_t)blob.size(), (uint32_t)words[i].size()};
            blob.append(words[i]);
            pre_h[i] = evil_hash_pre_cpu(words[i].data(), words[i].size());
        }

        char* d_blob = nullptr;
        WordSpan* d_spans = nullptr;
        int32_t* d_pre_h = nullptr;
        ComboHit* d_hits = nullptr;
        uint32_t* d_hit_count = nullptr;
        CUDA_CHECK(cudaMalloc(&d_blob, blob.size()));
        CUDA_CHECK(cudaMalloc(&d_spans, spans.size() * sizeof(WordSpan)));
        CUDA_CHECK(cudaMalloc(&d_pre_h, pre_h.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_hits, MAX_HITS_PER_BATCH * sizeof(ComboHit)));
        CUDA_CHECK(cudaMalloc(&d_hit_count, sizeof(uint32_t)));

        CUDA_CHECK(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_spans, spans.data(), spans.size() * sizeof(WordSpan),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pre_h, pre_h.data(), pre_h.size() * sizeof(int32_t),
                              cudaMemcpyHostToDevice));

        uint64_t n = words.size();
        uint64_t total_pairs = n * n;
        uint64_t default_batch = batch_override ? batch_override
                                                : (combo_parts == 2 ? 16777216ULL : 65536ULL);
        const int threads = 256;
        const int blocks = prop.multiProcessorCount * 32;
        std::vector<ComboHit> h_hits;

        while (!g_stop && ckpt.next_index < total_pairs) {
            uint64_t batch = std::min(default_batch, total_pairs - ckpt.next_index);
            uint32_t zero = 0;
            CUDA_CHECK(cudaMemcpy(d_hit_count, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice));

            if (combo_parts == 2) {
                combo2_kernel<<<blocks, threads>>>(
                    ckpt.next_index, batch, (uint32_t)n, d_blob, d_spans, d_pre_h,
                    tables.d_keys, tables.d_occ, tables.g_mask, d_hits, d_hit_count
                );
            } else {
                combo3_kernel<<<blocks, threads>>>(
                    ckpt.next_index, batch, (uint32_t)n, d_blob, d_spans, d_pre_h,
                    tables.d_keys, tables.d_occ, tables.g_mask, d_hits, d_hit_count
                );
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            uint32_t hcount = 0;
            CUDA_CHECK(cudaMemcpy(&hcount, d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (hcount > 0) {
                uint32_t capped = std::min(hcount, MAX_HITS_PER_BATCH);
                h_hits.resize(capped);
                CUDA_CHECK(cudaMemcpy(h_hits.data(), d_hits, capped * sizeof(ComboHit),
                                      cudaMemcpyDeviceToHost));
                for (const auto& ch : h_hits) {
                    std::string cand = words[ch.w1];
                    if (ch.sep1) cand.push_back('_');
                    cand += words[ch.w2];
                    if (ch.parts == 3) {
                        if (ch.sep2) cand.push_back('_');
                        cand += words[ch.w3];
                    }
                    record_hit(out_fp, quiet_hits, seen_found, target_set, cand);
                }
            }

            ckpt.next_index += batch;
            uint64_t tested_batch = (combo_parts == 2) ? (batch * 2ULL) : (batch * 4ULL * n);
            ckpt.total_tested += tested_batch;
            session_tested += tested_batch;

            auto now = std::chrono::steady_clock::now();
            double run_sec = elapsed_now();
            if (std::chrono::duration<double>(now - t_last_print).count() >= 1.0) {
                double pct = 100.0 * (double)ckpt.next_index / (double)total_pairs;
                double ghs = (run_sec > 0.0) ? ((double)session_tested / run_sec / 1e9) : 0.0;
                printf("\r[combo%d] %6.2f%% | %.2f GH/s | tested %.3fB | hits %zu   ",
                       combo_parts, pct, ghs, (double)ckpt.total_tested / 1e9, seen_found.size());
                fflush(stdout);
                t_last_print = now;
            }
            if (std::chrono::duration<double>(now - t_last_save).count() >= save_interval) {
                if (out_fp) fflush(out_fp);
                ckpt.elapsed_sec = base_elapsed + run_sec;
                save_checkpoint_atomic(ckpt_path, ckpt);
                t_last_save = now;
            }
            if (max_seconds > 0.0 && run_sec >= max_seconds) {
                g_stop = 1;
                break;
            }
        }

        cudaFree(d_blob);
        cudaFree(d_spans);
        cudaFree(d_pre_h);
        cudaFree(d_hits);
        cudaFree(d_hit_count);
    } else {
        fprintf(stderr, "error: unknown mode '%s' (use 'brute' or 'combo')\n", mode.c_str());
        return 1;
    }

    if (out_fp) {
        fflush(out_fp);
        fclose(out_fp);
    }
    ckpt.elapsed_sec = base_elapsed + elapsed_now();
    save_checkpoint_atomic(ckpt_path, ckpt);
    printf("\n%s Checkpoint saved to '%s' (cur_len=%d, next_index=%llu, total_tested=%llu, hits=%zu)\n",
           g_stop ? "Paused cleanly." : "Finished search.",
           ckpt_path.c_str(), ckpt.cur_len, (unsigned long long)ckpt.next_index,
           (unsigned long long)ckpt.total_tested, seen_found.size());
    return 0;
}
