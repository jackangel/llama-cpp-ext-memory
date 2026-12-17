// Unit & integration test for range-based KV-shelf paging and in-place window sliding:
//   - llama_kv_shelf_get_size
//   - llama_kv_shelf_export_range
//   - llama_kv_shelf_import_range
//   - llama_kv_window_slide
//
// Runs standalone using a tiny synthetic LLaMA GGUF model generated in temp storage,
// and optionally accepts an external GGUF path via argv[1] or LLAMA_TEST_KV_SHELF_MODEL.

#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#define ASSERT_TRUE(cond) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "ASSERT_TRUE failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return false; \
        } \
    } while (0)

#define ASSERT_EQ(a, b) \
    do { \
        const auto _a = (a); \
        const auto _b = (b); \
        if (_a != _b) { \
            std::fprintf(stderr, "ASSERT_EQ failed at %s:%d: %s (%lld) != %s (%lld)\n", \
                __FILE__, __LINE__, #a, (long long) _a, #b, (long long) _b); \
            return false; \
        } \
    } while (0)

namespace {

struct temp_file_guard {
    std::string path;
    bool active = false;
    ~temp_file_guard() {
        if (active && !path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

static bool write_tiny_llama_gguf(const std::string & path) {
    constexpr int32_t n_vocab   = 64;
    constexpr int32_t n_embd    = 32;
    constexpr int32_t n_layer   = 2;
    constexpr int32_t n_ff      = 64;
    constexpr int32_t n_head    = 2;
    constexpr int32_t n_head_kv = 2;
    constexpr int32_t n_ctx     = 512;
    constexpr int32_t n_rot     = n_embd / n_head;

    gguf_context * gctx = gguf_init_empty();
    if (!gctx) {
        return false;
    }

    gguf_set_val_str(gctx, "general.architecture", "llama");
    gguf_set_val_str(gctx, "general.name", "test-tiny-llama-kv-shelf");
    gguf_set_val_u32(gctx, "llama.context_length", (uint32_t) n_ctx);
    gguf_set_val_u32(gctx, "llama.embedding_length", (uint32_t) n_embd);
    gguf_set_val_u32(gctx, "llama.block_count", (uint32_t) n_layer);
    gguf_set_val_u32(gctx, "llama.feed_forward_length", (uint32_t) n_ff);
    gguf_set_val_u32(gctx, "llama.attention.head_count", (uint32_t) n_head);
    gguf_set_val_u32(gctx, "llama.attention.head_count_kv", (uint32_t) n_head_kv);
    gguf_set_val_f32(gctx, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gctx, "llama.rope.dimension_count", (uint32_t) n_rot);
    gguf_set_val_f32(gctx, "llama.rope.freq_base", 10000.0f);

    // Minimal tokenizer metadata
    gguf_set_val_str(gctx, "tokenizer.ggml.model", "llama");
    std::vector<std::string> vocab_strs;
    std::vector<const char *> vocab_ptrs;
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> token_types(n_vocab, 1);
    vocab_strs.reserve(n_vocab);
    vocab_ptrs.reserve(n_vocab);
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (i == 0) {
            vocab_strs.push_back("<unk>");
            token_types[i] = 2;
        } else if (i == 1) {
            vocab_strs.push_back("<s>");
            token_types[i] = 3;
        } else if (i == 2) {
            vocab_strs.push_back("</s>");
            token_types[i] = 3;
        } else {
            vocab_strs.push_back("t" + std::to_string(i));
        }
        vocab_ptrs.push_back(vocab_strs.back().c_str());
    }
    gguf_set_arr_str(gctx, "tokenizer.ggml.tokens", vocab_ptrs.data(), (size_t) n_vocab);
    gguf_set_arr_data(gctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), (size_t) n_vocab);
    gguf_set_arr_data(gctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), (size_t) n_vocab);
    gguf_set_val_u32(gctx, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gctx, "tokenizer.ggml.eos_token_id", 2);

    // Allocate ggml tensors in a host buffer
    const size_t n_tensors = 3 + (size_t) n_layer * 9;
    const size_t data_bytes = 2 * 1024 * 1024;
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * n_tensors + data_bytes,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        gguf_free(gctx);
        return false;
    }

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);

    auto make_tensor_1d = [&](const char * name, int64_t ne0, float val) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        float * d = (float *) t->data;
        for (int64_t i = 0; i < ne0; ++i) {
            d[i] = val;
        }
        gguf_add_tensor(gctx, t);
    };

    auto make_tensor_2d = [&](const char * name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        float * d = (float *) t->data;
        const int64_t n = ne0 * ne1;
        for (int64_t i = 0; i < n; ++i) {
            d[i] = dist(rng);
        }
        gguf_add_tensor(gctx, t);
    };

    make_tensor_2d("token_embd.weight", n_embd, n_vocab);
    make_tensor_1d("output_norm.weight", n_embd, 1.0f);
    make_tensor_2d("output.weight", n_embd, n_vocab);

    for (int32_t l = 0; l < n_layer; ++l) {
        char name[128];
        std::snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", l);
        make_tensor_1d(name, n_embd, 1.0f);
        std::snprintf(name, sizeof(name), "blk.%d.attn_q.weight", l);
        make_tensor_2d(name, n_embd, n_embd);
        std::snprintf(name, sizeof(name), "blk.%d.attn_k.weight", l);
        make_tensor_2d(name, n_embd, n_embd);
        std::snprintf(name, sizeof(name), "blk.%d.attn_v.weight", l);
        make_tensor_2d(name, n_embd, n_embd);
        std::snprintf(name, sizeof(name), "blk.%d.attn_output.weight", l);
        make_tensor_2d(name, n_embd, n_embd);
        std::snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", l);
        make_tensor_1d(name, n_embd, 1.0f);
        std::snprintf(name, sizeof(name), "blk.%d.ffn_gate.weight", l);
        make_tensor_2d(name, n_embd, n_ff);
        std::snprintf(name, sizeof(name), "blk.%d.ffn_down.weight", l);
        make_tensor_2d(name, n_ff, n_embd);
        std::snprintf(name, sizeof(name), "blk.%d.ffn_up.weight", l);
        make_tensor_2d(name, n_embd, n_ff);
    }

    const bool ok = gguf_write_to_file(gctx, path.c_str(), false);

    ggml_free(ctx);
    gguf_free(gctx);
    return ok;
}

static int decode_tokens_at(
        llama_context * ctx,
        const std::vector<llama_token> & tokens,
        llama_pos start_pos,
        llama_seq_id seq_id,
        bool want_last_logits) {
    const int32_t n = (int32_t) tokens.size();
    llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int32_t i = 0; i < n; ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = start_pos + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq_id;
        batch.logits[i]    = (want_last_logits && i == n - 1) ? 1 : 0;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

static bool test_null_and_edge_cases(llama_model * model) {
    ASSERT_EQ(llama_kv_shelf_get_size(nullptr, 0, 0, 4), (size_t) 0);
    uint8_t dummy[16] = {};
    ASSERT_EQ(llama_kv_shelf_export_range(nullptr, 0, 0, 4, dummy, sizeof(dummy)), (size_t) 0);
    ASSERT_EQ(llama_kv_shelf_import_range(nullptr, 0, 0, dummy, sizeof(dummy), 0), (size_t) 0);
    ASSERT_EQ(llama_kv_window_slide(nullptr, 0, 0, 4), (llama_pos) -2);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 128;
    cparams.n_batch = 64;
    llama_context * ctx = llama_init_from_model(model, cparams);
    ASSERT_TRUE(ctx != nullptr);

    // Empty sequence returns 0 size
    ASSERT_EQ(llama_kv_shelf_get_size(ctx, 0, 0, 4), (size_t) 0);
    ASSERT_EQ(llama_kv_shelf_export_range(ctx, 0, 0, 4, dummy, sizeof(dummy)), (size_t) 0);
    ASSERT_EQ(llama_kv_shelf_export_range(ctx, 0, 0, 4, nullptr, 1024), (size_t) 0);

    // Decode 4 tokens, then test empty range [2, 2) and undersized buffer
    std::vector<llama_token> toks = { 3, 4, 5, 6 };
    ASSERT_EQ(decode_tokens_at(ctx, toks, 0, 0, false), 0);
    ASSERT_EQ(llama_kv_shelf_get_size(ctx, 0, 2, 2), (size_t) 0);
    const size_t sz = llama_kv_shelf_get_size(ctx, 0, 0, 4);
    ASSERT_TRUE(sz > 16);
    ASSERT_EQ(llama_kv_shelf_export_range(ctx, 0, 0, 4, dummy, sizeof(dummy)), (size_t) 0);

    llama_free(ctx);
    return true;
}

static bool test_export_slide_and_decode(llama_model * model) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 128;
    cparams.n_batch = 64;
    llama_context * ctx = llama_init_from_model(model, cparams);
    ASSERT_TRUE(ctx != nullptr);

    llama_memory_t mem = llama_get_memory(ctx);
    ASSERT_TRUE(mem != nullptr);

    // Decode 16 tokens at positions [0, 16)
    std::vector<llama_token> init_toks;
    for (int i = 0; i < 16; ++i) {
        init_toks.push_back(3 + (i % 30));
    }
    ASSERT_EQ(decode_tokens_at(ctx, init_toks, 0, 0, false), 0);
    ASSERT_EQ(llama_memory_seq_pos_min(mem, 0), (llama_pos) 0);
    ASSERT_EQ(llama_memory_seq_pos_max(mem, 0), (llama_pos) 15);

    // Export middle range [4, 10)
    const size_t shelf_sz = llama_kv_shelf_get_size(ctx, 0, 4, 10);
    ASSERT_TRUE(shelf_sz > 0);
    std::vector<uint8_t> shelf_blob(shelf_sz);
    const size_t written = llama_kv_shelf_export_range(ctx, 0, 4, 10, shelf_blob.data(), shelf_blob.size());
    ASSERT_EQ(written, shelf_sz);

    // Slide window: evict [4, 10), shifting [10, 16) left by -6 -> [4, 10)
    const llama_pos new_max = llama_kv_window_slide(ctx, 0, 4, 10);
    ASSERT_EQ(new_max, (llama_pos) 9);
    ASSERT_EQ(llama_memory_seq_pos_min(mem, 0), (llama_pos) 0);
    ASSERT_EQ(llama_memory_seq_pos_max(mem, 0), (llama_pos) 9);

    // Decode 4 new tokens at positions [10, 14)
    std::vector<llama_token> tail_toks = { 20, 21, 22, 23 };
    ASSERT_EQ(decode_tokens_at(ctx, tail_toks, 10, 0, true), 0);
    ASSERT_EQ(llama_memory_seq_pos_min(mem, 0), (llama_pos) 0);
    ASSERT_EQ(llama_memory_seq_pos_max(mem, 0), (llama_pos) 13);

    const float * logits = llama_get_logits_ith(ctx, 3);
    ASSERT_TRUE(logits != nullptr);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (int32_t i = 0; i < n_vocab; ++i) {
        ASSERT_TRUE(std::isfinite(logits[i]));
    }

    llama_free(ctx);
    return true;
}

static bool test_import_rope_shift_equivalence(llama_model * model, llama_pos orig_p0, llama_pos dst_p0) {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const std::vector<llama_token> chunk_toks = { 5, 7, 11, 13, 17, 19 };
    const std::vector<llama_token> query_tok  = { 29 };
    const llama_pos chunk_len = (llama_pos) chunk_toks.size();
    const llama_pos query_pos = dst_p0 + chunk_len;
    const llama_pos rope_shift = dst_p0 - orig_p0;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 128;
    cparams.n_batch = 64;
    cparams.type_k  = GGML_TYPE_F32;
    cparams.type_v  = GGML_TYPE_F32;

    // 1. Reference context: decode chunk at [orig_p0, orig_p0 + chunk_len), then shift in-place via seq_add(+rope_shift), then query at query_pos
    std::vector<float> logits_ref(n_vocab);
    {
        llama_context * ctx_ref = llama_init_from_model(model, cparams);
        ASSERT_TRUE(ctx_ref != nullptr);
        ASSERT_EQ(decode_tokens_at(ctx_ref, chunk_toks, orig_p0, 0, false), 0);
        if (rope_shift != 0) {
            llama_memory_seq_add(llama_get_memory(ctx_ref), 0, orig_p0, orig_p0 + chunk_len, rope_shift);
        }
        ASSERT_EQ(decode_tokens_at(ctx_ref, query_tok, query_pos, 0, true), 0);
        const float * l = llama_get_logits_ith(ctx_ref, 0);
        ASSERT_TRUE(l != nullptr);
        std::copy(l, l + n_vocab, logits_ref.begin());
        llama_free(ctx_ref);
    }

    // 2. Source context: decode chunk at [orig_p0, orig_p0 + chunk_len), export range
    std::vector<uint8_t> shelf_blob;
    {
        llama_context * ctx_src = llama_init_from_model(model, cparams);
        ASSERT_TRUE(ctx_src != nullptr);
        ASSERT_EQ(decode_tokens_at(ctx_src, chunk_toks, orig_p0, 0, false), 0);

        const size_t sz = llama_kv_shelf_get_size(ctx_src, 0, orig_p0, orig_p0 + chunk_len);
        ASSERT_TRUE(sz > 0);
        shelf_blob.resize(sz);
        const size_t written = llama_kv_shelf_export_range(
            ctx_src, 0, orig_p0, orig_p0 + chunk_len, shelf_blob.data(), shelf_blob.size());
        ASSERT_EQ(written, sz);
        llama_free(ctx_src);
    }

    // 3. Destination context: import shelf at dst_p0 with rope_shift = dst_p0 - orig_p0, then decode query
    std::vector<float> logits_dst(n_vocab);
    {
        llama_context * ctx_dst = llama_init_from_model(model, cparams);
        ASSERT_TRUE(ctx_dst != nullptr);

        const size_t read_bytes = llama_kv_shelf_import_range(
            ctx_dst, 0, dst_p0, shelf_blob.data(), shelf_blob.size(), rope_shift);
        ASSERT_EQ(read_bytes, shelf_blob.size());

        llama_memory_t mem = llama_get_memory(ctx_dst);
        ASSERT_TRUE(mem != nullptr);
        ASSERT_EQ(llama_memory_seq_pos_min(mem, 0), dst_p0);
        ASSERT_EQ(llama_memory_seq_pos_max(mem, 0), dst_p0 + chunk_len - 1);

        ASSERT_EQ(decode_tokens_at(ctx_dst, query_tok, query_pos, 0, true), 0);
        const float * l = llama_get_logits_ith(ctx_dst, 0);
        ASSERT_TRUE(l != nullptr);
        std::copy(l, l + n_vocab, logits_dst.begin());
        llama_free(ctx_dst);
    }

    // 4. Compare logits
    float max_diff = 0.0f;
    for (int32_t i = 0; i < n_vocab; ++i) {
        ASSERT_TRUE(std::isfinite(logits_ref[i]) && std::isfinite(logits_dst[i]));
        max_diff = std::max(max_diff, std::fabs(logits_ref[i] - logits_dst[i]));
    }
    std::printf("  [rope_shift=%d (orig=%d -> dst=%d)] max_logit_diff = %.6g\n",
        (int) rope_shift, (int) orig_p0, (int) dst_p0, max_diff);
    if (max_diff >= 1e-3f) {
        std::printf("  first 5 logits ref vs dst:\n");
        for (int i = 0; i < 5; ++i) {
            std::printf("    [%d] ref=%.6f dst=%.6f\n", i, logits_ref[i], logits_dst[i]);
        }
        return false;
    }

    return true;
}

static bool test_ring_buffer_wrap_export_import(llama_model * model) {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 32;
    cparams.n_batch = 32;
    cparams.type_k  = GGML_TYPE_F32;
    cparams.type_v  = GGML_TYPE_F32;

    // 1. Force ring-buffer wraparound in a 32-cell KV cache:
    //    - decode [0, 24) -> head = 24
    //    - remove [0, 16) -> cells 0..15 become free
    //    - decode [24, 40) -> wraps around from cell 24..31 to 0..7!
    //    - export [20, 36) -> spans physical cells 20..31 AND 0..3
    std::vector<llama_token> all_toks(40);
    for (int i = 0; i < 40; ++i) {
        all_toks[i] = 3 + (i * 7) % 30;
    }
    const std::vector<llama_token> query_tok = { 31 };

    std::vector<uint8_t> wrapped_blob;
    {
        llama_context * ctx_wrap = llama_init_from_model(model, cparams);
        ASSERT_TRUE(ctx_wrap != nullptr);
        llama_memory_t mem = llama_get_memory(ctx_wrap);
        ASSERT_TRUE(mem != nullptr);

        std::vector<llama_token> first_24(all_toks.begin(), all_toks.begin() + 24);
        ASSERT_EQ(decode_tokens_at(ctx_wrap, first_24, 0, 0, false), 0);
        ASSERT_TRUE(llama_memory_seq_rm(mem, 0, 0, 16));

        std::vector<llama_token> next_16(all_toks.begin() + 24, all_toks.begin() + 40);
        ASSERT_EQ(decode_tokens_at(ctx_wrap, next_16, 24, 0, false), 0);

        const size_t sz = llama_kv_shelf_get_size(ctx_wrap, 0, 20, 36);
        ASSERT_TRUE(sz > 24);
        wrapped_blob.resize(sz);
        const size_t written = llama_kv_shelf_export_range(
            ctx_wrap, 0, 20, 36, wrapped_blob.data(), wrapped_blob.size());
        ASSERT_EQ(written, sz);

        // Verify header: magic("KVSH"), version(1), n_stream(1), orig_p0(20), orig_p1(36), cell_count(16)
        uint32_t magic = 0, version = 0, n_stream = 0, cell_count = 0;
        llama_pos orig_p0 = -1, orig_p1 = -1;
        std::memcpy(&magic,      wrapped_blob.data() + 0,  4);
        std::memcpy(&version,    wrapped_blob.data() + 4,  4);
        std::memcpy(&n_stream,   wrapped_blob.data() + 8,  4);
        std::memcpy(&orig_p0,    wrapped_blob.data() + 12, sizeof(llama_pos));
        std::memcpy(&orig_p1,    wrapped_blob.data() + 16, sizeof(llama_pos));
        std::memcpy(&cell_count, wrapped_blob.data() + 12 + 2 * sizeof(llama_pos), 4);
        ASSERT_EQ(magic, (uint32_t) 0x4B565348);
        ASSERT_EQ(version, (uint32_t) 1);
        ASSERT_EQ(orig_p0, (llama_pos) 20);
        ASSERT_EQ(orig_p1, (llama_pos) 36);
        ASSERT_EQ(cell_count, (uint32_t) 16);

        llama_free(ctx_wrap);
    }

    // 2. Reference context (no wraparound): match exact causal history of ctx_wrap:
    //    decode [0, 24), remove [0, 16), decode [24, 36), remove [16, 20), shift [20, 36) -> [0, 16), query at 16
    std::vector<float> logits_ref(n_vocab);
    {
        llama_context_params ref_params = cparams;
        ref_params.n_ctx   = 64;
        ref_params.n_batch = 64;
        llama_context * ctx_ref = llama_init_from_model(model, ref_params);
        ASSERT_TRUE(ctx_ref != nullptr);
        std::vector<llama_token> first_24(all_toks.begin(), all_toks.begin() + 24);
        ASSERT_EQ(decode_tokens_at(ctx_ref, first_24, 0, 0, false), 0);
        llama_memory_t mem = llama_get_memory(ctx_ref);
        ASSERT_TRUE(llama_memory_seq_rm(mem, 0, 0, 16));
        std::vector<llama_token> mid_12(all_toks.begin() + 24, all_toks.begin() + 36);
        ASSERT_EQ(decode_tokens_at(ctx_ref, mid_12, 24, 0, false), 0);
        ASSERT_TRUE(llama_memory_seq_rm(mem, 0, 16, 20));
        llama_memory_seq_add(mem, 0, 20, 36, -20);
        ASSERT_EQ(decode_tokens_at(ctx_ref, query_tok, 16, 0, true), 0);
        const float * l = llama_get_logits_ith(ctx_ref, 0);
        ASSERT_TRUE(l != nullptr);
        std::copy(l, l + n_vocab, logits_ref.begin());
        llama_free(ctx_ref);
    }

    // 3. Import wrapped blob into fresh context at dst_p0 = 0 (rope_shift = -20) and query at 16
    std::vector<float> logits_dst(n_vocab);
    {
        llama_context * ctx_dst = llama_init_from_model(model, cparams);
        ASSERT_TRUE(ctx_dst != nullptr);
        const size_t read_bytes = llama_kv_shelf_import_range(
            ctx_dst, 0, 0, wrapped_blob.data(), wrapped_blob.size(), -20);
        ASSERT_EQ(read_bytes, wrapped_blob.size());

        llama_memory_t mem = llama_get_memory(ctx_dst);
        ASSERT_EQ(llama_memory_seq_pos_min(mem, 0), (llama_pos) 0);
        ASSERT_EQ(llama_memory_seq_pos_max(mem, 0), (llama_pos) 15);

        ASSERT_EQ(decode_tokens_at(ctx_dst, query_tok, 16, 0, true), 0);
        const float * l = llama_get_logits_ith(ctx_dst, 0);
        ASSERT_TRUE(l != nullptr);
        std::copy(l, l + n_vocab, logits_dst.begin());
        llama_free(ctx_dst);
    }

    float max_diff = 0.0f;
    for (int32_t i = 0; i < n_vocab; ++i) {
        ASSERT_TRUE(std::isfinite(logits_ref[i]) && std::isfinite(logits_dst[i]));
        max_diff = std::max(max_diff, std::fabs(logits_ref[i] - logits_dst[i]));
    }
    std::printf("  [ring_buffer_wrap] max_logit_diff = %.6g\n", max_diff);
    ASSERT_TRUE(max_diff < 1e-3f);
    return true;
}

static bool test_rope_shift_and_orig_pos_invariants(llama_model * model) {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const std::vector<llama_token> chunk_toks = { 5, 7, 11, 13, 17, 19 };
    const std::vector<llama_token> query_tok  = { 29 };
    const llama_pos orig_p0   = 10;
    const llama_pos chunk_len = (llama_pos) chunk_toks.size();

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 128;
    cparams.n_batch = 64;
    cparams.type_k  = GGML_TYPE_F32;
    cparams.type_v  = GGML_TYPE_F32;

    std::vector<uint8_t> shelf_blob;
    {
        llama_context * ctx_src = llama_init_from_model(model, cparams);
        ASSERT_TRUE(ctx_src != nullptr);
        ASSERT_EQ(decode_tokens_at(ctx_src, chunk_toks, orig_p0, 0, false), 0);
        const size_t sz = llama_kv_shelf_get_size(ctx_src, 0, orig_p0, orig_p0 + chunk_len);
        ASSERT_TRUE(sz > 0);
        shelf_blob.resize(sz);
        ASSERT_EQ(llama_kv_shelf_export_range(ctx_src, 0, orig_p0, orig_p0 + chunk_len, shelf_blob.data(), shelf_blob.size()), sz);
        llama_free(ctx_src);
    }

    // 1. Negative target position (dst_p0 = -1 with rope_shift = -100) must be rejected (returns 0)
    {
        llama_context * ctx_dst = llama_init_from_model(model, cparams);
        ASSERT_TRUE(ctx_dst != nullptr);
        ASSERT_EQ(llama_kv_shelf_import_range(ctx_dst, 0, -1, shelf_blob.data(), shelf_blob.size(), -100), (size_t) 0);
        ASSERT_EQ(llama_memory_seq_pos_max(llama_get_memory(ctx_dst), 0), (llama_pos) -1);
        llama_free(ctx_dst);
    }

    // 2. When dst_p0 >= 0 (e.g. dst_p0 = 4), re-anchoring uses effective_shift = dst_p0 - orig_p0 (-6)
    //    even if caller passes a mismatched huge negative rope_shift (-100000).
    //    Must NOT write negative unshifted positions and must match reference at dst_p0 = 4.
    std::vector<float> logits_ref(n_vocab);
    {
        llama_context * ctx_ref = llama_init_from_model(model, cparams);
        ASSERT_TRUE(ctx_ref != nullptr);
        ASSERT_EQ(decode_tokens_at(ctx_ref, chunk_toks, orig_p0, 0, false), 0);
        llama_memory_seq_add(llama_get_memory(ctx_ref), 0, orig_p0, orig_p0 + chunk_len, 4 - orig_p0);
        ASSERT_EQ(decode_tokens_at(ctx_ref, query_tok, 4 + chunk_len, 0, true), 0);
        const float * l = llama_get_logits_ith(ctx_ref, 0);
        ASSERT_TRUE(l != nullptr);
        std::copy(l, l + n_vocab, logits_ref.begin());
        llama_free(ctx_ref);
    }

    std::vector<float> logits_dst(n_vocab);
    {
        llama_context * ctx_dst = llama_init_from_model(model, cparams);
        ASSERT_TRUE(ctx_dst != nullptr);
        const size_t read_bytes = llama_kv_shelf_import_range(
            ctx_dst, 0, 4, shelf_blob.data(), shelf_blob.size(), -100000);
        ASSERT_EQ(read_bytes, shelf_blob.size());

        llama_memory_t mem = llama_get_memory(ctx_dst);
        ASSERT_EQ(llama_memory_seq_pos_min(mem, 0), (llama_pos) 4);
        ASSERT_EQ(llama_memory_seq_pos_max(mem, 0), (llama_pos) (4 + chunk_len - 1));

        ASSERT_EQ(decode_tokens_at(ctx_dst, query_tok, 4 + chunk_len, 0, true), 0);
        const float * l = llama_get_logits_ith(ctx_dst, 0);
        ASSERT_TRUE(l != nullptr);
        std::copy(l, l + n_vocab, logits_dst.begin());
        llama_free(ctx_dst);
    }

    float max_diff = 0.0f;
    for (int32_t i = 0; i < n_vocab; ++i) {
        ASSERT_TRUE(std::isfinite(logits_ref[i]) && std::isfinite(logits_dst[i]));
        max_diff = std::max(max_diff, std::fabs(logits_ref[i] - logits_dst[i]));
    }
    ASSERT_TRUE(max_diff < 1e-3f);
    return true;
}

static bool test_import_pos_collision_rejection(llama_model * model) {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const std::vector<llama_token> existing_toks = { 3, 4, 5, 6, 7, 8, 9, 10 };
    const std::vector<llama_token> shelf_toks    = { 15, 16, 17, 18 };
    const std::vector<llama_token> query_tok     = { 25 };

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 128;
    cparams.n_batch = 64;

    std::vector<uint8_t> shelf_blob;
    {
        llama_context * ctx_src = llama_init_from_model(model, cparams);
        ASSERT_TRUE(ctx_src != nullptr);
        ASSERT_EQ(decode_tokens_at(ctx_src, shelf_toks, 0, 0, false), 0);
        const size_t sz = llama_kv_shelf_get_size(ctx_src, 0, 0, 4);
        ASSERT_TRUE(sz > 0);
        shelf_blob.resize(sz);
        ASSERT_EQ(llama_kv_shelf_export_range(ctx_src, 0, 0, 4, shelf_blob.data(), shelf_blob.size()), sz);
        llama_free(ctx_src);
    }

    // Reference context with [0, 8) intact
    std::vector<float> logits_ref(n_vocab);
    {
        llama_context * ctx_ref = llama_init_from_model(model, cparams);
        ASSERT_TRUE(ctx_ref != nullptr);
        ASSERT_EQ(decode_tokens_at(ctx_ref, existing_toks, 0, 0, false), 0);
        ASSERT_EQ(decode_tokens_at(ctx_ref, query_tok, 8, 0, true), 0);
        const float * l = llama_get_logits_ith(ctx_ref, 0);
        ASSERT_TRUE(l != nullptr);
        std::copy(l, l + n_vocab, logits_ref.begin());
        llama_free(ctx_ref);
    }

    // Destination context has [0, 8); importing at dst_p0 = 4 collides with [4, 8)
    llama_context * ctx_dst = llama_init_from_model(model, cparams);
    ASSERT_TRUE(ctx_dst != nullptr);
    ASSERT_EQ(decode_tokens_at(ctx_dst, existing_toks, 0, 0, false), 0);

    const size_t rc = llama_kv_shelf_import_range(
        ctx_dst, 0, 4, shelf_blob.data(), shelf_blob.size(), 4);
    ASSERT_EQ(rc, (size_t) 0);

    llama_memory_t mem = llama_get_memory(ctx_dst);
    ASSERT_EQ(llama_memory_seq_pos_min(mem, 0), (llama_pos) 0);
    ASSERT_EQ(llama_memory_seq_pos_max(mem, 0), (llama_pos) 7);

    // Existing cells must be completely intact
    ASSERT_EQ(decode_tokens_at(ctx_dst, query_tok, 8, 0, true), 0);
    const float * logits_dst = llama_get_logits_ith(ctx_dst, 0);
    ASSERT_TRUE(logits_dst != nullptr);
    for (int32_t i = 0; i < n_vocab; ++i) {
        ASSERT_TRUE(std::isfinite(logits_dst[i]));
        ASSERT_TRUE(std::fabs(logits_ref[i] - logits_dst[i]) < 1e-5f);
    }

    llama_free(ctx_dst);
    return true;
}

static bool test_window_slide_empty_vs_error_sentinel(llama_model * model) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 64;
    cparams.n_batch = 32;
    llama_context * ctx = llama_init_from_model(model, cparams);
    ASSERT_TRUE(ctx != nullptr);

    // Invalid seq_id (-1) must return -2
    ASSERT_EQ(llama_kv_window_slide(ctx, -1, 0, 4), (llama_pos) -2);

    // Decode 4 tokens at [0, 4), then slide [0, 4) -> sequence becomes empty -> must return -1
    const std::vector<llama_token> toks = { 3, 4, 5, 6 };
    ASSERT_EQ(decode_tokens_at(ctx, toks, 0, 0, false), 0);
    ASSERT_EQ(llama_kv_window_slide(ctx, 0, 0, 4), (llama_pos) -1);
    ASSERT_EQ(llama_memory_seq_pos_max(llama_get_memory(ctx), 0), (llama_pos) -1);

    llama_free(ctx);
    return true;
}

static bool test_block_key_extraction(llama_model * model) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 256;
    cparams.n_batch = 64;
    cparams.type_k  = GGML_TYPE_F32;
    cparams.type_v  = GGML_TYPE_F32;
    llama_context * ctx = llama_init_from_model(model, cparams);
    ASSERT_TRUE(ctx != nullptr);

    llama_kv_block_routing_params rparams = llama_kv_block_routing_default_params();
    rparams.enabled    = true;
    rparams.block_size = 64;
    ASSERT_TRUE(llama_kv_block_routing_configure(ctx, rparams));

    // Populate KV cells for [0, 64)
    std::vector<llama_token> toks(64);
    for (int i = 0; i < 64; ++i) {
        toks[i] = 3 + (i * 5) % 40;
    }
    ASSERT_EQ(decode_tokens_at(ctx, toks, 0, 0, false), 0);

    uint32_t n_layer = 0, n_head_kv = 0, d_head = 0;
    const size_t n_elems = llama_kv_shelf_export_block_keys(
        ctx, 0, 0, 64, nullptr, nullptr, nullptr, 0, &n_layer, &n_head_kv, &d_head);
    ASSERT_TRUE(n_layer > 0);
    ASSERT_TRUE(n_head_kv > 0);
    ASSERT_TRUE(d_head > 0);
    ASSERT_EQ(n_elems, (size_t) n_layer * n_head_kv * d_head);

    std::vector<uint16_t> k_min(n_elems, 0);
    std::vector<uint16_t> k_max(n_elems, 0);
    std::vector<uint16_t> k_rep(n_elems, 0);
    const size_t exported = llama_kv_shelf_export_block_keys(
        ctx, 0, 0, 64, k_min.data(), k_max.data(), k_rep.data(), n_elems,
        &n_layer, &n_head_kv, &d_head);
    ASSERT_EQ(exported, n_elems);

    for (size_t i = 0; i < n_elems; ++i) {
        const float vmin = ggml_fp16_to_fp32(k_min[i]);
        const float vmax = ggml_fp16_to_fp32(k_max[i]);
        const float vrep = ggml_fp16_to_fp32(k_rep[i]);
        ASSERT_TRUE(std::isfinite(vmin) && std::isfinite(vmax) && std::isfinite(vrep));
        ASSERT_TRUE(vmin <= vrep + 1e-4f);
        ASSERT_TRUE(vrep <= vmax + 1e-4f);
        ASSERT_TRUE(vmin <= vmax);
    }

    llama_free(ctx);
    return true;
}

static bool test_block_key_rope_shift_invalidation(llama_model * model) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 256;
    cparams.n_batch = 64;
    cparams.type_k  = GGML_TYPE_F32;
    cparams.type_v  = GGML_TYPE_F32;
    llama_context * ctx = llama_init_from_model(model, cparams);
    ASSERT_TRUE(ctx != nullptr);

    llama_kv_block_routing_params rparams = llama_kv_block_routing_default_params();
    rparams.enabled    = true;
    rparams.block_size = 64;
    ASSERT_TRUE(llama_kv_block_routing_configure(ctx, rparams));

    // Decode two 64-token blocks: [0, 64) and [64, 128)
    std::vector<llama_token> blk0(64), blk1(64);
    for (int i = 0; i < 64; ++i) {
        blk0[i] = 3 + (i % 30);
        blk1[i] = 10 + ((i * 3) % 30);
    }
    ASSERT_EQ(decode_tokens_at(ctx, blk0, 0, 0, false), 0);
    ASSERT_EQ(decode_tokens_at(ctx, blk1, 64, 0, false), 0);

    uint32_t n_layer = 0, n_head_kv = 0, d_head = 0;
    const size_t n_elems = llama_kv_shelf_export_block_keys(
        ctx, 0, 64, 128, nullptr, nullptr, nullptr, 0, &n_layer, &n_head_kv, &d_head);
    ASSERT_TRUE(n_elems > 0);

    std::vector<uint16_t> pre_min(n_elems), pre_max(n_elems), pre_rep(n_elems);
    ASSERT_EQ(llama_kv_shelf_export_block_keys(
        ctx, 0, 64, 128, pre_min.data(), pre_max.data(), pre_rep.data(), n_elems,
        nullptr, nullptr, nullptr), n_elems);

    // Slide [0, 64) out -> [64, 128) shifts left by -64 to [0, 64) with in-place RoPE shift
    const llama_pos new_max = llama_kv_window_slide(ctx, 0, 0, 64);
    ASSERT_EQ(new_max, (llama_pos) 63);

    std::vector<uint16_t> post_min(n_elems), post_max(n_elems), post_rep(n_elems);
    ASSERT_EQ(llama_kv_shelf_export_block_keys(
        ctx, 0, 0, 64, post_min.data(), post_max.data(), post_rep.data(), n_elems,
        nullptr, nullptr, nullptr), n_elems);

    // Verify RoPE shift refreshed the block keys (post != pre) and invariants still hold
    bool any_changed = false;
    for (size_t i = 0; i < n_elems; ++i) {
        if (pre_min[i] != post_min[i] || pre_max[i] != post_max[i] || pre_rep[i] != post_rep[i]) {
            any_changed = true;
        }
        const float vmin = ggml_fp16_to_fp32(post_min[i]);
        const float vmax = ggml_fp16_to_fp32(post_max[i]);
        const float vrep = ggml_fp16_to_fp32(post_rep[i]);
        ASSERT_TRUE(vmin <= vrep + 1e-4f && vrep <= vmax + 1e-4f);
    }
    ASSERT_TRUE(any_changed);

    llama_free(ctx);
    return true;
}

struct test_pull_cb_state {
    int call_count = 0;
    int32_t last_layer = -1;
    std::vector<int32_t> pulled_shelves;
    llama_pos last_dst_p0 = -1;
};

static bool test_pull_cb(
        void * user_data,
        int32_t layer_id,
        const int32_t * shelf_ids,
        size_t n_shelves,
        llama_pos dst_p0) {
    auto * st = static_cast<test_pull_cb_state *>(user_data);
    if (!st) {
        return false;
    }
    st->call_count++;
    st->last_layer = layer_id;
    st->last_dst_p0 = dst_p0;
    if (shelf_ids && n_shelves > 0) {
        st->pulled_shelves.assign(shelf_ids, shelf_ids + n_shelves);
    }
    return true;
}

static bool test_gqa_8m_block_router(llama_model * model) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 128;
    cparams.n_batch = 64;
    llama_context * ctx = llama_init_from_model(model, cparams);
    ASSERT_TRUE(ctx != nullptr);

    llama_kv_block_routing_params rparams = llama_kv_block_routing_default_params();
    rparams.enabled          = true;
    rparams.use_quest_bounds = true;
    rparams.top_k_blocks     = 4;
    ASSERT_TRUE(llama_kv_block_routing_configure(ctx, rparams));

    // 131,072 shelves * 64 tokens/shelf = 8,388,608 tokens (8M-token indexing layout)
    constexpr size_t   n_shelves = 131072;
    constexpr uint32_t n_layer   = 2;
    constexpr uint32_t n_head_kv = 2;
    constexpr uint32_t n_head    = 8; // GQA: 4 query heads per KV head
    constexpr uint32_t d_head    = 16;
    constexpr int32_t  target_layer = 1;
    constexpr int32_t  target_id    = 123456;

    const size_t total_elems = n_shelves * n_layer * n_head_kv * d_head;
    const size_t total_scales = n_shelves * n_layer * n_head_kv;

    // Query vector: all +1.0f for target GQA group
    std::vector<float> q_vec(n_head * d_head, 1.0f);

    // 1. Test F16 8M-scale bank
    {
        const uint16_t neg_half = ggml_fp32_to_fp16(-0.25f);
        const uint16_t zero_f16 = ggml_fp32_to_fp16(0.0f);
        const uint16_t pos_hi   = ggml_fp32_to_fp16(4.0f);

        std::vector<uint16_t> k_min_f16(total_elems, neg_half);
        std::vector<uint16_t> k_max_f16(total_elems, zero_f16);

        // Plant target_id at target_layer
        const size_t target_base =
            ((size_t) target_id * n_layer + target_layer) * n_head_kv * d_head;
        for (size_t i = 0; i < (size_t) n_head_kv * d_head; ++i) {
            k_min_f16[target_base + i] = pos_hi;
            k_max_f16[target_base + i] = pos_hi;
        }

        test_pull_cb_state cb_state;
        ASSERT_TRUE(llama_kv_block_router_set_bank(
            ctx, k_min_f16.data(), k_max_f16.data(), nullptr,
            n_shelves, n_layer, n_head_kv, d_head, false, test_pull_cb, &cb_state));

        std::vector<int32_t> out_ids(4, -1);
        std::vector<float>   out_scores(4, 0.0f);
        const size_t n_sel = llama_kv_block_router_score_and_select(
            ctx, q_vec.data(), target_layer, n_head, 4, out_ids.data(), out_scores.data());
        ASSERT_EQ(n_sel, (size_t) 4);
        ASSERT_EQ(out_ids[0], target_id);
        ASSERT_TRUE(out_scores[0] > out_scores[1]);
        ASSERT_EQ(cb_state.call_count, 1);
        ASSERT_EQ(cb_state.last_layer, target_layer);

        std::vector<int32_t> last_sel(4, -1);
        ASSERT_EQ(llama_kv_block_router_get_last_selection(ctx, last_sel.data(), 4), (size_t) 4);
        ASSERT_EQ(last_sel[0], target_id);
    }

    // 2. Test int8 + scales 8M-scale bank
    {
        std::vector<int8_t> k_min_i8(total_elems, -10);
        std::vector<int8_t> k_max_i8(total_elems, 0);
        std::vector<float>  scales(total_scales, 0.01f);

        const size_t target_base =
            ((size_t) target_id * n_layer + target_layer) * n_head_kv * d_head;
        const size_t target_scale_base =
            ((size_t) target_id * n_layer + target_layer) * n_head_kv;
        for (size_t i = 0; i < (size_t) n_head_kv * d_head; ++i) {
            k_min_i8[target_base + i] = 120;
            k_max_i8[target_base + i] = 127;
        }
        for (uint32_t h = 0; h < n_head_kv; ++h) {
            scales[target_scale_base + h] = 0.5f;
        }

        test_pull_cb_state cb_state;
        ASSERT_TRUE(llama_kv_block_router_set_bank(
            ctx, k_min_i8.data(), k_max_i8.data(), scales.data(),
            n_shelves, n_layer, n_head_kv, d_head, true, test_pull_cb, &cb_state));

        std::vector<int32_t> out_ids(4, -1);
        std::vector<float>   out_scores(4, 0.0f);
        const size_t n_sel = llama_kv_block_router_score_and_select(
            ctx, q_vec.data(), target_layer, n_head, 4, out_ids.data(), out_scores.data());
        ASSERT_EQ(n_sel, (size_t) 4);
        ASSERT_EQ(out_ids[0], target_id);
        ASSERT_TRUE(out_scores[0] > out_scores[1]);
        ASSERT_EQ(cb_state.call_count, 1);
    }

    // Clear bank
    ASSERT_TRUE(llama_kv_block_router_set_bank(
        ctx, nullptr, nullptr, nullptr, 0, 0, 0, 0, false, nullptr, nullptr));

    llama_free(ctx);
    return true;
}

static bool test_in_graph_quest_sparse_attn_and_pull_cb(
        llama_model * model,
        enum llama_flash_attn_type fa_type) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 256;
    cparams.n_batch         = 64;
    cparams.flash_attn_type = fa_type;
    cparams.type_k          = GGML_TYPE_F16;
    cparams.type_v          = GGML_TYPE_F16;

    llama_context * ctx = llama_init_from_model(model, cparams);
    ASSERT_TRUE(ctx != nullptr);

    llama_kv_block_routing_params rparams = llama_kv_block_routing_default_params();
    rparams.enabled          = true;
    rparams.block_size       = 16;
    rparams.top_k_blocks     = 2;
    rparams.n_sink_blocks     = 1;
    rparams.n_recent_blocks   = 1;
    rparams.use_quest_bounds  = true;
    rparams.use_in_graph_mask = true;
    ASSERT_TRUE(llama_kv_block_routing_configure(ctx, rparams));

    const uint32_t n_layer   = 2;
    const uint32_t n_head_kv = 2;
    const uint32_t d_head    = 16;
    const size_t   n_shelves = 16;
    const size_t   total_elems = n_shelves * n_layer * n_head_kv * d_head;

    std::vector<uint16_t> k_min_f16(total_elems, ggml_fp32_to_fp16(-0.1f));
    std::vector<uint16_t> k_max_f16(total_elems, ggml_fp32_to_fp16(0.5f));

    test_pull_cb_state cb_state;
    ASSERT_TRUE(llama_kv_block_router_set_bank(
        ctx, k_min_f16.data(), k_max_f16.data(), nullptr,
        n_shelves, n_layer, n_head_kv, d_head, false, test_pull_cb, &cb_state));

    // Prefill 48 tokens (3 blocks of 16) then decode 1 query token
    std::vector<llama_token> prefill(48);
    for (int i = 0; i < 48; ++i) {
        prefill[i] = 3 + (i % 35);
    }
    ASSERT_EQ(decode_tokens_at(ctx, prefill, 0, 0, false), 0);

    const std::vector<llama_token> query = { 17 };
    ASSERT_EQ(decode_tokens_at(ctx, query, 48, 0, true), 0);

    const float * logits = llama_get_logits_ith(ctx, 0);
    ASSERT_TRUE(logits != nullptr);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (int32_t i = 0; i < n_vocab; ++i) {
        ASSERT_TRUE(std::isfinite(logits[i]));
    }

    // Dynamic pull_cb must have been invoked during decode
    ASSERT_TRUE(cb_state.call_count >= 1);
    ASSERT_TRUE(!cb_state.pulled_shelves.empty());

    llama_free(ctx);
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    llama_backend_init();

    temp_file_guard tmp_guard;
    std::string model_path;

    if (argc > 1 && argv[1] && argv[1][0] != '\0') {
        model_path = argv[1];
    } else if (const char * env_model = std::getenv("LLAMA_TEST_KV_SHELF_MODEL")) {
        if (env_model[0] != '\0') {
            model_path = env_model;
        }
    }

    if (model_path.empty()) {
        std::filesystem::path tmp_path =
            std::filesystem::temp_directory_path() / "llama_test_kv_shelf_paging.gguf";
        model_path = tmp_path.string();
        tmp_guard.path = model_path;
        tmp_guard.active = true;

        if (!write_tiny_llama_gguf(model_path)) {
            std::fprintf(stderr, "Failed to write synthetic GGUF to %s\n", model_path.c_str());
            llama_backend_free();
            return 1;
        }
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0; // deterministic CPU execution for unit test
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path.c_str());
        llama_backend_free();
        return 1;
    }

    bool ok = true;
    std::printf("Running test_null_and_edge_cases...\n");
    ok = ok && test_null_and_edge_cases(model);

    std::printf("Running test_export_slide_and_decode...\n");
    ok = ok && test_export_slide_and_decode(model);

    std::printf("Running test_import_rope_shift_equivalence (zero shift)...\n");
    ok = ok && test_import_rope_shift_equivalence(model, 4, 4);

    std::printf("Running test_import_rope_shift_equivalence (positive shift)...\n");
    ok = ok && test_import_rope_shift_equivalence(model, 0, 6);

    std::printf("Running test_import_rope_shift_equivalence (negative shift)...\n");
    ok = ok && test_import_rope_shift_equivalence(model, 12, 4);

    std::printf("Running test_ring_buffer_wrap_export_import...\n");
    ok = ok && test_ring_buffer_wrap_export_import(model);

    std::printf("Running test_rope_shift_and_orig_pos_invariants...\n");
    ok = ok && test_rope_shift_and_orig_pos_invariants(model);

    std::printf("Running test_import_pos_collision_rejection...\n");
    ok = ok && test_import_pos_collision_rejection(model);

    std::printf("Running test_window_slide_empty_vs_error_sentinel...\n");
    ok = ok && test_window_slide_empty_vs_error_sentinel(model);

    std::printf("Running test_block_key_extraction...\n");
    ok = ok && test_block_key_extraction(model);

    std::printf("Running test_block_key_rope_shift_invalidation...\n");
    ok = ok && test_block_key_rope_shift_invalidation(model);

    std::printf("Running test_gqa_8m_block_router...\n");
    ok = ok && test_gqa_8m_block_router(model);

    std::printf("Running test_in_graph_quest_sparse_attn_and_pull_cb (FA disabled)...\n");
    ok = ok && test_in_graph_quest_sparse_attn_and_pull_cb(model, LLAMA_FLASH_ATTN_TYPE_DISABLED);

    std::printf("Running test_in_graph_quest_sparse_attn_and_pull_cb (FA enabled)...\n");
    ok = ok && test_in_graph_quest_sparse_attn_and_pull_cb(model, LLAMA_FLASH_ATTN_TYPE_ENABLED);

    llama_model_free(model);
    llama_backend_free();

    if (!ok) {
        std::fprintf(stderr, "test-kv-shelf-paging FAILED\n");
        return 1;
    }

    std::printf("test-kv-shelf-paging PASSED\n");
    return 0;
}
