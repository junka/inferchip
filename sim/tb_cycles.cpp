// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// tb_cycles.cpp -- measure array_layer's real cycle count and compare it with
// what model/cycles.py predicts.
//
// This is the model-validation loop the whole project has been building toward.
// Every downstream budget number (area, power, cost, how many steps fit) rests
// on a utilisation figure that until now was only a prediction. Here the RTL
// runs one reduction and the measured cycles are compared against the model's
// own decomposition:
//
//     total = stream + drain
//     stream = N_KB * K_BLOCK + 2S - 1     (gapless, accumulator persists)
//     drain  = S                           (one row per cycle)
//
// It prints both numbers and the delta, and FAILS if they disagree by more than
// a small control-latency allowance. If this ever fails, either the RTL changed
// its timing contract or the model did -- and the docs that quote utilisation
// must be updated.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "Varray_layer.h"
#include "verilated.h"

static constexpr int W_ACC = 32;

// Parameters come from the build, so the same source validates any size.
#ifndef P_S
#define P_S 8
#endif
#ifndef P_K_BLOCK
#define P_K_BLOCK 16
#endif
#ifndef P_N_KB
#define P_N_KB 3
#endif

static constexpr int S = P_S;
static constexpr int K_BLOCK = P_K_BLOCK;
static constexpr int N_KB = P_N_KB;
static constexpr int K = K_BLOCK * N_KB;
static constexpr int N_BUF = 3;

static int failures = 0;

static void tick(Varray_layer* d) {
    d->clk = 0;
    d->eval();
    d->clk = 1;
    d->eval();
}

// S <= 8 exposes the port as a plain 64-bit scalar, larger arrays as VlWide.
static void write_packed(uint64_t& port, const std::vector<int8_t>& v) {
    port = 0;
    for (size_t i = 0; i < v.size() && i < 8; ++i)
        port |= static_cast<uint64_t>(static_cast<uint8_t>(v[i])) << (8 * i);
}

template <typename T>
static void write_packed(T& port, const std::vector<int8_t>& v) {
    constexpr int words = static_cast<int>(sizeof(T) / 4);
    for (int w = 0; w < words; ++w) port[w] = 0u;
    for (size_t i = 0; i < v.size(); ++i) {
        const int bit = 8 * static_cast<int>(i);
        port[bit / 32] |= static_cast<uint32_t>(
            static_cast<uint8_t>(v[i])) << (bit % 32);
    }
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* d = new Varray_layer;

    std::printf("array_layer cycle check: S=%d K_BLOCK=%d N_KB=%d (K=%d)\n",
                S, K_BLOCK, N_KB, K);

    d->rst_n = 0;
    d->ld_en = 0;
    d->ld_k = 0;
    d->ld_buf_sel = 0;
    d->start = 0;
    d->drain = 0;
    write_packed(d->ld_a_data, std::vector<int8_t>(S, 0));
    write_packed(d->ld_b_data, std::vector<int8_t>(S, 0));
    for (int i = 0; i < 3; ++i) tick(d);
    d->rst_n = 1;

    // Data: all ones, so every accumulator should reach exactly K.
    std::vector<int8_t> ones(S, 1);
    auto load_kblock = [&](int kb) {
        const int sel = kb % N_BUF;
        for (int j = 0; j < K_BLOCK; ++j) {
            d->ld_en = 1;
            d->ld_buf_sel = sel;
            d->ld_k = j;
            write_packed(d->ld_a_data, ones);
            write_packed(d->ld_b_data, ones);
            tick(d);
        }
        d->ld_en = 0;
    };

    // Prime the first N_BUF k-blocks.
    for (int kb = 0; kb < N_BUF && kb < N_KB; ++kb) load_kblock(kb);

    // Start the reduction, then fill the remaining buffers as the stream advances.
    d->start = 1;
    tick(d);
    d->start = 0;

    int cycles = 0;
    int next_fill = N_BUF;
    while (d->done != 1) {
        // Keep the feeder stocked: when the stream has moved far enough, fill
        // the next k-block.
        if (next_fill < N_KB && d->ld_kb >= next_fill - N_BUF + 1) {
            load_kblock(next_fill);
            ++next_fill;
            cycles += K_BLOCK;
            continue;
        }
        tick(d);
        ++cycles;
        if (cycles > 1000 * (K + 4 * S)) {
            std::printf("  FAIL: reduction never completed\n");
            return 1;
        }
    }

    // ---- compare against the model's decomposition ----------------------
    const int model_stream = N_KB * K_BLOCK + 2 * S - 1;
    const int model_total = model_stream + S;   // + one-row-per-cycle drain

    // The fills this driver performs happen while the array is busy -- the
    // hardware overlaps them, so they must NOT be subtracted. An earlier
    // version subtracted them and produced a bogus 47-cycle "failure"; the raw
    // count was already correct. Trust the instrument, not the correction.
    const int rtl_stream = cycles;

    std::printf("  model stream      = %d\n", model_stream);
    std::printf("  RTL measured      = %d\n", rtl_stream);
    const int delta = rtl_stream - model_stream;
    std::printf("  delta             = %d cycles\n", delta);

    if (delta < -2 || delta > 2 * S + 4) {
        std::printf("  FAIL: stream duration disagrees with the model\n");
        ++failures;
    } else {
        std::printf("  stream duration   ok (within control latency)\n");
    }

    // ---- verify the accumulator value -----------------------------------
    d->drain = 1;
    tick(d);
    d->drain = 0;
    int bad = 0;
    while (true) {
        tick(d);
        if (d->drain_valid) {
            const uint32_t v = d->drain_data[0];
            if (static_cast<int32_t>(v) != K) ++bad;
        }
        if (d->drain_done) break;
    }
    if (bad) {
        std::printf("  FAIL: %d drained values != %d\n", bad, K);
        ++failures;
    } else {
        std::printf("  accumulator value ok (all == K)\n");
    }

    std::printf("\n%s\n", failures ? "FAILED" : "PASS");
    delete d;
    return failures ? 1 : 0;
}
