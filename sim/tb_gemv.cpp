// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// tb_gemv.cpp -- verify the GEMV split at the real array size.
//
// Runs only on b3: S=128 needs >22 GB to verilate and the local box has ~30 GB
// total with none free. Same reason the S=128 array check lives there.
//
// What it proves that the small cocotb benches cannot:
//
//   1. CORRECTNESS at realistic proportions. The segment width SEG = K/R and
//      the S-wide activation broadcast only have their real relationship at
//      S=128, K_BLOCK=256 -- at S=4 almost anything passes.
//   2. THE TIMING CLAIM. Stream length is N_KB*SEG + 2S-1, so R=2 should be
//      ~3.3x shorter than the k-blocked baseline. That number is the whole
//      reason the datapath exists, and it has never been measured at size.
//
// Build: sim/run_gemv_b3.py   (ARRAY_S, K_BLOCK, N_KB, R_SPLIT)

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "Varray_layer.h"
#include "verilated.h"

static constexpr int W_ACC = 32;

#ifndef P_S
#define P_S 128
#endif
#ifndef P_K_BLOCK
#define P_K_BLOCK 256
#endif
#ifndef P_N_KB
#define P_N_KB 10
#endif
#ifndef P_R_SPLIT
#define P_R_SPLIT 2
#endif
#ifndef P_LD_WAYS
#define P_LD_WAYS 1
#endif

static constexpr int S = P_S;
static constexpr int K_BLOCK = P_K_BLOCK;
static constexpr int N_KB = P_N_KB;
static constexpr int R_SPLIT = P_R_SPLIT;
static constexpr int LD_WAYS = P_LD_WAYS;
static constexpr int K = N_KB * K_BLOCK;
static constexpr int N_BUF = 3;

static int failures = 0;

static void tick(Varray_layer* d) {
    d->clk = 0;
    d->eval();
    d->clk = 1;
    d->eval();
}

// Byte-packed operand write, same two-overload approach as tb_array.cpp:
// S<=8 exposes a 64-bit scalar, larger S a VlWide.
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

    std::printf("GEMV check: S=%d K_BLOCK=%d N_KB=%d R_SPLIT=%d (K=%d)\n",
                S, K_BLOCK, N_KB, R_SPLIT, K);

    // ---- operands -------------------------------------------------------
    // A is ONE activation vector, shared by every segment: row 0 of the A
    // buffer holds A[k], the other rows are unused in GEMV mode.
    // B is per column: b[c][k].
    // Small signed values keep int32 exact for a K of a few thousand.
    std::vector<int8_t> a_flat(static_cast<size_t>(S) * K);
    std::vector<int8_t> b_flat(static_cast<size_t>(S) * K);
    for (int k = 0; k < K; ++k) {
        const int8_t av = static_cast<int8_t>((k * 7) % 15 - 7);
        for (int r = 0; r < S; ++r)
            a_flat[r * K + k] = (r == 0) ? av : 0;
        for (int c = 0; c < S; ++c)
            b_flat[c * K + k] = static_cast<int8_t>((k * 3 + c * 5) % 13 - 6);
    }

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

    // ---- load every k-block up front (this bench does not refill) --------
    // N_KB must not exceed N_BUF: this bench preloads and never refills, so a
    // tenth k-block into three buffers silently overwrites and the feeder then
    // streams the wrong data. The first S=128 run did exactly that and came
    // back with the right cycle count (1535) and every value wrong -- a
    // failure mode that looks like an RTL bug and is not.
    if (N_KB > N_BUF) {
        std::printf("\n  SKIP: N_KB=%d > N_BUF=%d; this bench preloads and "
                    "does not refill.\n", N_KB, N_BUF);
        std::printf("  Use N_KB <= %d, or extend the bench with a live "
                    "loader.\n\n", N_BUF);
        delete d;
        return 2;
    }
    // LD_WAYS consecutive indices per cycle. Lane (w*S + bank) carries index
    // ld_k+w for that bank, matching tile_sram's layout. ld_k must be
    // word-aligned, which stepping by LD_WAYS guarantees.
    int fill_cycles = 0;
    for (int kb = 0; kb < N_KB; ++kb) {
        const int sel = kb % N_BUF;
        for (int k = 0; k < K_BLOCK; k += LD_WAYS) {
            d->ld_en = 1;
            d->ld_buf_sel = sel;
            d->ld_k = k;
            std::vector<int8_t> av(S * LD_WAYS), bv(S * LD_WAYS);
            for (int w = 0; w < LD_WAYS; ++w)
                for (int r = 0; r < S; ++r)
                    av[w * S + r] = a_flat[r * K + kb * K_BLOCK + k + w];
            for (int w = 0; w < LD_WAYS; ++w)
                for (int c = 0; c < S; ++c)
                    bv[w * S + c] = b_flat[c * K + kb * K_BLOCK + k + w];
            write_packed(d->ld_a_data, av);
            write_packed(d->ld_b_data, bv);
            tick(d);
            ++fill_cycles;
        }
    }
    d->ld_en = 0;

    // ---- stream ----------------------------------------------------------
    d->start = 1;
    tick(d);
    d->start = 0;

    int stream_cycles = 0;
    while (d->busy != 1) tick(d);          // wait for `running`
    while (d->busy == 1) {
        tick(d);
        ++stream_cycles;
        if (stream_cycles > 1000 * (K + 8 * S)) {
            std::printf("  FAIL: stream never finished\n");
            delete d;
            return 1;
        }
    }

    const int expect_stream = (R_SPLIT == 1)
        ? N_KB * K_BLOCK + 2 * S - 1
        : K / R_SPLIT + 2 * S - 1;
    // The baseline this decision is measured against: a k-blocked schedule
    // pays a 2S-1 fill per output tile.
    const int kblocked = N_KB * (K_BLOCK + 2 * S - 1);

    std::printf("\n  fill cycles          %d  (%d indices / %d per cycle)\n",
                fill_cycles, K, LD_WAYS);
    std::printf("  stream cycles        %d\n", stream_cycles);
    std::printf("  expected (K/R+2S-1)  %d\n", expect_stream);
    std::printf("  k-blocked baseline   %d  -> %.2fx\n",
                kblocked, static_cast<double>(kblocked) / expect_stream);

    if (std::abs(stream_cycles - expect_stream) > 3) {
        std::printf("\n  FAIL: stream length off by %d\n",
                    stream_cycles - expect_stream);
        ++failures;
    }

    // ---- drain and check the reduced row ---------------------------------
    // GEMV output is ONE row of S values: out[c] = sum_k A[k] * B[c][k].
    d->drain = 1;
    tick(d);
    d->drain = 0;

    std::vector<int64_t> got(S, 0);
    bool have_row = false;
    // drain_data is W_ACC*S bits, exposed by Verilator as VlWide: one 32-bit
    // word per accumulator. Column c's value is therefore word c, not a
    // bit-slice of word 0 -- getting that wrong reads column 0 S times and
    // makes every other column look identical.
    const int words = static_cast<int>(sizeof(d->drain_data) / 4);
    for (int i = 0; i < 4 * R_SPLIT + 16; ++i) {
        tick(d);
        if (d->drain_valid == 1) {
            for (int c = 0; c < S && c < words; ++c) {
                got[c] = static_cast<int32_t>(d->drain_data[c]);
            }
            have_row = true;
        }
        if (d->drain_done == 1) break;
    }

    if (!have_row) {
        std::printf("\n  FAIL: no reduced row emitted\n");
        ++failures;
    } else {
        int bad = 0;
        for (int c = 0; c < S; ++c) {
            int64_t want = 0;
            for (int k = 0; k < K; ++k)
                want += static_cast<int64_t>(a_flat[k]) * b_flat[c * K + k];
            if (got[c] != want) {
                if (bad < 4)
                    std::printf("  FAIL col %d: got %lld want %lld\n", c,
                                static_cast<long long>(got[c]),
                                static_cast<long long>(want));
                ++bad;
            }
        }
        std::printf("\n  reduced row: %s (%d/%d columns correct)\n",
                    bad ? "WRONG" : "exact", S - bad, S);
        if (bad) ++failures;
    }

    std::printf("\n%s\n", failures ? "FAILED" : "PASS");
    delete d;
    return failures ? 1 : 0;
}
