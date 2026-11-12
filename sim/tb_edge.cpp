// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// tb_edge.cpp -- measure the tiling (edge) loss on real RTL.
//
// Edge loss is the waste from padding M and N up to whole S x S tiles. It is the
// largest *unverified* term in the utilisation model (6.7% of cycles at 20
// arrays), so it needs a measurement rather than more arithmetic.
//
// The RTL has no M/N tiling of its own -- array_layer runs one S x S output
// tile -- so the tiling is performed here by the driver: loop over ceil(M/S) x
// ceil(N/S) tiles, run a reduction for each, and count total cycles. Comparing
// that against the useful MAC count gives the *measured* efficiency, edge loss
// included.
//
//     measured_eff = useful_MACs / (total_cycles * S * S)
//
// The same quantity computed from the tiling formula should match, and the gap
// between them is what the model's `edge` term claims to be.
//
// Build/run: sim/run_edge_check.py   (ARRAY_S, EDGE_M, EDGE_N, EDGE_K)

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "Varray_layer.h"
#include "verilated.h"

static constexpr int W_ACC = 32;

#ifndef P_S
#define P_S 8
#endif
#ifndef P_K_BLOCK
#define P_K_BLOCK 16
#endif
#ifndef P_M
#define P_M 20
#endif
#ifndef P_N
#define P_N 20
#endif

static constexpr int S = P_S;
static constexpr int K_BLOCK = P_K_BLOCK;
static constexpr int M = P_M;
static constexpr int N = P_N;
static constexpr int N_BUF = 3;

static int failures = 0;

static void tick(Varray_layer* d) {
    d->clk = 0;
    d->eval();
    d->clk = 1;
    d->eval();
}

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

// Run one S x S output tile: load its A-slice and B-slice, reduce, drain.
// Returns the cycles spent (load + stream + drain), which is what a real
// schedule would pay unless the load overlaps (it does not here -- this bench
// is deliberately simple and slightly pessimistic on load).
static int run_output_tile(Varray_layer* d, int m_tile, int n_tile,
                           int k_blocks) {
    const std::vector<int8_t> ones(S, 1);
    int cycles = 0;

    // Fill the first k-block before starting. NOTE: this initial load is the
    // only one that cannot overlap -- the array has nothing to do yet. A real
    // scheduler prefetches it during the previous output tile, which is what
    // cycles.py assumes. This bench does not, so it costs K_BLOCK extra per
    // tile and its efficiency is correspondingly lower. That gap is the
    // measured quantity below.
    auto load_kb = [&](int kb) {
        const int sel = kb % N_BUF;
        for (int j = 0; j < K_BLOCK; ++j) {
            d->ld_en = 1;
            d->ld_buf_sel = sel;
            d->ld_k = j;
            write_packed(d->ld_a_data, ones);
            write_packed(d->ld_b_data, ones);
            tick(d);
            ++cycles;
        }
        d->ld_en = 0;
    };

    for (int kb = 0; kb < N_BUF && kb < k_blocks; ++kb) load_kb(kb);
    d->start = 1;
    tick(d);
    ++cycles;
    d->start = 0;

    // Subsequent k-block loads ARE overlapped with the stream, which is the
    // behaviour a real host would have; only the first load is exposed.
    int next = N_BUF;
    while (d->done != 1) {
        if (next < k_blocks && d->ld_kb >= next - N_BUF + 1) {
            load_kb(next);
            ++next;
            continue;
        }
        tick(d);
        ++cycles;
        if (cycles > 1000 * (k_blocks * K_BLOCK + 8 * S)) {
            std::printf("  FAIL: tile (%d,%d) never completed\n", m_tile, n_tile);
            ++failures;
            return cycles;
        }
    }

    // Drain S rows.
    d->drain = 1;
    tick(d);
    d->drain = 0;
    ++cycles;
    while (d->drain_done != 1) {
        tick(d);
        ++cycles;
    }
    return cycles;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* d = new Varray_layer;

    const int m_tiles = (M + S - 1) / S;
    const int n_tiles = (N + S - 1) / S;
    const int k_blocks = 1;          // one k-block keeps the sim short

    std::printf("edge-loss measurement: S=%d M=%d N=%d K_BLOCK=%d\n",
                S, M, N, K_BLOCK);
    std::printf("  m_tiles=%d  n_tiles=%d  output tiles=%d\n",
                m_tiles, n_tiles, m_tiles * n_tiles);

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

    int total_cycles = 0;
    for (int mt = 0; mt < m_tiles; ++mt)
        for (int nt = 0; nt < n_tiles; ++nt)
            total_cycles += run_output_tile(d, mt, nt, k_blocks);


    // ---- measured vs predicted -------------------------------------------
    const long useful_macs = (long)M * K_BLOCK * N;
    const long padded_macs = (long)(m_tiles * S) * K_BLOCK * (n_tiles * S);
    const double measured_eff =
        (double)useful_macs / ((double)total_cycles * S * S);

    // Two schedules, both worth knowing:
    //   overlapped : cycles.py's assumption -- each tile's load hides in the
    //                previous tile's work, so a tile costs stream + drain.
    //   serialized : this bench, which loads each tile's first k-block before
    //                starting it. A real host would prefetch; this one does not.
    // The measurement must match the SERIALIZED figure. The overlapped figure is
    // what the chip would achieve with a scheduler, and the gap between them is
    // the value of that scheduler -- a real number, not a rounding error.
    const int stream = K_BLOCK + 2 * S - 1;
    const int tiles = m_tiles * n_tiles;
    const int overlapped_cycles = tiles * (stream + S);
    const int serialized_cycles = overlapped_cycles + tiles * K_BLOCK;
    const int model_cycles = serialized_cycles;
    const double model_eff =
        (double)useful_macs / ((double)model_cycles * S * S);
    const double overlapped_eff =
        (double)useful_macs / ((double)overlapped_cycles * S * S);

    std::printf("\n  useful MACs                 %ld\n", useful_macs);
    std::printf("  padded MACs (whole tiles)   %ld\n", padded_macs);
    std::printf("  padding waste               %.1f%%\n",
                100.0 * (padded_macs - useful_macs) / padded_macs);
    std::printf("\n  cycles measured             %d  (serialized load)\n",
                total_cycles);
    std::printf("  predicted, serialized load  %d\n", serialized_cycles);
    std::printf("  predicted, overlapped load  %d\n", overlapped_cycles);
    std::printf("  delta                       %d\n", total_cycles - model_cycles);
    std::printf("\n  measured efficiency         %.1f%%\n", measured_eff * 100);
    std::printf("  predicted (serialized)      %.1f%%\n", model_eff * 100);
    std::printf("  predicted (overlapped)      %.1f%%  <- what a scheduler buys\n",
                overlapped_eff * 100);

    // The model must predict total cycles to within the per-tile control
    // latency, which is a constant 3 cycles: register `start`, detect `done`,
    // detect `drain_done`. Measured at 3/tile across every configuration tried;
    // it must scale with tile count, not with tile *size*, or the per-tile
    // accounting in cycles.py would drift.
    const int control_per_tile = 3;
    const int slack = control_per_tile * m_tiles * n_tiles + 4;
    if (total_cycles - model_cycles > slack ||
        model_cycles - total_cycles > slack) {
        std::printf("\n  FAIL: cycle count disagrees with the model by > %d\n",
                    slack);
        ++failures;
    } else {
        const double per_tile =
            (double)(total_cycles - model_cycles) / (m_tiles * n_tiles);
        std::printf("\n  cycle count matches the model (within %d)\n", slack);
        std::printf("  control overhead per tile   %.1f cycles (expect 3)\n",
                    per_tile);
    }

    std::printf("\n%s\n", failures ? "FAILED" : "PASS");
    delete d;
    return failures ? 1 : 0;
}
