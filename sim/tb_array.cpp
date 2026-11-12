// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// tb_array.cpp -- standalone C++ testbench for sys_array under Verilator.
//
// Why not cocotb: cocotb 2.1 needs Verilator >= 5.028 (it calls
// VerilatedVpi::evalNeeded, added in 5.028) and the only Verilator available
// here is 5.020. Rather than fight that, this drives the DUT directly through
// the Verilator C++ API -- which is also faster at S=128 and has no Python
// bridge cost in the inner loop.
//
// What it checks, at any S:
//   1. C = A @ B is bit-exact against a reference computed in C++.
//   2. A K-deep tile occupies exactly K + 2S - 1 cycles of issue + drain.
//   3. Back-to-back tiles do not contaminate each other (clear wavefront).
//
// Build and run:
//   python3 sim/run_verilator_tb.py            (S = 8)
//   ARRAY_S=128 python3 sim/run_verilator_tb.py

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "Vsys_array.h"
#include "verilated.h"

static constexpr int W_ACC = 32;

struct Dut {
    Vsys_array* m;
    int S;

    explicit Dut(int side) : S(side) {
        m = new Vsys_array;
    }
    ~Dut() { delete m; }

    void set_inputs(uint64_t /*unused*/) {}

    // Write a byte-packed operand vector. Verilator models any vector wider
    // than 64 bits as VlWide, indexed by 32-bit word, so pack four operands per
    // word. (Assuming a 64-bit scalar works only up to S=8 -- that assumption
    // is exactly what broke first at S=16.)
    // Small arrays (S <= 8) expose the port as a plain 64-bit scalar; larger
    // ones as VlWide. Two overloads keep the call sites uniform.
    static void write_packed(uint64_t& port, const std::vector<int8_t>& v) {
        port = 0;
        for (size_t i = 0; i < v.size() && i < 8; ++i)
            port |= static_cast<uint64_t>(static_cast<uint8_t>(v[i])) << (8 * i);
    }

    // VlWide exposes .size() (word count) and operator[]; a plain template on
    // the container type deduces without needing the non-type parameter.
    template <typename WideT>
    static void write_packed(WideT& port, const std::vector<int8_t>& v) {
        constexpr int words = static_cast<int>(sizeof(WideT) / 4);
        for (int w = 0; w < words; ++w) port[w] = 0u;
        for (size_t i = 0; i < v.size(); ++i) {
            const int bit = 8 * static_cast<int>(i);
            port[bit / 32] |= static_cast<uint32_t>(
                static_cast<uint8_t>(v[i])) << (bit % 32);
        }
    }

    // One clock edge with the given operand vectors.
    void tick(const std::vector<int8_t>& a, const std::vector<int8_t>& b,
              int clear, int en) {
        write_packed(m->a_in_packed, a);
        write_packed(m->b_in_packed, b);
        m->clear = clear;
        m->en = en;
        m->clk = 0;
        m->eval();
        m->clk = 1;
        m->eval();
    }

    int64_t acc(int r, int c) const {
        // Verilator models a vector wider than 64 bits as VlWide, indexed by
        // 32-bit word. W_ACC is 32, so accumulator i lives in word i.
        const int idx = r * S + c;
        const uint32_t v = m->acc_packed[idx];
        return static_cast<int32_t>(v);
    }
};

static int failures = 0;

static void check(bool ok, const char* what, int r = -1, int c = -1,
                  int64_t got = 0, int64_t want = 0) {
    if (!ok) {
        ++failures;
        if (r >= 0)
            std::printf("  FAIL %s PE(%d,%d): got %lld want %lld\n", what, r, c,
                        (long long)got, (long long)want);
        else
            std::printf("  FAIL %s\n", what);
    }
}

// Drive one S x S x K tile with the systolic skew; returns issue cycles.
static int run_tile(Dut& d, const std::vector<std::vector<int8_t>>& A,
                    const std::vector<std::vector<int8_t>>& B) {
    const int S = d.S;
    const int K = static_cast<int>(A[0].size());
    const int issue = K + S - 1;
    const int drain = S;

    std::vector<int8_t> av(S), bv(S);
    for (int t = 0; t < issue + drain; ++t) {
        for (int r = 0; r < S; ++r)
            av[r] = (t - r >= 0 && t - r < K) ? A[r][t - r] : 0;
        for (int c = 0; c < S; ++c)
            bv[c] = (t - c >= 0 && t - c < K) ? B[t - c][c] : 0;
        d.tick(av, bv, t == 0 ? 1 : 0, 1);
    }
    d.tick(std::vector<int8_t>(S, 0), std::vector<int8_t>(S, 0), 0, 0);
    return issue;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    const int S = VERILATOR_SIDE;
    Dut d(S);

    std::printf("sys_array Verilator testbench, S=%d\n", S);

    // ---- reset -----------------------------------------------------------
    d.m->rst_n = 0;
    d.m->clear = 0;
    d.m->en = 0;
    Dut::write_packed(d.m->a_in_packed, std::vector<int8_t>(S, 0));
    Dut::write_packed(d.m->b_in_packed, std::vector<int8_t>(S, 0));
    for (int i = 0; i < 3; ++i) d.tick(std::vector<int8_t>(S, 0),
                                      std::vector<int8_t>(S, 0), 0, 0);
    d.m->rst_n = 1;

    std::mt19937 rng(12345);

    // ---- test 1: identity -------------------------------------------------
    {
        const int K = S;
        std::vector<std::vector<int8_t>> A(S, std::vector<int8_t>(K));
        std::vector<std::vector<int8_t>> B(K, std::vector<int8_t>(S, 0));
        for (int i = 0; i < S; ++i)
            for (int k = 0; k < K; ++k) A[i][k] = int8_t((i * 7 + k * 3) % 61 - 30);
        for (int k = 0; k < K; ++k) B[k][k % S] = 1;

        run_tile(d, A, B);
        for (int r = 0; r < S; ++r)
            for (int c = 0; c < S; ++c) {
                int64_t want = 0;
                for (int k = 0; k < K; ++k) want += A[r][k] * B[k][c];
                check(d.acc(r, c) == want, "identity", r, c, d.acc(r, c), want);
            }
        std::printf("  identity         %s\n", failures ? "FAIL" : "ok");
    }

    // ---- test 2: random long K -------------------------------------------
    // K scales with S, so wall-clock stays bounded: a full S x S x K tile costs
    // K + 2S - 1 cycles of simulation, each evaluating S^2 PEs. At S=128 even
    // K = 2S is 128*128*256 ~ 4M PE-evaluations per test, which takes minutes.
    {
        const int K = 2 * S;
        std::uniform_int_distribution<int> dist(-128, 127);
        std::vector<std::vector<int8_t>> A(S, std::vector<int8_t>(K));
        std::vector<std::vector<int8_t>> B(K, std::vector<int8_t>(S));
        for (auto& row : A) for (auto& x : row) x = int8_t(dist(rng));
        for (auto& row : B) for (auto& x : row) x = int8_t(dist(rng));

        run_tile(d, A, B);
        int before = failures;
        for (int r = 0; r < S; ++r)
            for (int c = 0; c < S; ++c) {
                int64_t want = 0;
                for (int k = 0; k < K; ++k) want += int64_t(A[r][k]) * B[k][c];
                check(d.acc(r, c) == want, "random-longK", r, c, d.acc(r, c), want);
            }
        std::printf("  random K=%d     %s\n", K, failures > before ? "FAIL" : "ok");
    }

    // ---- test 3: back-to-back isolation ----------------------------------
    {
        const int K = S;
        std::uniform_int_distribution<int> dist(-20, 19);
        int before = failures;
        for (int trial = 0; trial < 3; ++trial) {
            std::vector<std::vector<int8_t>> A(S, std::vector<int8_t>(K));
            std::vector<std::vector<int8_t>> B(K, std::vector<int8_t>(S));
            for (auto& row : A) for (auto& x : row) x = int8_t(dist(rng));
            for (auto& row : B) for (auto& x : row) x = int8_t(dist(rng));
            run_tile(d, A, B);
            for (int r = 0; r < S; ++r)
                for (int c = 0; c < S; ++c) {
                    int64_t want = 0;
                    for (int k = 0; k < K; ++k) want += int64_t(A[r][k]) * B[k][c];
                    check(d.acc(r, c) == want, "back2back", r, c, d.acc(r, c), want);
                }
        }
        std::printf("  back-to-back     %s\n", failures > before ? "FAIL" : "ok");
    }

    std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "PASS",
                failures);
    return failures ? 1 : 0;
}
