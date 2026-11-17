PY ?= python3
PYTEST ?= $(PY) -m pytest

.PHONY: help budget area power cycles cycles-check edge-check sram-check timing sram-audit cache chain devmem capacity tps compete soc ladder hbm4 buy dp prefill gemv tma next accuracy fp4-scale fp4-exp fp4-l2 fp4-exp-ded synth synth-sky130 sim sim-tile sim-layer sim-reduce sim-gemv sim-gemv-e2e sim-ldways sim-abroadcast sim-multi sim-loader sim-chain sim-tiles sim-cache sim-cached sim-vl sim-vl-128 sim-fp4-pe sim-fp4-block sim-fp4-array sim-fp4-sram sim-fp4-layer sim-fp4-layer-gemv sim-fp4-gemv sim-all json test lint clean

help:
	@echo "infchip — stage 0 (model + spec)"
	@echo ""
	@echo "  make budget   memory floor derivation"
	@echo "  make area     area, power, cost"
	@echo "  make power    alias for make area"
	@echo "  make cycles   cycle-level model (stage 1)"
	@echo "  make cycles-check  measure RTL cycles vs the model (the closed loop)"
	@echo "  make edge-check  measure tiling (edge) loss on RTL"
	@echo "  make sram-check  measure SRAM bandwidth stalls on RTL"
	@echo "  make timing   critical-path depth from PE to whole layer, and the clock"
	@echo "  make sram-audit  SRAM capacity / area / bandwidth / shape"
	@echo "  make cache    two-level memory: roles, latency, what is missing"
	@echo "  make chain    L1 -> L2 -> DRAM -> DMA -> host, end to end"
	@echo "  make devmem   device DRAM scaling: what 1 TB would cost"
	@echo "  make capacity the 128 GB decision: what it does and does not buy"
	@echo "  make tps      single-stream 200 tok/s: routes and costs"
	@echo "  make compete  position vs B300: differentiate or approach?"
	@echo "  make soc      HBM-on-SoC: package, BOM, and what it does not fix"
	@echo "  make ladder   memory technologies: is anything faster than HBM?"
	@echo "  make hbm4     HBM4 capacity: stack density vs PHY count"
	@echo "  make buy      buy vs build: what is yours in an HBM package"
	@echo "  make dp       HBM4E design point: what the memory decision flips"
	@echo "  make prefill  prefill TTFT and image latency at the design point"
	@echo "  make gemv     GEMV datapath: gain, and the port-width wall"
	@echo "  make tma      TMA-style load acceleration: what applies"
	@echo "  make next     what to build next, ranked against one measure"
	@echo "  make accuracy does 4-bit hold? quantised GEMM vs the exact one"
	@echo "  make fp4-scale how the FP4 block exponent reaches the array"
	@echo "  make fp4-exp   does the block exponent really need 8 bits?"
	@echo "  make fp4-l2    does FP4 still buy §1e's L2 rate, with the exponent?"
	@echo "  make fp4-exp-ded  can the loader derive the exponent? No."
	@echo "  make synth    Yosys synthesis: cell counts, MAC-area check"
	@echo "  make synth-sky130  same, with real Sky130 cell areas"
	@echo "  make sim      systolic-array RTL testbench (S=8)"
	@echo "  make sim-tile array + SRAM feeder testbench"
	@echo "  make sim-layer gapless multi-k reduction testbench"
	@echo "  make sim-reduce GEMV R-way reduction (R=1/2/4)"
	@echo "  make sim-gemv GEMV feeder K-split (R=1/2/4)"
	@echo "  make sim-gemv-e2e  GEMV through array_layer (one output row)"
	@echo "  make sim-ldways  multi-index load port (LD_WAYS=1/2/4)"
	@echo "  make sim-abroadcast  A fanout: one fetch, N consumers, lockstep"
	@echo "  make sim-multi  N arrays: shared A, per-array B, lockstep"
	@echo "  make sim-loader L2->array loader: sequencing + triple buffering"
	@echo "  make sim-chain  the whole chain: L2 -> loader -> arrays, end to end"
	@echo "  make sim-tiles  a whole layer: every output tile, in sequence"
	@echo "  make sim-cache  L2 hit rate in RTL, against the model's prediction"
	@echo "  make sim-cached the chain reading through a real memory level"
	@echo "  make gemv-b3  S=128 GEMV on b3 (needs 62 GB to verilate)"
	@echo "  make sim-fp4-pe  FP4 e2m1 PE, bit-exact against precision.py"
	@echo "  make sim-fp4-block  the block boundary: does the rescale cost cycles?"
	@echo "  make sim-fp4-array  the FP4 mesh: skew + per-operand block exponents"
	@echo "  make sim-fp4-sram  the FP4 feeder port: nibble-packed words"
	@echo "  make sim-fp4-layer the FP4 reduction end to end: feeder -> mesh -> drain"
	@echo "  make sim-fp4-gemv the FP4 mesh in GEMV mode: R disjoint k-chunks"
	@echo "  make sim-fp4-layer-gemv  FP4 GEMV end to end -> one reduced row"
	@echo "  make sim-vl   Verilator C++ bench (S=8, scales to 128)"
	@echo "  make sim-all  all RTL testbenches"
	@echo "  make json     both reports, plus machine-readable JSON"
	@echo "  make test     run the pytest suite"
	@echo "  make lint     python syntax check"
	@echo "  make clean    remove build output"

budget:
	$(PY) -m model.budget

area:
	$(PY) -m model.area_power

power: area

cycles:
	$(PY) -m model.cycles_report

sim:
	$(PY) sim/run_sim.py

sim-tile:
	TOP=array_tile $(PY) sim/run_sim.py

sim-layer:
	TOP=array_layer K_BLOCK=16 N_KB=3 $(PY) sim/run_sim.py

# GEMV reduction: R=1 must be free, R=2/4 must sum the partial rows exactly.
sim-reduce:
	TOP=gemv_reduce TEST_MODULE=test_gemv_reduce R_SPLIT=1 $(PY) sim/run_sim.py
	TOP=gemv_reduce TEST_MODULE=test_gemv_reduce R_SPLIT=2 $(PY) sim/run_sim.py
	TOP=gemv_reduce TEST_MODULE=test_gemv_reduce R_SPLIT=4 $(PY) sim/run_sim.py

# GEMV feeder: K split across segments. R=1 must reproduce the skew exactly.
sim-gemv:
	TOP=tile_sram TEST_MODULE=test_tile_sram_gemv R_SPLIT=1 ARRAY_S=8 K_BLOCK=32 N_KB=3 $(PY) sim/run_sim.py
	TOP=tile_sram TEST_MODULE=test_tile_sram_gemv R_SPLIT=2 ARRAY_S=8 K_BLOCK=32 N_KB=3 $(PY) sim/run_sim.py
	TOP=tile_sram TEST_MODULE=test_tile_sram_gemv R_SPLIT=4 ARRAY_S=8 K_BLOCK=32 N_KB=3 $(PY) sim/run_sim.py

# The FP4 e2m1 PE, checked bit-exact against model/precision.py.
#
# Not `sim-all`: this is the first bench whose golden model is the numeric
# contract rather than a second transcription of it, and it is the one that
# decides whether the other benches keep their `==` assertions.
sim-fp4-pe:
	TOP=fp4_pe TEST_MODULE=test_fp4_pe $(PY) sim/run_sim.py

# The block boundary: does the microscaling rescale cost cycles?
#
# The claim under test is narrow. §4d measured that the rescale's accuracy cost
# is only truncation and that >=12 fractional bits makes it free; §4e cut the
# state to two accumulators. This bench settles the cycle cost, and the answer
# is ONE drain at the end of a row -- not one cycle per block boundary.
#
# The sweep is not decoration: F_BITS is the parameter §4d's measurement sets,
# so a bench that only ran at the default would not check that it is wired.
sim-fp4-block:
	TOP=fp4_pe_block TEST_MODULE=test_fp4_pe_block F_BITS=4 $(PY) sim/run_sim.py
	TOP=fp4_pe_block TEST_MODULE=test_fp4_pe_block F_BITS=8 $(PY) sim/run_sim.py
	TOP=fp4_pe_block TEST_MODULE=test_fp4_pe_block F_BITS=12 $(PY) sim/run_sim.py
	TOP=fp4_pe_block TEST_MODULE=test_fp4_pe_block F_BITS=16 $(PY) sim/run_sim.py

# The whole FP4 mesh: the first bench where SKEW meets BLOCK SCALING.
#
# It is also the reason the block exponent travels the mesh rather than being
# broadcast. At S=128 the skew is 2S-2 = 254 cycles -- eight microscaling
# blocks -- so PE(0,0) is seven blocks ahead of PE(127,127) and a broadcast
# exponent is simply wrong.
#
# Three sizes on purpose: S=4 passes a bug that S=8 exposes, so a single size
# is not a test. (Found exactly that: b_exp_v was a wire while b_v was a
# register, so B's exponent arrived r cycles early.)
# The FP4 mesh in GEMV mode: R rows hold DISJOINT k-chunks of one output row.
#
# This is the mode the 4-bit project exists for -- hbm4-design-point §1e: R=2
# doubles the array ceiling and was affordable only once the weights halved. So
# it is the mode that most needs a bench.
#
# A separate file from the GEMM benches because the two drive OPPOSITE shapes:
# GEMM gives each row its own A and flows it right, GEMV broadcasts one A across
# a segment's columns. Driving one at the other produces a confident wrong
# answer, and the GEMM file's three tests reported exactly that until they were
# gated off.
sim-fp4-gemv:
	TOP=fp4_array TEST_MODULE=test_fp4_array_gemv ARRAY_S=4 R_SPLIT=2 F_BITS=12 $(PY) sim/run_sim.py
	TOP=fp4_array TEST_MODULE=test_fp4_array_gemv ARRAY_S=8 R_SPLIT=2 F_BITS=12 $(PY) sim/run_sim.py
	TOP=fp4_array TEST_MODULE=test_fp4_array_gemv ARRAY_S=4 R_SPLIT=4 F_BITS=12 $(PY) sim/run_sim.py
	TOP=fp4_array TEST_MODULE=test_fp4_array_gemv ARRAY_S=8 R_SPLIT=4 F_BITS=12 $(PY) sim/run_sim.py

sim-fp4-array:
	TOP=fp4_array TEST_MODULE=test_fp4_array ARRAY_S=4 F_BITS=12 $(PY) sim/run_sim.py
	TOP=fp4_array TEST_MODULE=test_fp4_array ARRAY_S=8 F_BITS=12 $(PY) sim/run_sim.py
	TOP=fp4_array TEST_MODULE=test_fp4_array ARRAY_S=16 F_BITS=12 $(PY) sim/run_sim.py

# The FP4 feeder port: a word holds 2*LD_WAYS four-bit codes, not LD_WAYS bytes.
#
# Every other bench runs DATA_W=8 and all of them still pass after the parameter
# went in, so the int8 path is bit-identical. This covers what those benches
# cannot see: nibble packing, and code fidelity on the eight negative e2m1
# codes (code 1000 is -0.0, not -8 as two's complement would read it).
sim-fp4-sram:
	TOP=tile_sram TEST_MODULE=test_tile_sram_fp4 ARRAY_S=4 K_BLOCK=16 N_KB=1 LD_WAYS=2 DATA_W=4 $(PY) sim/run_sim.py
	TOP=tile_sram TEST_MODULE=test_tile_sram_fp4 ARRAY_S=4 K_BLOCK=16 N_KB=1 LD_WAYS=1 DATA_W=4 $(PY) sim/run_sim.py
	TOP=tile_sram TEST_MODULE=test_tile_sram_fp4 ARRAY_S=8 K_BLOCK=16 N_KB=1 LD_WAYS=2 DATA_W=4 $(PY) sim/run_sim.py
	TOP=tile_sram TEST_MODULE=test_tile_sram_fp4 ARRAY_S=4 K_BLOCK=32 N_KB=1 LD_WAYS=2 DATA_W=4 $(PY) sim/run_sim.py

# The FP4 reduction END TO END: feeder -> mesh -> drain. Every other FP4 bench
# drove its DUT by hand; this is the composition check, and the only place a bug
# in the INTERACTION of the five interfaces can show up. It found two.
sim-fp4-layer:
	TOP=fp4_layer TEST_MODULE=test_fp4_layer ARRAY_S=4 K_BLOCK=16 N_KB=1 M_BLOCK=4 F_BITS=12 $(PY) sim/run_sim.py
	TOP=fp4_layer TEST_MODULE=test_fp4_layer ARRAY_S=4 K_BLOCK=16 N_KB=1 M_BLOCK=8 F_BITS=12 $(PY) sim/run_sim.py
	TOP=fp4_layer TEST_MODULE=test_fp4_layer ARRAY_S=4 K_BLOCK=32 N_KB=1 M_BLOCK=4 F_BITS=12 $(PY) sim/run_sim.py
	TOP=fp4_layer TEST_MODULE=test_fp4_layer ARRAY_S=8 K_BLOCK=16 N_KB=1 M_BLOCK=4 F_BITS=12 $(PY) sim/run_sim.py
	TOP=fp4_layer TEST_MODULE=test_fp4_layer ARRAY_S=4 K_BLOCK=16 N_KB=1 M_BLOCK=4 LD_WAYS=2 F_BITS=12 $(PY) sim/run_sim.py

# The FP4 reduction in GEMV mode, end to end: feeder -> mesh -> gemv_reduce.
# R partial rows must add back to ONE full-K row. This is the shape the 4-bit
# project exists for (hbm4-design-point §1e), and it is the only shape where
# four separate bugs in fp4_layer are visible at all.
sim-fp4-layer-gemv:
	TOP=fp4_layer TEST_MODULE=test_fp4_layer_gemv ARRAY_S=4 K_BLOCK=16 N_KB=1 M_BLOCK=8 R_SPLIT=2 F_BITS=12 $(PY) sim/run_sim.py
	TOP=fp4_layer TEST_MODULE=test_fp4_layer_gemv ARRAY_S=8 K_BLOCK=32 N_KB=1 M_BLOCK=8 R_SPLIT=2 F_BITS=12 $(PY) sim/run_sim.py
	TOP=fp4_layer TEST_MODULE=test_fp4_layer_gemv ARRAY_S=4 K_BLOCK=16 N_KB=1 M_BLOCK=4 R_SPLIT=4 F_BITS=12 $(PY) sim/run_sim.py
	TOP=fp4_layer TEST_MODULE=test_fp4_layer_gemv ARRAY_S=8 K_BLOCK=32 N_KB=1 M_BLOCK=8 R_SPLIT=4 F_BITS=12 $(PY) sim/run_sim.py

# The whole GEMV chain, one output row instead of S rows.
sim-gemv-e2e:
	TOP=array_layer TEST_MODULE=test_array_layer_gemv R_SPLIT=2 ARRAY_S=8 K_BLOCK=32 N_KB=3 $(PY) sim/run_sim.py
	TOP=array_layer TEST_MODULE=test_array_layer_gemv R_SPLIT=4 ARRAY_S=8 K_BLOCK=32 N_KB=3 $(PY) sim/run_sim.py

# S=128 needs >22 GB to verilate; the local box cannot. Runs over ssh.
# The wide load port: one cycle carries LD_WAYS reduction indices, halving the
# fill time. No extra storage -- the words get wider, not more numerous.
sim-ldways:
	TOP=tile_sram TEST_MODULE=test_tile_sram_ldways LD_WAYS=1 ARRAY_S=4 K_BLOCK=16 N_KB=2 $(PY) sim/run_sim.py
	TOP=tile_sram TEST_MODULE=test_tile_sram_ldways LD_WAYS=2 ARRAY_S=4 K_BLOCK=16 N_KB=2 $(PY) sim/run_sim.py
	TOP=tile_sram TEST_MODULE=test_tile_sram_ldways LD_WAYS=4 ARRAY_S=4 K_BLOCK=16 N_KB=2 $(PY) sim/run_sim.py
	TOP=tile_sram TEST_MODULE=test_tile_sram_gemv LD_WAYS=2 R_SPLIT=2 ARRAY_S=8 K_BLOCK=32 N_KB=3 $(PY) sim/run_sim.py

# A-broadcast: every array splits N and needs the SAME activation vector.
# Fetching it per array costs 28x the L2 read bandwidth it should.
sim-abroadcast:
	TOP=a_broadcast TEST_MODULE=test_a_broadcast N_ARR=4 ARRAY_S=4 $(PY) sim/run_sim.py
	TOP=a_broadcast TEST_MODULE=test_a_broadcast N_ARR=8 ARRAY_S=4 $(PY) sim/run_sim.py
	TOP=a_broadcast TEST_MODULE=test_a_broadcast N_ARR=4 ARRAY_S=8 LD_WAYS=2 $(PY) sim/run_sim.py

# The first multi-array assembly: arrays split N, share one A stream.
sim-multi:
	TOP=multi_array TEST_MODULE=test_multi_array ARRAY_S=4 N_ARR=2 K_BLOCK=16 N_KB=2 $(PY) sim/run_sim.py
	TOP=multi_array TEST_MODULE=test_multi_array ARRAY_S=4 N_ARR=4 K_BLOCK=16 N_KB=2 $(PY) sim/run_sim.py
	TOP=multi_array TEST_MODULE=test_multi_array ARRAY_S=8 N_ARR=2 K_BLOCK=16 N_KB=2 $(PY) sim/run_sim.py
	TOP=multi_array TEST_MODULE=test_multi_array ARRAY_S=8 N_ARR=2 R_SPLIT=2 K_BLOCK=16 N_KB=2 $(PY) sim/run_sim.py

# The loader that turned a hand-driven bench into a chip: it sequences k-blocks
# into the feeder's triple buffer, two k-blocks ahead of the stream.
sim-loader:
	TOP=l2_loader TEST_MODULE=test_l2_loader ARRAY_S=4 K_BLOCK=16 N_KB=2 N_ARR=2 $(PY) sim/run_sim.py
	TOP=l2_loader TEST_MODULE=test_l2_loader ARRAY_S=8 K_BLOCK=32 N_KB=3 N_ARR=2 LD_WAYS=2 $(PY) sim/run_sim.py
	TOP=l2_loader TEST_MODULE=test_l2_loader ARRAY_S=8 K_BLOCK=32 N_KB=4 N_ARR=2 LD_WAYS=2 $(PY) sim/run_sim.py
	TOP=l2_loader TEST_MODULE=test_l2_loader ARRAY_S=8 K_BLOCK=64 N_KB=8 N_ARR=2 LD_WAYS=2 $(PY) sim/run_sim.py

# The whole chain. This is the first test where nothing is hand-driven: the
# loader sequences every k-block and the arrays stall when it falls behind.
sim-chain:
	TOP=l2_chain TEST_MODULE=test_l2_chain ARRAY_S=4 K_BLOCK=16 N_KB=3 N_ARR=2 $(PY) sim/run_sim.py
	TOP=l2_chain TEST_MODULE=test_l2_chain ARRAY_S=8 K_BLOCK=32 N_KB=3 N_ARR=2 LD_WAYS=2 $(PY) sim/run_sim.py
	TOP=l2_chain TEST_MODULE=test_l2_chain ARRAY_S=8 K_BLOCK=32 N_KB=4 N_ARR=2 LD_WAYS=2 $(PY) sim/run_sim.py
	TOP=l2_chain TEST_MODULE=test_l2_chain ARRAY_S=4 K_BLOCK=16 N_KB=3 N_ARR=4 LD_WAYS=2 $(PY) sim/run_sim.py
	# GEMV (batch-1 decode) through the whole chain. R_SPLIT was plumbed
	# through l2_chain from the start and never exercised at this level.
	TOP=l2_chain TEST_MODULE=test_l2_chain ARRAY_S=4 K_BLOCK=16 N_KB=2 N_ARR=2 R_SPLIT=2 $(PY) sim/run_sim.py
	# The split only pays when the load port is at least as wide as the split.
	# Both rows are kept: the fed one must not starve, the unfed one must.
	#   R=2 W=2  83 cycles (1.77x over R=1 W=1's 147)
	#   R=2 W=1 130 cycles with starve=31 -- the split present but unfed
	TOP=l2_chain TEST_MODULE=test_l2_chain ARRAY_S=8 K_BLOCK=32 N_KB=3 N_ARR=2 R_SPLIT=2 LD_WAYS=2 $(PY) sim/run_sim.py
	TOP=l2_chain TEST_MODULE=test_l2_chain ARRAY_S=8 K_BLOCK=32 N_KB=3 N_ARR=2 R_SPLIT=2 LD_WAYS=1 $(PY) sim/run_sim.py
	TOP=l2_chain TEST_MODULE=test_l2_chain ARRAY_S=8 K_BLOCK=32 N_KB=3 N_ARR=2 R_SPLIT=1 LD_WAYS=1 $(PY) sim/run_sim.py

# A whole layer. The first bench that runs MORE THAN ONE reduction, so it is
# the first place tile geometry and per-tile state can be wrong.
sim-tiles:
	TOP=tile_seq TEST_MODULE=test_tile_seq ARRAY_S=4 K_BLOCK=16 N_KB=2 N_ARR=2 LAYER_M=8 LAYER_N=16 LAYER_K=32 $(PY) sim/run_sim.py
	TOP=tile_seq TEST_MODULE=test_tile_seq ARRAY_S=4 K_BLOCK=16 N_KB=2 N_ARR=2 LD_WAYS=2 LAYER_M=8 LAYER_N=16 LAYER_K=32 $(PY) sim/run_sim.py
	TOP=tile_seq TEST_MODULE=test_tile_seq ARRAY_S=4 K_BLOCK=16 N_KB=2 N_ARR=2 LAYER_M=16 LAYER_N=32 LAYER_K=32 $(PY) sim/run_sim.py
	TOP=tile_seq TEST_MODULE=test_tile_seq ARRAY_S=4 K_BLOCK=16 N_KB=2 N_ARR=2 LAYER_M=6 LAYER_N=12 LAYER_K=32 $(PY) sim/run_sim.py
	# GEMV at the layer level, which is what batch-1 decode is. M <= S is the
	# supported shape: one token, one m-tile, one output row per n-tile.
	TOP=tile_seq TEST_MODULE=test_tile_seq ARRAY_S=4 K_BLOCK=16 N_KB=2 N_ARR=2 R_SPLIT=2 LAYER_M=4 LAYER_N=16 LAYER_K=32 $(PY) sim/run_sim.py
	# Tile walk order. Both are correct; only the contiguity of the reused
	# operand differs. Auto picks the cheaper one per shape.
	TOP=tile_seq TEST_MODULE=test_tile_seq ARRAY_S=4 K_BLOCK=16 N_KB=2 N_ARR=2 ORDER=1 LAYER_M=16 LAYER_N=16 LAYER_K=32 $(PY) sim/run_sim.py
	TOP=tile_seq TEST_MODULE=test_tile_seq ARRAY_S=4 K_BLOCK=16 N_KB=2 N_ARR=2 ORDER=2 LAYER_M=16 LAYER_N=16 LAYER_K=32 $(PY) sim/run_sim.py
	# A whole layer with the memory level in the path. This is where the fused
	# request's reuse is measured where it actually matters -- and it is ZERO,
	# which corrects what the single-reduction result suggested.
	TOP=tile_seq TEST_MODULE=test_tile_seq ARRAY_S=4 K_BLOCK=16 N_KB=2 N_ARR=2 CACHED=1 CACHE_LINES=64 LAYER_M=16 LAYER_N=16 LAYER_K=32 $(PY) sim/run_sim.py
	TOP=tile_seq TEST_MODULE=test_tile_seq ARRAY_S=4 K_BLOCK=16 N_KB=2 N_ARR=2 CACHED=1 CACHE_LINES=8 LAYER_M=16 LAYER_N=16 LAYER_K=32 $(PY) sim/run_sim.py

# The L2 level, measured rather than modelled. It is a CACHE and the design's
# position is that neither level should be one (docs/cache.md) -- so this
# measures the UPPER BOUND reuse could give, which a scratchpad scheduler then
# has to reproduce. LINES spans the "below the working set" and "above it"
# regimes the model distinguishes.
sim-cache:
	TOP=l2_cache TEST_MODULE=test_l2_cache ARRAY_S=4 N_ARR=2 CACHE_LINES=2 $(PY) sim/run_sim.py
	TOP=l2_cache TEST_MODULE=test_l2_cache ARRAY_S=4 N_ARR=2 CACHE_LINES=4 $(PY) sim/run_sim.py
	TOP=l2_cache TEST_MODULE=test_l2_cache ARRAY_S=4 N_ARR=2 CACHE_LINES=8 $(PY) sim/run_sim.py
	TOP=l2_cache TEST_MODULE=test_l2_cache ARRAY_S=4 N_ARR=2 CACHE_LINES=16 $(PY) sim/run_sim.py
	TOP=l2_cache TEST_MODULE=test_l2_cache ARRAY_S=8 N_ARR=4 LD_WAYS=2 CACHE_LINES=8 $(PY) sim/run_sim.py

# The chain with l2_cache in the operand path -- the first time a reduction
# reads operands that came through a level which either had them or did not.
# LINES spans "working set fits" and "does not fit", which is the distinction
# make cache predicts.
sim-cached:
	TOP=l2_chain_cached TEST_MODULE=test_l2_chain_cached ARRAY_S=4 K_BLOCK=16 N_KB=2 N_ARR=2 CACHE_LINES=64 $(PY) sim/run_sim.py
	TOP=l2_chain_cached TEST_MODULE=test_l2_chain_cached ARRAY_S=4 K_BLOCK=16 N_KB=2 N_ARR=2 CACHE_LINES=8 $(PY) sim/run_sim.py
	TOP=l2_chain_cached TEST_MODULE=test_l2_chain_cached ARRAY_S=8 K_BLOCK=32 N_KB=3 N_ARR=2 LD_WAYS=2 CACHE_LINES=128 $(PY) sim/run_sim.py

# Does the response-hold logic discriminate? Dropping the response after one
# cycle is the bug the hold test exists to catch.
sim-cache-fault:
	TOP=l2_cache TEST_MODULE=test_l2_cache ARRAY_S=4 N_ARR=2 CACHE_LINES=8 FAULT_DROP_RESPONSE=1 $(PY) sim/run_sim.py || true
	TOP=l2_cache TEST_MODULE=test_l2_cache ARRAY_S=4 N_ARR=2 FAULT_DROP_REQ=1 $(PY) sim/run_sim.py || true

# Does the tile test actually discriminate? Freezing b_base makes every n_tile
# read column 0 and the test must fail. A test that cannot fail is not a test.
sim-tiles-fault:
	TOP=tile_seq TEST_MODULE=test_tile_seq ARRAY_S=4 K_BLOCK=16 N_KB=2 N_ARR=2 FAULT_FREEZE_B=1 $(PY) sim/run_sim.py || true

gemv-b3:
	sh sim/run_gemv_on_b3.sh

# Verilator C++ bench: scales to S=128, where Icarus gives up.
sim-vl:
	$(PY) sim/run_verilator_tb.py

sim-vl-128:
	ARRAY_S=128 $(PY) sim/run_verilator_tb.py

# The closed loop: measured cycles vs predicted, same shape.
cycles-check:
	$(PY) sim/run_cycles_check.py

# Measure tiling (edge) loss on RTL and compare with cycles.py's edge term.
edge-check:
	$(PY) sim/run_edge_check.py

# Measure SRAM read-port stalls on RTL and compare with cycles.py's sram_stall.
# Without this the term is zero *by construction*: nothing models memory speed.
sram-check:
	$(PY) sim/run_sram_check.py

# Logic depth via Yosys ltp, and what clock it implies. This is where the
# f_ghz = 1.5 assumption gets checked -- simulation cannot see nanoseconds.
# ~4 minutes: ten blocks through Yosys + ABC, sky130 cell mapping. It grew from
# five to ten because the chain and layer blocks had never been synthesised,
# and a block whose depth is unknown is a block the f_ghz claim does not cover.
timing:
	$(PY) sim/run_timing.py

# Is SRAM really "cheap, 5% of die"? Capacity, area, bandwidth and the macro
# shape skew-by-address forces. Bandwidth and shape are the real constraints.
sram-audit:
	$(PY) -m model.sram_audit

# The two on-die memory levels: what each is for, and the latency budget.
# Neither is a cache -- that distinction decides how this gets verified.
cache:
	$(PY) -m model.cache_design

# The whole chain, and which parts are settled vs blocked. The answer to
# "design L2 now?": design its contract, not its internals.
chain:
	$(PY) -m model.memory_chain

# Device DRAM capacity scaling. 1 TB is not a parameter change: capacity is
# sold attached to channels, and channels are die area.
devmem:
	$(PY) -m model.device_memory

# The 128 GB capacity decision. Capacity decides what FITS; bandwidth decides
# what RUNS. These are different walls at different model sizes.
capacity:
	$(PY) -m model.capacity_plan

# The single-stream tok/s target. Decode is bandwidth-bound and batch 1
# amplifies nothing, so this is a DRAM-interface question, not a MAC one.
tps:
	$(PY) -m model.throughput_target

# Where this design stands against GB300/B300. Same model, both parts.
compete:
	$(PY) -m model.competitive

# HBM in-package on a SoC. The customer never sees HBM -- but WE must secure
# CoWoS interposer and HBM allocation, which is the actual obstacle.
soc:
	$(PY) -m model.soc_hbm

# The memory technology ladder. HBM4 is the ceiling; nothing shipping beats it
# while also holding 128 GB.
ladder:
	$(PY) -m model.memory_ladder

# Can HBM4 hold more than 128 GB? Density is cheap; extra stacks need die edge.
hbm4:
	$(PY) -m model.hbm4_capacity

# Where the IP boundary falls: you tape out one die, and licence the PHY.
buy:
	$(PY) -m model.buy_or_build

# The HBM4E design point and its consequence: decode stops being DRAM-bound.
dp:
	$(PY) -m model.hbm4_design_point

# The two compute-bound workloads. Prefill now includes attention, which every
# earlier figure omitted; image gen flipped to compute-bound at 8.2 TB/s.
prefill:
	$(PY) -m model.prefill_check

# K-split GEMV: fills the idle rows at batch 1. The wall is local SRAM port
# width, not row count.
gemv:
	$(PY) -m model.gemv

# The load path is now the binding constraint. Which part of the TMA idea
# applies, and which two of its four properties do not.
tma:
	$(PY) -m model.tma

# The design is balanced across array / loader / DRAM, so single fixes move
# little. This ranks the options against the same measure.
next:
	$(PY) -m model.next_step

# The arithmetic half of the 4-bit question. docs/hbm4-design-point.md §1e
# argues 4-bit from bandwidth; this measures whether the numerics survive it.
# Cheapest thing in the 4-bit project and the most likely to change the plan.
accuracy:
	$(PY) -m model.accuracy

# How the FP4 block exponent reaches the array. The wire is 2x the data it
# scales; the information is 1/32 of it. Three channels priced.
fp4-scale:
	$(PY) -m model.fp4_scale_channel

# Does the block exponent need 8 bits? It decides whether the shared channel
# steals 2 steps per block or 1. Measured on the synthetic proxy only.
fp4-exp:
	$(PY) -m model.fp4_exp_bits

# Re-runs hbm4-design-point.md §1e with the MX block exponent counted. That
# section is where 4-bit enters the design, and its arithmetic is weight-bits
# only -- so this is a check on the premise, not a new design.
fp4-l2:
	$(PY) -m model.fp4_l2_rate

# Is the exponent derivable by the loader? No: a power-of-two-apart pair of
# blocks quantises to identical codes, so the exponent is not in the data.
fp4-exp-ded:
	$(PY) -m model.fp4_exp_deducible

# Yosys synthesis: generic cell/transistor counts for a PE and small arrays.
# Gives an independent estimate of area_power.mac_um2 (the largest cost term).
synth:
	$(PY) sim/run_synth.py

synth-sky130:
	$(PY) sim/synth_sky130.py

json:
	$(PY) -m model.area_power --json
	$(PY) -m model.cycles_report --json

sim-all: sim sim-tile sim-layer

test:
	$(PYTEST) -q tests

lint:
	$(PY) -m compileall -q model sim tests

clean:
	rm -rf sim/build sim/synth sim/results.xml sim/obj_*
