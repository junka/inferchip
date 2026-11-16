"""Tests for the end-to-end memory chain analysis.

Pins the facts that decide how the chain gets designed:

  * PCIe is a loading path, not a compute path
  * weights must be device-resident (host streaming fails by 3-7x)
  * L2's bandwidth is not a free variable -- it depends on tiling
  * device DRAM capacity is short for both models at once
  * a faster link buys load time and (almost) nothing else
"""

from __future__ import annotations

import pytest

from model.memory_chain import (
    chain_hops, design_readiness, dram_capacity_conflict, host_streaming_verdict,
    l2_spec_range, link_options, load_time_s,
)


def test_chain_gradient_is_monotonic_down_from_l1():
    """The far ends of the chain are slower than the near ends."""
    hops = chain_hops()
    bpc = [h.bytes_per_cycle for h in hops]
    assert bpc[0] > bpc[1], "L1 demand should exceed L2 refill rate"
    assert bpc[2] > bpc[3], "DRAM must exceed PCIe"


def test_pcie_is_not_on_the_compute_path():
    """One token's activation is kilobytes; PCIe carries nothing hot."""
    # 2560-wide fp16 activation ~ 5 KB. At 50 tok/s that is 250 KB/s.
    assert 2560 * 2 * 50 < 1e6, "a token's activation should be a few KB"


def test_weights_cannot_stream_from_host():
    """Even 10 tok/s at 4 bit needs more than PCIe Gen5 x8 gives."""
    v = host_streaming_verdict()
    fails = [r for r in v["rows"] if not r["fits_pcie"]]
    assert len(fails) >= 2, (
        "if host streaming started working for most rates, the 24 GB "
        "device DRAM decision should be revisited")
    assert v["verdict"] == "weights must be device-resident"


def test_streaming_shortfall_grows_with_token_rate():
    rows = host_streaming_verdict()["rows"]
    assert rows[0]["gbs_required"] < rows[1]["gbs_required"] < rows[2]["gbs_required"]


def test_l2_bandwidth_depends_on_tiling_policy():
    """The 7x spread is why L2 cannot be specified in isolation."""
    rows = l2_spec_range()
    cached, uncached = rows[0]["bytes_per_cycle"], rows[1]["bytes_per_cycle"]
    assert uncached > 5 * cached, (
        "the gap should be large; if it shrank, L2's spec became less "
        "sensitive to the scheduler and this can be simplified")


def test_both_models_fit_the_decided_capacity():
    """128 GB holds 27.3 GB of weights with room for KV."""
    c = dram_capacity_conflict()
    assert c["fits"]
    assert c["headroom_gb"] > 50


def test_the_original_24gb_spec_would_have_been_short():
    """Keep the history: 24 GB was 3.3 GB short, and it was not noticed.

    If this ever stops being true, the model sizes changed and the capacity
    decision should be re-derived rather than assumed still correct.
    """
    c = dram_capacity_conflict(device_gb=24.0)
    assert not c["fits"]
    assert c["shortfall_gb"] == pytest.approx(3.3, abs=0.2)


def test_load_time_is_a_one_off_not_a_constraint():
    """Under a second over PCIe; not worth engineering around."""
    lt = load_time_s()
    assert lt["seconds"] < 2.0


def test_faster_links_only_shorten_the_load():
    """NVLink makes the load 25x faster and changes nothing else."""
    rows = {r["name"]: r for r in link_options()}
    pcie = rows["PCIe Gen5 x8"]["load_s"]
    nv = rows["NVLink 5"]["load_s"]
    assert nv < pcie / 10
    assert pcie < 2.0 and nv < 0.2


def test_only_fast_links_enable_host_resident_weights():
    rows = {r["name"]: r for r in link_options()}
    assert not rows["PCIe Gen5 x8"]["enables_host_resident"]
    assert not rows["PCIe Gen5 x16"]["enables_host_resident"]
    assert rows["NVLink 4"]["enables_host_resident"]


def test_nvlink_is_marked_unlicensable():
    """The IP constraint decides the link, not bandwidth."""
    rows = {r["name"]: r for r in link_options()}
    assert "not licensable" in rows["NVLink 4"]["note"]


def test_design_readiness_separates_built_from_blocked():
    rows = {r["element"]: r for r in design_readiness()}
    assert rows["L1 local SRAM"]["status"] == "BUILT"
    assert rows["L2 banking / prefetch depth"]["status"] == "BLOCKED"
    assert rows["DMA descriptors / engine"]["status"] == "BLOCKED"
    # Blocked items must name what blocks them.
    for r in design_readiness():
        if r["status"] == "BLOCKED":
            assert not r["blocked_by"].startswith("--"), (
                f"{r['element']} is blocked but names no blocker")


def test_decided_rows_match_the_actual_design_point():
    """A stale row marked DECIDED is worse than a stale default.

    The readiness table said "DECIDED 24 GB / 256 GB/s" long after both had been
    replaced: 24 GB was 3.3 GB short once LLM and DiT were counted together, and
    256 GB/s was the LPDDR5X interface that HBM4E replaced at 8.2 TB/s.

    A default is visibly a parameter. A DECIDED row reads as settled state, so
    it misleads in a way `= 256` in a signature does not.
    """
    rows = {r["element"]: r for r in design_readiness()}
    cap = rows["DRAM capacity"]["value"]
    bw = rows["DRAM bandwidth"]["value"]
    assert "256" in cap, f"capacity row says {cap!r}; the HBM4E decision is 256 GB"
    assert "8.2" in bw, f"bandwidth row says {bw!r}; the decision was 8.2 TB/s"
    assert "24 GB" not in cap and "256 GB/s" not in bw, (
        "a superseded figure is back in a DECIDED row")
