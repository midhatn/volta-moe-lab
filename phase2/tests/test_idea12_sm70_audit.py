"""Unit & GPU tests for Idea 12 (sm_70 SASS static audit + Batched Last-Arriver Router + NC GEMV)."""

from __future__ import annotations

import sys
from pathlib import Path

_PY_ROOT = Path(__file__).resolve().parents[1] / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from volta_phase2.idea12_sm70_audit import (
    LastArriverRouter,
    parse_cuobjdump_sass,
    parse_ptxas_info,
    run_sm70_static_audit,
)
from volta_phase2.native_lib import VoltaPhase2Native, default_phase2_lib_path


def test_ptxas_and_cuobjdump_parsers_cpu() -> None:
    sample_ptxas = """
ptxas info    : Compiling entry function '_Z16good_router_kern' for 'sm_70'
ptxas info    : Used 42 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads, 32768 bytes smem
ptxas info    : Compiling entry function '_Z16bad_spilling_kern' for 'sm_70'
ptxas info    : Used 128 registers, 24 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads
"""
    sample_sass = """
Function : _Z16good_router_kern
/*0000*/ LDG.E.128 R4, [R2];
/*0010*/ HMMA.884.F32.F16.STEP0 R8, R4, R6, RZ;
/*0020*/ ATOM.E.ADD.U32 R2, [R10], R1;
/*0030*/ BAR.SYNC 0x0;
Function : _Z16bad_spilling_kern
/*0000*/ STL [R1], R4;
/*0010*/ LDL R4, [R1];
"""
    parsed = parse_cuobjdump_sass(sample_sass, parse_ptxas_info(sample_ptxas))
    good = parsed["_Z16good_router_kern"]
    bad = parsed["_Z16bad_spilling_kern"]
    assert not good.has_spills and good.registers == 42 and good.hmma_ops == 1 and good.ldg_ops == 1
    assert len(good.sass_sha256_128) == 32
    # Verify separated units: 16 ptxas spill bytes vs 1 SASS STL/LDL instruction (no unit mixing!)
    assert bad.has_spills and bad.stack_bytes == 24
    assert bad.ptxas_spill_store_bytes == 16 and bad.ptxas_spill_load_bytes == 16
    assert bad.sass_stl_ops == 1 and bad.sass_ldl_ops == 1

    print(
        f"PASS CPU Idea 12 (SM70 Audit Parser): good_regs={good.registers} hmma={good.hmma_ops}, "
        f"bad_ptxas_bytes=({bad.ptxas_spill_store_bytes},{bad.ptxas_spill_load_bytes}) "
        f"sass_ops=({bad.sass_stl_ops},{bad.sass_ldl_ops}) sha256={good.sass_sha256_128[:12]}..."
    )


def test_router_tie_break_reference_cpu() -> None:
    """Verify exact deterministic lowest-expert-ID tie-breaking matches parallel reduction."""
    import math

    def _is_better(va: float, ia: int, vb: float, ib: int) -> bool:
        if ia < 0:
            return False
        if ib < 0:
            return True
        return (va > vb) or (va == vb and ia < ib)

    def _sim_cta_topk(logits: list[float], top_k: int, block_dim: int = 256):
        n = len(logits)
        max_v = max(logits)
        inv_sum = 1.0 / sum(math.exp(v - max_v) for v in logits)
        used = [False] * n
        out_ids, out_w = [], []
        for _ in range(top_k):
            t_best = [(-math.inf, -1)] * block_dim
            for tid in range(block_dim):
                bv, bi = -math.inf, -1
                for i in range(tid, n, block_dim):
                    if not used[i] and _is_better(logits[i], i, bv, bi):
                        bv, bi = logits[i], i
                t_best[tid] = (bv, bi)
            # 2-level warp + block reduction mirroring kernel shfl_down_sync
            w_best = [(-math.inf, -1)] * (block_dim // 32)
            for w in range(block_dim // 32):
                bv, bi = -math.inf, -1
                for lane in range(32):
                    ov, oi = t_best[w * 32 + lane]
                    if _is_better(ov, oi, bv, bi):
                        bv, bi = ov, oi
                w_best[w] = (bv, bi)
            bv, bi = -math.inf, -1
            for ov, oi in w_best:
                if _is_better(ov, oi, bv, bi):
                    bv, bi = ov, oi
            used[bi] = True
            out_ids.append(bi)
            out_w.append(math.exp(bv - max_v) * inv_sum)
        return out_ids, out_w

    for num_e, top_k, tied in (
        (384, 6, [5, 17, 42, 261, 273, 298, 380]),
        (512, 8, [3, 19, 64, 259, 275, 320, 412, 500, 511]),
    ):
        logits = [-1.0] * num_e
        for idx in tied:
            logits[idx] = 2.5
        got_ids, got_w = _sim_cta_topk(logits, top_k)
        assert got_ids == tied[:top_k], f"E={num_e}: expected {tied[:top_k]}, got {got_ids}"
        assert max(abs(w - got_w[0]) for w in got_w) == 0.0

    # All-equal tie case must deterministically pick [0, 1, ..., top_k - 1]
    all_eq_ids, _ = _sim_cta_topk([0.0] * 512, 8)
    assert all_eq_ids == list(range(8))
    print("PASS CPU Idea 12 (Parallel TopK Deterministic Tie-Break Model, E=384 & E=512): OK")


def test_gpu_last_arriver_and_nc_gemv_optional() -> None:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print("SKIP GPU Idea 12: torch not installed")
        return
    if not torch.cuda.is_available():
        print("SKIP GPU Idea 12: CUDA not available")
        return
    native = VoltaPhase2Native.try_load()
    if native is None:
        print("SKIP GPU Idea 12: libvolta_phase2.so not built yet")
        return

    # 1. Static SASS + ptxas audit on compiled libvolta_phase2.so (ZERO spills across EVERY kernel!)
    lib_path = default_phase2_lib_path()
    ptxas_log_path = lib_path.parent / "ptxas_sm70.log"
    ptxas_text = ptxas_log_path.read_text(encoding="utf-8", errors="replace") if ptxas_log_path.exists() else ""
    reports = run_sm70_static_audit(lib_path, ptxas_stderr=ptxas_text)
    assert len(reports) >= 10, f"Expected >=10 compiled kernels in audit, got {len(reports)}"
    spilling = [
        (r.kernel_name, r.stack_bytes, r.ptxas_spill_store_bytes, r.sass_stl_ops, r.sass_ldl_ops)
        for r in reports
        if r.has_spills
    ]
    assert not spilling, f"Found spilling kernels in {lib_path}: {spilling}"

    # 2. Batched (M = 1, 8, 16) Last-Arriver Cooperative Router Parity across 20 consecutive steps
    #    reusing the SAME logits & arrival_counters buffers without host memset (checks stale L1 + counter reset!)
    H, E, top_k = 1024, 384, 6
    gw = torch.randn((E, H), dtype=torch.float16, device="cuda:0") * 0.1
    gb = torch.randn((E,), dtype=torch.float32, device="cuda:0") * 0.05
    router = LastArriverRouter(native=native)

    max_logit_err = 0.0
    max_w_err = 0.0
    for M in (1, 8, 16):
        logits_buf = torch.empty((M, E), dtype=torch.float32, device="cuda:0")
        barriers_buf = torch.zeros((M,), dtype=torch.uint32, device="cuda:0")
        for step in range(20):
            x = torch.randn((M, H), dtype=torch.float16, device="cuda:0") * 0.2
            logits_ref = F.linear(x.float(), gw.float(), gb)
            probs_ref = torch.softmax(logits_ref, dim=-1)
            topw_ref, topi_ref = torch.topk(probs_ref, k=top_k, dim=-1)

            topi_gpu, topw_gpu, logits_gpu = router.forward(
                x, gw, gb, top_k=top_k, logits_buf=logits_buf, barriers_buf=barriers_buf
            )
            torch.cuda.synchronize()
            l_err = (logits_gpu - logits_ref).abs().max().item()
            w_err = (topw_gpu - topw_ref).abs().max().item()
            max_logit_err = max(max_logit_err, l_err)
            max_w_err = max(max_w_err, w_err)
            assert l_err < 5e-2, f"M={M} step={step} logit err {l_err}"
            assert torch.equal(topi_gpu, topi_ref.to(torch.int32)), f"M={M} step={step} topk id mismatch"
            assert w_err < 1e-2, f"M={M} step={step} topk weight err {w_err}"
        assert int(barriers_buf.sum().item()) == 0, f"Barrier failed to self-reset for M={M}"

    # 2b. Additional parity for E=512, top_k=8 + unaligned hidden_dim tails (half2 + scalar paths)
    for cfg_E, cfg_k, cfg_H, cfg_M in (
        (512, 8, 1024, 4),   # uint4 128-bit vectorized path
        (384, 6, 514, 3),    # half2 32-bit path on odd rows (stride = 1028 B, 4B-aligned)
        (384, 6, 1027, 3),   # uint4 + scalar tail (row 0) & pure scalar (odd rows)
    ):
        gw_c = torch.randn((cfg_E, cfg_H), dtype=torch.float16, device="cuda:0") * 0.1
        gb_c = torch.randn((cfg_E,), dtype=torch.float32, device="cuda:0") * 0.05
        x_c = torch.randn((cfg_M, cfg_H), dtype=torch.float16, device="cuda:0") * 0.2
        l_ref = F.linear(x_c.float(), gw_c.float(), gb_c)
        p_ref = torch.softmax(l_ref, dim=-1)
        tw_ref, ti_ref = torch.topk(p_ref, k=cfg_k, dim=-1)
        bar_c = torch.zeros((cfg_M,), dtype=torch.uint32, device="cuda:0")
        ti_gpu, tw_gpu, l_gpu = router.forward(x_c, gw_c, gb_c, top_k=cfg_k, barriers_buf=bar_c)
        torch.cuda.synchronize()
        assert (l_gpu - l_ref).abs().max().item() < 5e-2, f"E={cfg_E} H={cfg_H} logit mismatch"
        assert torch.equal(ti_gpu, ti_ref.to(torch.int32)), f"E={cfg_E} H={cfg_H} topk id mismatch"
        assert (tw_gpu - tw_ref).abs().max().item() < 1e-2, f"E={cfg_E} H={cfg_H} topk w mismatch"
        assert int(bar_c.sum().item()) == 0, f"E={cfg_E} H={cfg_H} barrier not reset"

    # 2c. Exact deterministic tie-breaking across warps & 256-thread block strides (lowest ID wins)
    for cfg_E, cfg_k, tied_ids in (
        (384, 6, [5, 17, 42, 261, 273, 298, 380]),
        (512, 8, [3, 19, 64, 259, 275, 320, 412, 500, 511]),
    ):
        x_t = torch.ones((2, 256), dtype=torch.float16, device="cuda:0")
        gw_t = torch.zeros((cfg_E, 256), dtype=torch.float16, device="cuda:0")
        gb_t = torch.full((cfg_E,), -1.0, dtype=torch.float32, device="cuda:0")
        for eid in tied_ids:
            gb_t[eid] = 2.5
        bar_t = torch.zeros((2,), dtype=torch.uint32, device="cuda:0")
        exp_ids = torch.tensor([tied_ids[:cfg_k]] * 2, dtype=torch.int32, device="cuda:0")
        exp_p = torch.softmax(gb_t, dim=-1)[tied_ids[:cfg_k]].unsqueeze(0).expand(2, -1)
        prev_ids = prev_w = None
        for _rep in range(5):
            ti_t, tw_t, _ = router.forward(x_t, gw_t, gb_t, top_k=cfg_k, barriers_buf=bar_t)
            torch.cuda.synchronize()
            assert torch.equal(ti_t, exp_ids), f"E={cfg_E} tie-break mismatch: {ti_t} != {exp_ids}"
            assert (tw_t - exp_p).abs().max().item() < 1e-5
            if prev_ids is not None:
                assert torch.equal(ti_t, prev_ids) and torch.equal(tw_t, prev_w)
            prev_ids, prev_w = ti_t, tw_t
        assert int(bar_t.sum().item()) == 0

        # Full all-equal tie must select [0, 1, ..., cfg_k - 1]
        gb_eq = torch.zeros((cfg_E,), dtype=torch.float32, device="cuda:0")
        ti_eq, tw_eq, _ = router.forward(x_t, gw_t, gb_eq, top_k=cfg_k, barriers_buf=bar_t)
        torch.cuda.synchronize()
        assert torch.equal(
            ti_eq, torch.arange(cfg_k, dtype=torch.int32, device="cuda:0").unsqueeze(0).expand(2, -1)
        )
        assert (tw_eq - (1.0 / cfg_E)).abs().max().item() < 1e-5
        assert int(bar_t.sum().item()) == 0

    # 3. Streaming W4A16 NC GEMV Parity + invalid group_size guard check
    in_dim, out_dim, group_size = 512, 256, 128
    q_nibbles = torch.randint(0, 16, (out_dim, in_dim), dtype=torch.int32, device="cuda:0")
    scales = (torch.rand((out_dim, in_dim // group_size), dtype=torch.float16, device="cuda:0") + 0.1) * 0.05
    a = torch.randn((in_dim,), dtype=torch.float16, device="cuda:0") * 0.2

    packed = torch.zeros((out_dim, in_dim // 8), dtype=torch.int32, device="cuda:0")
    for nib in range(8):
        packed |= q_nibbles[:, nib::8] << (nib * 4)
    w_fp = (q_nibbles.float() - 8.0) * scales.float().repeat_interleave(group_size, dim=1)
    y_ref = torch.matmul(w_fp, a.float()).half()

    y_std = torch.empty((out_dim,), dtype=torch.float16, device="cuda:0")
    y_nc = torch.empty((out_dim,), dtype=torch.float16, device="cuda:0")
    native.w4a16_streaming_gemv(a.data_ptr(), packed.data_ptr(), scales.data_ptr(), y_std.data_ptr(), out_dim, in_dim, group_size, False)
    native.w4a16_streaming_gemv(a.data_ptr(), packed.data_ptr(), scales.data_ptr(), y_nc.data_ptr(), out_dim, in_dim, group_size, True)
    torch.cuda.synchronize()

    err_std = (y_std - y_ref).abs().max().item()
    err_nc = (y_nc - y_ref).abs().max().item()
    assert err_std < 1e-2 and err_nc < 1e-2, (err_std, err_nc)

    # Guard test: unsupported group_size=16 must fail cleanly with rc=-22 rather than silently miscomputing
    rejected = False
    try:
        native.w4a16_streaming_gemv(a.data_ptr(), packed.data_ptr(), scales.data_ptr(), y_nc.data_ptr(), out_dim, in_dim, 16, True)
    except RuntimeError:
        rejected = True
    assert rejected, "Expected RuntimeError for unsupported group_size=16"

    print(
        f"PASS GPU Idea 12 (0 spills across {len(reports)} kernels, batched M=1/8/16 x20 steps "
        f"max_w_err={max_w_err:.6f}, NC GEMV err={err_nc:.6f}, group_size_guard=OK)"
    )


if __name__ == "__main__":
    test_ptxas_and_cuobjdump_parsers_cpu()
    test_router_tie_break_reference_cpu()
    test_gpu_last_arriver_and_nc_gemv_optional()
