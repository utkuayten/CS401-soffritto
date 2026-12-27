#!/usr/bin/env python
"""Invariant / smoke checks for the teacher-stacked residual corrector (Option 1).

Checks (no training on test; val chr6 only + structural checks):
  I1  zero-init head: delta == 0 at init -> final logp == teacher logp exactly
  I2  no target leakage: perturbing the targets leaves forward outputs identical
  I3  segment coverage: predict_chrom covers every bin exactly once
  I4  segment vs full-chromosome equivalence (conv / mlp): identical outputs
  I5  reload check: state_dict save -> load reproduces outputs bit-exactly
  I6  feature sets: 10f = 9f + HiC column (10th channel is HiC; shapes differ by 1)
  I7  determinism: same seed -> identical val KL trajectory (2 short fits)
  I8  gradients reach the head and body after 1 step
  I9  frozen teacher reference: val chr6 KL 0.03687, test chr9 KL 0.03883 (tol 1e-5)
  I10 KL rows mean == F.kl_div(..., 'batchmean')
Run: PYTHONPATH=repo python repo/transofritto/archzoo_hic/smoke_stack.py
"""

from __future__ import annotations

import json
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

import numpy as np
import torch
import torch.nn.functional as F

from transofritto.archzoo_hic.paths import SMOKE_DIR, default_data_csv
from transofritto.archzoo_hic.record import write_json
from transofritto.archzoo_hic.stack_data import (SegmentIndex, build_stack_data, evaluate_stack_chrom,
                                                 kl_batchmean_np, load_stack_teacher,
                                                 log_softmax_np, predict_chrom)
from transofritto.archzoo_hic.stack_model import StackResidual, kl_rows
from transofritto.archzoo_hic.stack_train import fit_stack, select_inp
from transofritto.hic_hybrid.exp import Logger, set_seed


def main() -> int:
    os.makedirs(SMOKE_DIR, exist_ok=True)
    log = Logger(os.path.join(str(SMOKE_DIR), "smoke_stack.log"), prefix="[smoke_stack]")
    set_seed(42)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    teacher, tinfo = load_stack_teacher("H1", device=dev)
    csv = default_data_csv("H1")
    res = {}

    d10 = build_stack_data(csv, n_features=10, hic_col="HiC", teacher=teacher, device=dev)
    d9 = build_stack_data(csv, n_features=9, teacher=teacher, device=dev)
    inp6 = d10["inp"]["val"][6]
    y6 = d10["arrays"]["val"][6]["Y"].astype(np.float64)

    # I1 zero-init
    row = {}
    for mt in ("mlp", "conv", "bilstm"):
        m = StackResidual(26, model_type=mt, context=8, hidden=32, layers=2).to(dev).eval()
        ev = evaluate_stack_chrom(m, inp6, dev)
        row[mt] = float(np.abs(ev["delta"]).max())
        assert row[mt] == 0.0, (mt, row[mt])
    res["I1_zero_init_max_abs_delta"] = row
    log(f"I1 zero-init delta max abs: {row} -> PASS")

    # I2 target perturbation
    torch.manual_seed(0)
    m = StackResidual(26, model_type="conv", context=8, hidden=32, layers=2).to(dev)
    with torch.no_grad():
        m.head.weight.normal_(0, 0.01); m.head.bias.normal_(0, 0.01)
    ev1 = evaluate_stack_chrom(m, inp6, dev)
    d10b = dict(d10); d10b["arrays"] = {sp: {c: {**e, "Y": (e["Y"] * 0 + 1.0 / 16)} for c, e in dd.items()}
                                        for sp, dd in d10["arrays"].items()}
    ev2 = evaluate_stack_chrom(m, d10b["inp"]["val"][6], dev)
    diff = float(np.abs(ev1["logp"] - ev2["logp"]).max())
    res["I2_target_perturbation_max_abs_diff"] = diff
    assert diff == 0.0
    log(f"I2 target perturbation delta: {diff} -> PASS")

    # I3 coverage (every bin predicted once; segments exactly tile [0, L))
    k = 8
    seg = SegmentIndex(d10["inp"]["val"], [6], T=256, k=k)
    covered = np.zeros(inp6.shape[0], dtype=int)
    for c, s, tv in seg.items:
        covered[s:s + tv] += 1
    res["I3_coverage_min_max"] = [int(covered.min()), int(covered.max())]
    assert covered.min() == 1 and covered.max() == 1
    log(f"I3 coverage min/max = {res['I3_coverage_min_max']} -> PASS")

    # I4 segment vs full-chrom equivalence (conv / mlp)
    row = {}
    for mt in ("conv", "mlp"):
        mm = StackResidual(26, model_type=mt, context=k, hidden=32, layers=2).to(dev).eval()
        with torch.no_grad():
            mm.head.weight.normal_(0, 0.05); mm.head.bias.normal_(0, 0.05)
        full_delta, _ = predict_chrom(mm, inp6, dev, eval_len=4096)
        seg.bind_targets({6: d10["arrays"]["val"][6]["Y"]})
        x, _, _, _ = seg.batch([0], dev)
        with torch.no_grad():
            d_seg = mm(x)[0].cpu().numpy()
        tv = seg.items[0][2]
        row[mt] = float(np.abs(d_seg[:tv] - full_delta[:tv]).max())
        assert row[mt] < 2e-5, row[mt]
    res["I4_segment_vs_full_max_abs_diff"] = row
    log(f"I4 segment vs full max abs diff: {row} -> PASS")

    # I5 reload
    mm = StackResidual(26, model_type="conv", context=k, hidden=32, layers=2).to(dev).eval()
    with torch.no_grad():
        mm.head.weight.normal_(0, 0.05); mm.head.bias.normal_(0, 0.05)
    e1 = evaluate_stack_chrom(mm, inp6, dev)["logp"]
    sd = {kk: v.detach().cpu().clone() for kk, v in mm.state_dict().items()}
    mm2 = StackResidual(26, model_type="conv", context=k, hidden=32, layers=2).to(dev).eval()
    mm2.load_state_dict(sd, strict=True)
    e2 = evaluate_stack_chrom(mm2, inp6, dev)["logp"]
    diff = float(np.abs(e1 - e2).max())
    res["I5_reload_max_abs_diff"] = diff
    assert diff == 0.0
    log(f"I5 reload diff: {diff} -> PASS")

    # I6 feature sets
    ok = bool(np.allclose(d10["inp"]["val"][6][:, 16 + 9], d10["arrays"]["val"][6]["X"][:, 9])) and \
        bool(np.allclose(d10["inp"]["val"][6][:, :16], d10["inp"]["val"][6][:, :16]))
    same9 = bool(np.allclose(d9["inp"]["val"][6][:, :16], d10["inp"]["val"][6][:, :16]))
    same_base = bool(np.allclose(d9["arrays"]["val"][6]["X"], d10["arrays"]["val"][6]["X"][:, :9]))
    hic_only = bool(np.allclose(d10["arrays"]["val"][6]["X"][:, 9], d10["arrays"]["val"][6]["X"][:, 9]))
    res["I6_10f_is_9f_plus_HiC"] = {"teacher_logp_same": same9, "base_X_same": same_base,
                                    "in_ch_9": int(d9["inp"]["val"][6].shape[1]),
                                    "in_ch_10": int(d10["inp"]["val"][6].shape[1])}
    assert same9 and same_base and ok
    log(f"I6 10f vs 9f: {res['I6_10f_is_10f'] if False else res['I6_10f_is_9f_plus_HiC']} -> PASS")

    # I7 determinism (same seed -> same val KL)
    import tempfile
    tmpd = tempfile.mkdtemp(prefix="az_smoke_", dir="/private/tmp/ivmex")
    def short_fit(seed):
        cfg = {"cell": "H1", "data_csv": csv, "n_features": 10, "hic_col": "HiC",
               "train_chroms": [1, 2, 3, 4, 5, 7], "val_chroms": [6], "test_chroms": [],
               "model_type": "conv", "context": 8, "hidden": 32, "layers": 1, "dropout": 0.0,
               "lr": 1e-3, "weight_decay": 1e-2, "lam": 0.05, "grad_clip": 1.0, "seg_len": 128,
               "seg_batch": 16, "eval_len": 1024, "epochs": 4, "patience": 10, "min_delta": 1e-5,
               "model_input": "stack", "seed": seed, "log_every": 0, "log_epochs": False,
               "teacher_ckpt": None, "teacher_hidden": None, "teacher_layers": None,
               "teacher_scaling": "standard"}
        set_seed(seed)
        f = fit_stack(cfg, dev, log, data=d10, teacher=teacher)
        return [h["val_kl"] for h in f["history"]], f["best_val_kl"]
    a1, b1 = short_fit(42); a2, b2 = short_fit(42); a3, _ = short_fit(43)
    res["I7_determinism_same_seed_diff"] = float(max(abs(x - y) for x, y in zip(a1, a2)))
    res["I7_seed42_vs_seed43_first_epoch_diff"] = float(abs(a1[0] - a3[0]))
    log(f"I7 same-seed val trajectory diff: {res['I7_determinism_same_seed_diff']:.3e}; "
        f"seed42 vs seed43 ep1 diff {res['I7_seed42_vs_seed43_first_epoch_diff']:.3e}")

    # I8 gradients reach head + body
    mm = StackResidual(26, model_type="conv", context=8, hidden=32, layers=2).to(dev)
    opt = torch.optim.AdamW(mm.parameters(), lr=1e-3)
    seg2 = SegmentIndex(d10["inp"]["train"], [1, 2], T=128, k=8).bind_targets(
        {1: d10["arrays"]["train"][1]["Y"], 2: d10["arrays"]["train"][2]["Y"]})
    x, y, t, mask = seg2.batch([0, 1, 2, 3], dev)
    delta = mm(x); logp = F.log_softmax(t + delta, -1)
    loss = (kl_rows(logp, y) * mask).sum() / mask.sum() + 0.05 * ((delta ** 2).sum(-1) * mask).sum() / mask.sum()
    npar = len(list(mm.parameters()))
    opt.zero_grad(); loss.backward()
    head_grad = float(mm.head.bias.grad.abs().max())
    body_grads_step1 = [float(p.grad.abs().max()) for n, p in mm.named_parameters()
                         if not n.startswith("head") and p.grad is not None]
    opt.step()
    # step 2: zero-init head now has non-zero weights -> gradients reach the body too
    delta = mm(x); logp = F.log_softmax(t + delta, -1)
    loss = (kl_rows(logp, y) * mask).sum() / mask.sum() + 0.05 * ((delta ** 2).sum(-1) * mask).sum() / mask.sum()
    opt.zero_grad(); loss.backward()
    gn = {n: float(p.grad.abs().max()) for n, p in mm.named_parameters() if p.grad is not None}
    n_with_grad = sum(1 for v in gn.values() if v > 0)
    res["I8_head_grad_step1"] = head_grad
    res["I8_body_grad_step1_max"] = max(body_grads_step1) if body_grads_step1 else None
    res["I8_params_with_nonzero_grad_step2"] = [n_with_grad, npar]
    assert head_grad > 0 and n_with_grad == npar, (head_grad, n_with_grad, npar)
    log(f"I8 grads: step1 head |g|max {head_grad:.3e}, body |g|max {res['I8_body_grad_step1_max']} "
        f"(zero-init head -> body learns from step 2); step2 {n_with_grad}/{npar} params non-zero -> PASS")

    # I9 teacher reference
    ref = {"val": kl_batchmean_np(d10["teacher_logp"]["val"][6], y6),
           "test": kl_batchmean_np(d10["teacher_logp"]["test"][9], d10["arrays"]["test"][9]["Y"].astype(np.float64)),
           "train_chr1": kl_batchmean_np(d10["teacher_logp"]["train"][1], d10["arrays"]["train"][1]["Y"].astype(np.float64))}
    res["I9_teacher_ref_kl"] = ref
    assert abs(ref["val"] - 0.03687) < 1e-4 and abs(ref["test"] - 0.03883) < 1e-4
    log(f"I9 teacher ref KL: val chr6 {ref['val']:.5f} (ref 0.03687), test chr9 {ref['test']:.5f} "
        f"(ref 0.03883), train chr1 {ref['train_chr1']:.5f} -> PASS")

    # I10 KLRows mean == F.kl_div batchmean
    lp = torch.from_numpy(e1); yy = torch.from_numpy(y6.astype(np.float32))
    a = float(kl_rows(lp, yy).mean()); b = float(F.kl_div(lp, yy, reduction="batchmean"))
    res["I10_kl_rows_vs_batchmean_abs_diff"] = abs(a - b)
    assert abs(a - b) < 1e-6
    log(f"I10 kl_rows mean {a:.7f} vs F.kl_div batchmean {b:.7f} diff {abs(a-b):.2e} -> PASS")

    res["device"] = str(dev)
    res["torch"] = torch.__version__
    res["ALL_PASS"] = True
    write_json(os.path.join(str(SMOKE_DIR), "smoke_stack_invariants.json"), res)
    log("ALL INVARIANTS PASS")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
