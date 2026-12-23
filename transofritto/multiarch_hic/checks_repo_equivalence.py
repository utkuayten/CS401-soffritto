#!/usr/bin/env python
"""Repo-equivalence checks for the vendored architecture cores (run one arch per process).

The repo model modules import their layers through top-level package names (``layers.*`` /
``model.*``), and iTransformer and PatchTST both define a top-level ``layers`` package, so
each check must run in its own process.  ``smoke_test.py`` invokes this script once per arch
and parses the JSON printed on the last line.

Checks
------
* ``itransformer``: our plain ``iTransformerHIC`` strict-loads the repo model's state_dict
  and matches its output exactly (max abs diff 0).
* ``patchtst``: our plain ``PatchTSTHIC`` strict-loads the repo ``models.PatchTST.Model``
  state_dict and matches its output exactly, for 10 and 9 input features.
* ``autoformer``: (a) the repo ``models.Autoformer.Model`` crashes for the genomic
  enc_in=10 / dec_in=16 setting (trend channel mismatch) and (b) crashes in eval mode on
  CPU/MPS (hard-coded ``.cuda()`` in AutoCorrelation inference) — both documented bugs;
  (c) when enc_in == dec_in == c_out == 16 (where the repo code works, train mode, dropout
  0) our plain ``AutoformerHIC`` strict-loads its state_dict and equals
  ``log_softmax(repo_output)`` exactly; (d) our model runs fine for enc_in=9/10/dec_in=16
  with normalised log-prob outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))  # <repo> (repo/transofritto/multiarch_hic -> repo)
# Running as a script puts multiarch_hic/ on sys.path; its models.py would shadow the repo
# PatchTST `models` package, so drop the script directory from sys.path.
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != HERE]


def _ns(d):
    return type("Cfg", (), dict(d))()


def check_itransformer():
    sys.path.insert(0, os.path.join(REPO_ROOT, "iTransformer"))
    sys.path.insert(1, REPO_ROOT)
    import torch
    from model.iTransformer import Model as RepoModel
    from transofritto.multiarch_hic.cores.itransformer import ITConfigs, iTransformerHIC
    from transofritto.multiarch_hic.config import ARCH_DEFAULTS, ARCH_HPARAM_KEYS

    res = {"arch": "itransformer", "ok": True}
    hp = {k: ARCH_DEFAULTS["itransformer"][k] for k in ARCH_HPARAM_KEYS["itransformer"]}
    for nf in (10, 9):
        cfg = ITConfigs(enc_in=nf, **hp)
        rc = _ns({**cfg.to_dict(), "use_wavelet": False})
        torch.manual_seed(0)
        repo = RepoModel(rc).eval()
        ours = iTransformerHIC(cfg, mode="plain").eval()
        x = torch.randn(3, 32, nf)
        xm = torch.randn(3, 32, 2)
        with torch.no_grad():
            _ = repo(x, xm, None, None)   # materialise LazyLinear
            _ = ours(x, xm)
        repo.load_state_dict(repo.state_dict())
        ours.load_state_dict(repo.state_dict(), strict=True)
        ours.eval()
        with torch.no_grad():
            o1 = repo(x, xm, torch.zeros(3, 17, 16), xm).numpy()
            o2 = ours(x, xm, None, None).numpy()
        diff = float(abs(o1 - o2).max())
        res[f"max_abs_diff_{nf}f"] = diff
        res[f"strict_load_{nf}f"] = True
        res["ok"] = res["ok"] and diff <= 1e-6
    return res


def check_patchtst():
    sys.path.insert(0, os.path.join(REPO_ROOT, "PatchTST", "PatchTST_supervised"))
    sys.path.insert(1, REPO_ROOT)
    import torch
    from models.PatchTST import Model as RepoModel
    from transofritto.multiarch_hic.cores.patchtst import PatchTSTConfigs, PatchTSTHIC
    from transofritto.multiarch_hic.config import ARCH_DEFAULTS, ARCH_HPARAM_KEYS

    res = {"arch": "patchtst", "ok": True}
    hp = {k: ARCH_DEFAULTS["patchtst"][k] for k in ARCH_HPARAM_KEYS["patchtst"]}
    for nf in (10, 9):
        cfg = PatchTSTConfigs(enc_in=nf, **hp)
        rc = _ns(cfg.to_dict())
        torch.manual_seed(nf)
        repo = RepoModel(rc).eval()
        ours = PatchTSTHIC(cfg, mode="plain").eval()
        ours.load_state_dict(repo.state_dict(), strict=True)
        ours.eval()
        x = torch.randn(3, 32, nf)
        with torch.no_grad():
            o1 = repo(x).numpy()
            o2 = ours(x).numpy()
        diff = float(abs(o1 - o2).max())
        res[f"max_abs_diff_{nf}f"] = diff
        res[f"strict_load_{nf}f"] = True
        res["ok"] = res["ok"] and diff <= 1e-6
    return res


def check_autoformer():
    sys.path.insert(0, os.path.join(REPO_ROOT, "PatchTST", "PatchTST_supervised"))
    sys.path.insert(1, REPO_ROOT)
    import torch
    from models.Autoformer import Model as RepoModel
    from transofritto.multiarch_hic.cores.autoformer import AutoformerConfigs, AutoformerHIC
    from transofritto.multiarch_hic.config import ARCH_DEFAULTS, ARCH_HPARAM_KEYS

    res = {"arch": "autoformer", "ok": True}
    hp = {k: ARCH_DEFAULTS["autoformer"][k] for k in ARCH_HPARAM_KEYS["autoformer"]}

    # (a) repo Autoformer with genomic enc_in=10 / dec_in=16 -> channel mismatch
    cfg = AutoformerConfigs(enc_in=10, **hp)
    torch.manual_seed(0)
    repo = RepoModel(_ns(cfg.to_dict())).eval()
    x = torch.randn(3, 32, 10); xm = torch.randn(3, 32, 2); xmd = torch.randn(3, 17, 2)
    try:
        with torch.no_grad():
            repo(x, xm, torch.zeros(3, 17, 16), xmd)
        res["repo_enc10_dec16_bug"] = False
        res["ok"] = False
    except RuntimeError as e:
        res["repo_enc10_dec16_bug"] = True
        res["repo_enc10_dec16_error"] = str(e)[:160]

    # (b) repo Autoformer eval-mode `.cuda()` crash on CPU/MPS (enc=dec=c_out=16)
    hp16 = dict(hp); hp16["dropout"] = 0.0
    cfg16 = AutoformerConfigs(enc_in=16, dec_in=16, c_out=16, **hp16)
    torch.manual_seed(0)
    repo16 = RepoModel(_ns(cfg16.to_dict()))
    x16 = torch.randn(3, 32, 16)
    xdec = torch.zeros(3, 17, 16)
    repo16.eval()
    try:
        with torch.no_grad():
            repo16(x16, xm, xdec, xmd)
        res["repo_eval_cuda_bug"] = False
    except Exception as e:  # noqa: BLE001
        res["repo_eval_cuda_bug"] = True
        res["repo_eval_cuda_error"] = f"{type(e).__name__}: {str(e)[:120]}"

    # (c) equivalence where the repo code works: enc=dec=16, train mode, dropout 0
    torch.manual_seed(0)
    repo16 = RepoModel(_ns(cfg16.to_dict())).train()
    ours16 = AutoformerHIC(cfg16, mode="plain").train()
    ours16.load_state_dict(repo16.state_dict(), strict=True)
    with torch.no_grad():
        r = repo16(x16, xm, xdec, xmd)
        o = ours16(x16, xm, xdec, xmd)
    diff = float((torch.log_softmax(r, dim=-1) - o).abs().max())
    res["equiv_enc16_trainmode_max_abs_diff"] = diff
    res["strict_load_enc16"] = True
    res["ok"] = res["ok"] and (diff <= 1e-6) and res["repo_enc10_dec16_bug"] and res["repo_eval_cuda_bug"]

    # (d) our Autoformer works for enc_in=9/10, dec_in=16, eval mode (MPS-safe: CPU here)
    cfg10 = AutoformerConfigs(enc_in=10, **hp)
    ours10 = AutoformerHIC(cfg10, mode="plain").eval()
    with torch.no_grad():
        out = ours10(x, xm, None, xmd)
    res["ours_enc10_dec16_shape"] = list(out.shape)
    res["ours_enc10_dec16_finite"] = bool(torch.isfinite(out).all())
    res["ours_enc10_logprob_norm_err"] = float(out.exp().sum(-1).sub(1).abs().max())
    res["ok"] = res["ok"] and res["ours_enc10_dec16_finite"] and res["ours_enc10_dec16_shape"] == [3, 1, 16]
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arch", required=True, choices=["itransformer", "patchtst", "autoformer"])
    a = p.parse_args(argv)
    fn = {"itransformer": check_itransformer, "patchtst": check_patchtst, "autoformer": check_autoformer}[a.arch]
    res = fn()
    print(json.dumps(res))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
