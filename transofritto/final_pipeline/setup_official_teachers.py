#!/usr/bin/env python
"""Copy the official Soffritto checkpoints into ``transofritto/data/teachers/official/``.

Canonical names: ``{cell}_intra_cell_line_model.pth`` / ``{cell}_left_out_model.pth`` with a
``*_hyperparameters.json`` next to each and a ``MANIFEST.json`` (sha256, sizes, hidden/layers,
param counts, strict-load verification).  Originals are only read, never modified.  Idempotent:
an existing copy with the right sha256 is not re-copied.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Any, Dict

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    __package__ = "transofritto.final_pipeline"

import torch

from transofritto.hic_hybrid.data import file_sha256
from transofritto.hic_hybrid.exp import now_iso
from transofritto.multiarch_hic.models import SoffrittoBiLSTM

from .cells import OFFICIAL_TEACHERS, official_teacher_path, official_teacher_source
from .paths import OFFICIAL_TEACHERS_DIR


def verify_checkpoint(path: str, hidden: int, layers: int) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    m = SoffrittoBiLSTM(input_dim=9, hidden_dim=int(hidden), num_layers=int(layers), num_classes=16)
    m.load_state_dict(state, strict=True)          # raises if any key/shape differs
    params = int(sum(p.numel() for p in m.parameters()))
    return {"strict_load": True, "params": params, "state_dict_keys": len(state)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force", action="store_true", help="re-copy even if sha matches")
    a = p.parse_args(argv)
    os.makedirs(OFFICIAL_TEACHERS_DIR, exist_ok=True)
    manifest: Dict[str, Any] = {"created_at": now_iso(), "dir": str(OFFICIAL_TEACHERS_DIR),
                                "note": "Official Soffritto checkpoints (copies; originals untouched). "
                                        "kind=intra -> intra-cell-line teacher; kind=left_out -> LOCLO teacher "
                                        "for the cell being held out.", "checkpoints": []}
    for (kind, cell), e in OFFICIAL_TEACHERS.items():
        src = official_teacher_source(kind, cell)
        dst = official_teacher_path(kind, cell)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"official source checkpoint missing: {src}")
        src_sha = file_sha256(src)
        if a.force or not os.path.isfile(dst) or file_sha256(dst) != src_sha:
            shutil.copyfile(src, dst)
        dst_sha = file_sha256(dst)
        if dst_sha != src_sha:
            raise AssertionError(f"copy sha mismatch for {dst}")
        hp = {"hidden_size": int(e["hidden"]), "num_layers": int(e["layers"])}
        hp_dst = os.path.splitext(dst)[0] + "_hyperparameters.json"
        with open(hp_dst, "w") as f:
            json.dump(hp, f, indent=4)
        ver = verify_checkpoint(dst, hp["hidden_size"], hp["num_layers"])
        if ver["params"] != int(e["params"]):
            raise AssertionError(f"param count mismatch for {kind}/{cell}: {ver['params']} != {e['params']}")
        manifest["checkpoints"].append({
            "kind": kind, "cell": cell, "file": os.path.basename(dst), "path": dst,
            "source": src, "sha256": dst_sha, "bytes": os.path.getsize(dst),
            "hidden": hp["hidden_size"], "layers": hp["num_layers"],
            "params": ver["params"], **{k: ver[k] for k in ("strict_load", "state_dict_keys")},
        })
        print(f"[official] {kind:8s} {cell:7s} hidden={hp['hidden_size']:3d} layers={hp['num_layers']} "
              f"params={ver['params']:8d} sha256={dst_sha[:16]} -> {dst}")
    man_path = os.path.join(str(OFFICIAL_TEACHERS_DIR), "MANIFEST.json")
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[official] manifest -> {man_path} ({len(manifest['checkpoints'])} checkpoints)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
