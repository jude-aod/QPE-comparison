"""Extension: compare decoders on a results file (simulation OR hardware).

    python scripts/decode_eval.py decode_fake_torino            # simulated histograms
    python scripts/decode_eval.py hw_ibm_xxx_..._results         # real hardware

Readout errors used by the noise-aware decoders:
  * hardware files: measured by the calibration circuits stored in the same file
    (kind == "cal"), i.e. asymmetric p(1|0), p(0|1) per physical qubit;
  * simulation files: the fake backend's reported (symmetric) readout error.
Writes results/decode_eval_<name>.json and prints a summary table.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from qpe import decoders as D
from qpe.experiments import RESULTS, load, save
from qpe.runner import get_fake_backend


def readout_for(rec, cal_records, backend_cache):
    method = rec["method"]
    t = rec["t"]
    phys = rec["resources"]["physical_qubits"]
    if cal_records:
        ro = D.readout_from_cal_records(cal_records, method, t, phys)
    else:
        name = rec["target"].split(":")[1]
        if name not in backend_cache:
            backend_cache[name] = get_fake_backend(name)
        ro = D.readout_from_target(backend_cache[name], method, t, phys)
    rep = (rec.get("kwargs") or {}).get("repeat", 1)
    return ro.voted(rep) if rep > 1 else ro


def main(name: str, n_batches: int, methods: list[str]):
    recs = load(name)
    cal = [r for r in recs if r.get("kind") == "cal"]
    cache: dict = {}
    rows = []
    for r in recs:
        if r.get("kind", "qpe") != "qpe" or r["method"] not in methods:
            continue
        kw = r.get("kwargs") or {}
        if kw.get("inject") or kw.get("inject_early") or kw.get("power_mode", "native") != "native":
            continue
        ro = readout_for(r, cal, cache)
        h = D.counts_vector(r["counts"], r["t"])
        res = D.evaluate(h, r["phi"], r["t"], r["method"], ro, n_batches=n_batches)
        variant = r["method"] + (f"_vote{kw['repeat']}" if kw.get("repeat", 1) > 1 else "")
        for dec, m in res.items():
            rows.append(dict(variant=variant, t=r["t"], phase_name=r["phase_name"], phi=r["phi"],
                             decoder=dec, shots=int(h.sum()), batch_shots=int(h.sum()) // n_batches,
                             **m))
    save(rows, f"decode_eval_{name}")
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    generic = df[df.phase_name.str.startswith("generic") | (df.phase_name == "third")]
    print("Mean |error| in grid steps (x 2^t), generic phases, per batch of "
          f"{df.batch_shots.iloc[0]} shots:")
    print((generic.assign(e=generic.mean_abs_err * 2**generic.t)
           .pivot_table(index=["variant", "t"], columns="decoder", values="e")
           .round(3).to_string()))
    print("\nFull-data (all shots) |error| in grid steps, worst over generic phases:")
    print((generic.assign(e=generic.full_data_err * 2**generic.t)
           .pivot_table(index=["variant", "t"], columns="decoder", values="e", aggfunc="max")
           .round(3).to_string()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="results/<name>.json")
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--methods", nargs="+", default=["qpe", "ipe"])
    a = ap.parse_args()
    main(a.name, a.batches, a.methods)
