"""Run the simulator experiments and write JSON records to results/.

Usage:
  python scripts/run_sims.py noiseless
  python scripts/run_sims.py noisy   --backend fake_torino
  python scripts/run_sims.py resources
  python scripts/run_sims.py ablation --backend fake_torino
  python scripts/run_sims.py latency  --backend fake_torino
  python scripts/run_sims.py all
"""

from __future__ import annotations

import argparse
import itertools
import time

from qpe import circuits, noise
from qpe.experiments import HYBRID_METHODS, METHODS, T_VALUES, phases_for, save
from qpe.runner import Job, get_fake_backend, resource_summary, run_sim, transpile_for


def jobs_for(methods, t_values, extra_kwargs=None):
    jobs = []
    for t in t_values:
        for pname, phi in phases_for(t).items():
            for m in methods:
                if m.startswith("hqpe") and int(m[4:]) >= t:
                    continue
                j = Job(m, phi, t, dict(extra_kwargs or {}))
                j.phase_name = pname
                jobs.append(j)
    return jobs


def tag(records, jobs, **extra):
    for r, j in zip(records, jobs):
        r["phase_name"] = getattr(j, "phase_name", None)
        r.update(extra)
    return records


def exp_noiseless(shots):
    jobs = jobs_for(METHODS + HYBRID_METHODS, T_VALUES)
    recs = tag(run_sim(jobs, "ideal", shots), jobs)
    print("noiseless ->", save(recs, "noiseless"))


def exp_noisy(backend, shots):
    recs = []
    for target in (f"noisy:{backend}", f"noisy:{backend}:idle"):
        for pm in ("native", "repeated"):
            jobs = jobs_for(METHODS + HYBRID_METHODS, T_VALUES, {"power_mode": pm})
            if pm == "repeated":  # repeated powers get long fast; keep t <= 5
                jobs = [j for j in jobs if j.t <= 5]
            recs += tag(run_sim(jobs, target, shots), jobs)
            print(f"  {target} {pm}: {len(jobs)} circuits")
    print("noisy ->", save(recs, f"noisy_{backend}"))


def exp_resources():
    recs = []
    for bname in ("fake_torino", "fake_fez", "fake_marrakesh"):
        backend = get_fake_backend(bname)
        for t, m, pm in itertools.product(T_VALUES, METHODS + HYBRID_METHODS + ["hqpe4", "hqpe5"],
                                          ("native", "repeated")):
            if m.startswith("hqpe") and int(m[4:]) >= t:
                continue
            qc = circuits.build(m, phases_for(t)["third"], t, power_mode=pm)
            for seed in range(5):  # transpiler is stochastic: keep the best of 5 seeds
                tqc = transpile_for(qc, backend, seed=seed)
                r = resource_summary(tqc, backend)
                r.update(backend=bname, method=m, t=t, power_mode=pm, seed=seed)
                recs.append(r)
        print(" resources:", bname)
    print("resources ->", save(recs, "resources"))


def exp_ablation(backend, shots):
    """Turn noise components on one at a time to attribute the error budget."""
    settings = {
        "full": dict(gate=1, readout=1, idle=1),
        "readout_only": dict(gate=0, readout=1, idle=0),
        "gate_only": dict(gate=0 + 1, readout=0, idle=0),
        "idle_only": dict(gate=0, readout=0, idle=1),
        "no_readout": dict(gate=1, readout=0, idle=1),
    }
    recs = []
    for name, sc in settings.items():
        jobs = jobs_for(METHODS + HYBRID_METHODS, T_VALUES)
        recs += tag(run_sim(jobs, f"noisy:{backend}:idle", shots, noise_scale=sc), jobs,
                    ablation=name)
        print("  ablation", name)
    print("ablation ->", save(recs, f"ablation_{backend}"))


def exp_crossover(backend, shots, t=5):
    """Scan readout-error and gate-error scale factors: where does IPE beat QPE?"""
    recs = []
    grid = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    for g, ro in itertools.product(grid, grid):
        jobs = [j for j in jobs_for(METHODS + HYBRID_METHODS, [t]) if j.phase_name == "exact"]
        recs += tag(run_sim(jobs, f"noisy:{backend}:idle", shots,
                            noise_scale=dict(gate=g, readout=ro, idle=1)), jobs,
                    gate_scale=g, readout_scale=ro)
    print("crossover ->", save(recs, f"crossover_{backend}"))


def exp_latency(backend, shots):
    """Sweep the assumed feed-forward latency (unknown hardware parameter)."""
    recs = []
    for lat in (0.0, 0.5e-6, 1e-6, 2e-6, 4e-6):
        jobs = [j for j in jobs_for(["ipe", "hqpe2", "qpe"], T_VALUES) if j.phase_name == "exact"]
        recs += tag(run_sim(jobs, f"noisy:{backend}:idle", shots, ff_latency=lat), jobs,
                    ff_latency_s=lat)
    print("latency ->", save(recs, f"latency_{backend}"))


def exp_inject(backend, shots):
    """Deliberate bit flips under ideal and device noise (hardware twin of suite 'inject')."""
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from hardware import injection_cases
    recs = []
    for target in ("ideal", f"noisy:{backend}:idle"):
        jobs = []
        for t in (4, 6):
            for pname in ("exact", "third", "halfbin"):
                phi = phases_for(t)[pname]
                for m, kw in [("qpe", {}), ("ipe", {})] + injection_cases(t):
                    j = Job(m, phi, t, dict(kw))
                    j.phase_name = pname
                    jobs.append(j)
        recs += tag(run_sim(jobs, target, shots), jobs)
    print("inject ->", save(recs, f"inject_{backend}"))


def exp_decode(backend, shots):
    """Extension: histograms for the decoder comparison (qpe, ipe, ipe with 3 votes)."""
    from qpe.experiments import GENERIC_PHASES
    jobs = []
    for t in (4, 5, 6):
        named = {**phases_for(t), **{f"generic{i}": ph for i, ph in enumerate(GENERIC_PHASES)}}
        for pname, phi in named.items():
            for m, kw in (("qpe", {}), ("ipe", {}), ("ipe", {"repeat": 3})):
                j = Job(m, phi, t, dict(kw))
                j.phase_name = pname
                jobs.append(j)
    recs = tag(run_sim(jobs, f"noisy:{backend}:idle", shots), jobs)
    print("decode ->", save(recs, f"decode_{backend}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["noiseless", "noisy", "resources", "ablation",
                                    "crossover", "latency", "inject", "decode", "all"])
    ap.add_argument("--backend", default="fake_torino")
    ap.add_argument("--shots", type=int, default=4000)
    a = ap.parse_args()
    t0 = time.time()
    todo = ["noiseless", "resources", "noisy", "ablation", "latency", "crossover", "inject", "decode"] \
        if a.exp == "all" else [a.exp]
    for e in todo:
        if e == "noiseless":
            exp_noiseless(a.shots)
        elif e == "resources":
            exp_resources()
        elif e == "noisy":
            exp_noisy(a.backend, a.shots)
        elif e == "ablation":
            exp_ablation(a.backend, a.shots)
        elif e == "crossover":
            exp_crossover(a.backend, a.shots)
        elif e == "latency":
            exp_latency(a.backend, a.shots)
        elif e == "inject":
            exp_inject(a.backend, a.shots)
        elif e == "decode":
            exp_decode(a.backend, a.shots)
    print(f"done in {time.time() - t0:.0f}s")
