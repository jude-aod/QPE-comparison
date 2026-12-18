"""Run the experiment on real IBM hardware (or rehearse it locally on a fake backend).

One-time setup (do this yourself; never commit your token):
    from qiskit_ibm_runtime import QiskitRuntimeService
    QiskitRuntimeService.save_account(channel="ibm_quantum_platform",
                                      token="<API key>", instance="<CRN or name>")

Typical flow:
    # 0. rehearse the whole pipeline offline on a fake device (no account needed)
    python scripts/hardware.py submit   --backend fake_torino --dry-run
    # 1. see what would be sent and roughly how much QPU time it needs
    python scripts/hardware.py plan     --backend ibm_fez
    # 2. submit (writes results/hw_<backend>_<stamp>_manifest.json with job ids)
    python scripts/hardware.py submit   --backend ibm_fez
    # 3. later: fetch results into the same record format the simulators produce
    python scripts/hardware.py retrieve --manifest results/hw_..._manifest.json
    # 4. re-simulate the *same transpiled circuits* with that day's calibration data
    python scripts/hardware.py twin     --manifest results/hw_..._manifest.json

What is submitted (default "core" suite = tier A, 30 circuits + 4 calibration):
  * methods qpe, ipe for t = 2..6 and the three phases of experiments.phases_for
  * readout calibration: |0> and |1> measured on each physical qubit used, plus a
    "measure twice" circuit to estimate mid-circuit (vs terminal) readout error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qpy, transpile

from qpe import circuits
from qpe.analysis import majority_counts
from qpe.experiments import RESULTS, T_VALUES, phases_for, save
from qpe.runner import FAKE_BACKENDS, choose_patch, get_fake_backend, patch_layout, resource_summary

# Tier A = needed for the core project goal; tier B = optional extension.
# Submit tier A first. Only add tier B if QPU budget remains (see PLAN.md / AGENTS.md).
SUITES = {
    # --- tier A (core): both methods, t = 2..6, three phases (30 circuits + calibration)
    "core": dict(tier="A", methods=["qpe", "ipe"], t_values=T_VALUES,
                 phases=["exact", "third", "halfbin"], power_modes=["native"]),
    # --- tier B (extension) ------------------------------------------------------------
    # decoders: generic phases for the histogram-fit decoders, incl. 3-vote IPE baseline
    "decode": dict(tier="B", decode=True, t_values=[4, 6]),
    # deliberate bit flips: tests the feed-forward error-propagation model
    "inject": dict(tier="B", t_values=[4, 6], phases=["exact", "halfbin"], inject=True),
    # smaller extras
    "hybrid": dict(tier="B", methods=["hqpe2"], t_values=[3, 4, 5, 6],
                   phases=["exact", "third", "halfbin"], power_modes=["native"]),
    "repeated": dict(tier="B", methods=["qpe", "ipe"], t_values=[2, 3, 4],
                     phases=["exact"], power_modes=["repeated"]),
    "condx": dict(tier="B", methods=["ipe"], t_values=T_VALUES, phases=["exact"],
                  power_modes=["native"], extra={"reset_mode": "cond_x"}),
    # --- smoke test: 2 tiny circuits, to check account/backend work before spending budget
    "smoke": dict(tier="-", methods=["qpe", "ipe"], t_values=[2], phases=["exact"],
                  power_modes=["native"]),
}


def injection_cases(t: int) -> list[tuple[str, dict]]:
    """(method, kwargs) pairs: flip the first-measured bit (j = t-1) and the next one."""
    cases = []
    for j in (t - 1, t - 2):
        cases += [("qpe", {"inject": (j,)}), ("ipe", {"inject": (j,)})]
    cases.append(("qpe", {"inject_early": (t - 1,)}))
    return cases


def get_backend(name: str):
    if name in FAKE_BACKENDS:
        return get_fake_backend(name)
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService().backend(name)


def build_suite(suite: str) -> list[dict]:
    cfg = SUITES[suite]
    items = []
    if cfg.get("decode"):
        from qpe.experiments import GENERIC_PHASES
        for t in cfg["t_values"]:
            for i, phi in enumerate(GENERIC_PHASES):
                for m, kw in (("qpe", {}), ("ipe", {}), ("ipe", {"repeat": 3})):
                    items.append(dict(kind="qpe", method=m, t=t, phi=phi,
                                      phase_name=f"generic{i}", kwargs=kw,
                                      circuit=circuits.build(m, phi, t, **kw)))
        return items
    if cfg.get("inject"):
        for t in cfg["t_values"]:
            for pname in cfg["phases"]:
                phi = phases_for(t)[pname]
                for m, kw in injection_cases(t):
                    items.append(dict(kind="qpe", method=m, t=t, phi=phi, phase_name=pname,
                                      kwargs=kw, circuit=circuits.build(m, phi, t, **kw)))
        return items
    for t in cfg["t_values"]:
        for pname in cfg["phases"]:
            phi = phases_for(t)[pname]
            for m in cfg["methods"]:
                if m.startswith("hqpe") and int(m[4:]) >= t:
                    continue
                for pm in cfg["power_modes"]:
                    kw = {"power_mode": pm, **cfg.get("extra", {})}
                    qc = circuits.build(m, phi, t, **kw)
                    items.append(dict(kind="qpe", method=m, t=t, phi=phi, phase_name=pname,
                                      kwargs=kw, circuit=qc))
    return items


def readout_calibration(physical_qubits: list[int], n_device_qubits: int) -> list[dict]:
    """|0>/|1> preparation on each used qubit, and measure-twice for mid-circuit readout."""
    cals = []
    for prep in (0, 1):
        qr = QuantumRegister(n_device_qubits, "q")
        cr = ClassicalRegister(len(physical_qubits), "c")
        qc = QuantumCircuit(qr, cr, name=f"cal_prep{prep}")
        for i, q in enumerate(physical_qubits):
            if prep:
                qc.x(qr[q])
            qc.measure(qr[q], cr[i])
        cals.append(dict(kind="cal", prep=prep, qubits=physical_qubits, circuit=qc,
                         pre_transpiled=True))
    for prep in (0, 1):  # measure, wait, measure again: mid-circuit measurement quality
        qr = QuantumRegister(n_device_qubits, "q")
        cr = ClassicalRegister(2 * len(physical_qubits), "c")
        qc = QuantumCircuit(qr, cr, name=f"cal_twice{prep}")
        for i, q in enumerate(physical_qubits):
            if prep:
                qc.x(qr[q])
            qc.measure(qr[q], cr[2 * i])
            qc.measure(qr[q], cr[2 * i + 1])
        cals.append(dict(kind="cal_twice", prep=prep, qubits=physical_qubits, circuit=qc,
                         pre_transpiled=True))
    return cals


def prepare(backend, suites: list[str], seed: int, optimization_level: int,
            layout: str = "patch"):
    items = [it for s in suites for it in build_suite(s)]
    patch = choose_patch(backend, 7) if layout == "patch" else None
    if patch:
        print("shared qubit patch (sys first):", patch)
    used = set()
    for it in items:
        it["transpiled"] = transpile(it["circuit"], backend=backend,
                                     optimization_level=optimization_level,
                                     seed_transpiler=seed,
                                     initial_layout=patch_layout(it["circuit"], patch) if patch else None)
        it["patch"] = patch
        it["resources"] = resource_summary(it["transpiled"], backend)
        used |= set(it["resources"]["physical_qubits"] or [])
    cals = readout_calibration(sorted(used), backend.num_qubits)
    for c in cals:
        c["transpiled"] = transpile(c["circuit"], backend=backend, optimization_level=0,
                                    initial_layout=list(range(backend.num_qubits)))
    return items + cals


def estimate_qpu_seconds(items, shots: int, rep_delay_s: float = 250e-6) -> float:
    """Very rough: per shot = rep_delay + circuit duration; plus ~2 s per circuit overhead."""
    total = 0.0
    for it in items:
        dur = it.get("resources", {}).get("est_duration_us", 5.0) * 1e-6
        total += shots * (rep_delay_s + dur) + 2.0
    return total


def cmd_plan(a):
    backend = get_backend(a.backend)
    items = prepare(backend, a.suite, a.seed, a.opt, a.layout)
    print(f"{len(items)} circuits x {a.shots} shots on {backend.name}")
    for it in items:
        r = it.get("resources")
        if r:
            print(f"  {it['method']:6s} t={it['t']} {it['phase_name']:8s} "
                  f"2q={r['two_qubit_gates']:3d} depth={r['depth']:4d} "
                  f"mcm={r['mid_circuit_measure_or_reset']:2d} dur={r['est_duration_us']:.1f}us "
                  f"qubits={r['physical_qubits']}")
        else:
            print(f"  {it['kind']} prep={it['prep']} qubits={it['qubits']}")
    print(f"rough QPU time estimate: {estimate_qpu_seconds(items, a.shots) / 60:.1f} min")


def _manifest_entry(it, idx):
    return {k: it[k] for k in ("kind", "method", "t", "phi", "phase_name", "kwargs",
                               "resources", "prep", "qubits", "patch") if k in it} | {"pub_index": idx}


def cmd_submit(a):
    backend = get_backend(a.backend)
    items = prepare(backend, a.suite, a.seed, a.opt, a.layout)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = RESULTS / f"hw_{backend.name}_{stamp}"
    RESULTS.mkdir(exist_ok=True)
    with open(f"{base}_circuits.qpy", "wb") as f:
        qpy.dump([it["transpiled"] for it in items], f)

    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=backend)
    if a.dd:
        sampler.options.dynamical_decoupling.enable = True
        sampler.options.dynamical_decoupling.sequence_type = "XpXm"
    job_ids, pub_index, jobs = [], [], {}
    for start in range(0, len(items), a.chunk):
        chunk = items[start:start + a.chunk]
        job = sampler.run([it["transpiled"] for it in chunk], shots=a.shots)
        job_ids.append(job.job_id())
        jobs[job.job_id()] = job
        pub_index += [(len(job_ids) - 1, i) for i in range(len(chunk))]
        print("submitted", job.job_id(), f"({len(chunk)} circuits)")

    manifest = {
        "backend": backend.name, "stamp": stamp, "shots": a.shots, "suites": a.suite,
        "seed": a.seed, "optimization_level": a.opt, "dd": a.dd, "job_ids": job_ids,
        "dry_run": a.backend in FAKE_BACKENDS,
        "entries": [_manifest_entry(it, i) | {"job": pub_index[i][0], "pos": pub_index[i][1]}
                    for i, it in enumerate(items)],
        "calibration": snapshot_calibration(backend, sorted({q for it in items
                                                             for q in (it.get("resources") or {}).get("physical_qubits") or []})),
    }
    Path(f"{base}_manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    print("manifest ->", f"{base}_manifest.json")
    if manifest["dry_run"]:  # fake backends run locally and synchronously
        a.manifest = f"{base}_manifest.json"
        cmd_retrieve(a, jobs=jobs)


def snapshot_calibration(backend, qubits):
    """Error rates and coherence times of the qubits we used, at submission time."""
    tgt = backend.target
    snap = {}
    for q in qubits:
        qp = tgt.qubit_properties[q] if tgt.qubit_properties else None
        m = tgt["measure"].get((q,)) if "measure" in tgt.operation_names else None
        sx = tgt["sx"].get((q,)) if "sx" in tgt.operation_names else None
        snap[q] = {"t1": getattr(qp, "t1", None), "t2": getattr(qp, "t2", None),
                   "readout_error": getattr(m, "error", None),
                   "measure_duration": getattr(m, "duration", None),
                   "sx_error": getattr(sx, "error", None)}
    for name in ("cz", "ecr", "cx"):
        if name in tgt.operation_names:
            snap[f"{name}_errors"] = {f"{k[0]}-{k[1]}": v.error for k, v in tgt[name].items()
                                      if v is not None and set(k) <= set(qubits)}
    return snap


def cmd_retrieve(a, jobs=None):
    man = json.loads(Path(a.manifest).read_text())
    if jobs is None:
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService()
        jobs = {jid: service.job(jid) for jid in man["job_ids"]}
    results = {jid: jobs[jid].result() for jid in man["job_ids"]}
    records = []
    for e in man["entries"]:
        res = results[man["job_ids"][e["job"]]][e["pos"]]
        raw = res.data.c.get_counts()
        rep = (e.get("kwargs") or {}).get("repeat", 1)
        counts = majority_counts(raw, e["t"], rep) if e.get("kind") == "qpe" else raw
        rec = dict(e, target=f"ibm:{man['backend']}", shots=man["shots"], counts=counts,
                   **({"raw_counts": raw} if rep > 1 else {}),
                   label=f"{e.get('method', e['kind'])}_t{e.get('t')}_{e.get('phase_name')}")
        records.append(rec)
    name = Path(a.manifest).name.replace("_manifest.json", "_results")
    print("results ->", save(records, name))


def cmd_twin(a):
    """Simulate the exact transpiled circuits with a noise model of the backend as it is now."""
    from qiskit_aer import AerSimulator
    from qpe.noise import insert_idle_delays, noise_model
    man = json.loads(Path(a.manifest).read_text())
    backend = get_backend(man["backend"]) if not man["dry_run"] else get_fake_backend(man["backend"])
    with open(Path(a.manifest).with_name(Path(a.manifest).name.replace("_manifest.json", "_circuits.qpy")), "rb") as f:
        tqcs = qpy.load(f)
    sim = AerSimulator(noise_model=noise_model(backend), seed_simulator=1)
    records = []
    for e, tqc in zip(man["entries"], tqcs):
        if a.idle:
            tqc = insert_idle_delays(tqc, backend, a.ff_latency)
        raw = sim.run(tqc, shots=man["shots"]).result().get_counts()
        rep = (e.get("kwargs") or {}).get("repeat", 1)
        counts = majority_counts(raw, e["t"], rep) if e.get("kind") == "qpe" else raw
        records.append(dict(e, target=f"twin:{man['backend']}" + (":idle" if a.idle else ""),
                            shots=man["shots"], counts=counts))
    name = Path(a.manifest).name.replace("_manifest.json", "_twin" + ("_idle" if a.idle else ""))
    print("twin ->", save(records, name))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "submit"):
        p = sub.add_parser(name)
        p.add_argument("--backend", required=True, help="ibm_* name, or fake_* for a dry run")
        p.add_argument("--suite", nargs="+", default=["core"], choices=list(SUITES))
        p.add_argument("--shots", type=int, default=4000)
        p.add_argument("--seed", type=int, default=1234)
        p.add_argument("--opt", type=int, default=3)
        p.add_argument("--chunk", type=int, default=100, help="circuits per job")
        p.add_argument("--dd", action="store_true", help="enable dynamical decoupling")
        p.add_argument("--dry-run", action="store_true", help="(implied by fake_* backends)")
        p.add_argument("--layout", choices=["patch", "free"], default="patch",
                       help="patch: every method on the same qubits (default)")
    p = sub.add_parser("retrieve")
    p.add_argument("--manifest", required=True)
    p = sub.add_parser("twin")
    p.add_argument("--manifest", required=True)
    p.add_argument("--idle", action="store_true")
    p.add_argument("--ff-latency", type=float, default=1e-6)
    a = ap.parse_args()
    {"plan": cmd_plan, "submit": cmd_submit, "retrieve": cmd_retrieve, "twin": cmd_twin}[a.cmd](a)
