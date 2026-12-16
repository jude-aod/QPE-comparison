"""Build -> transpile -> execute -> record, for simulators and IBM hardware.

Execution targets (``target`` strings):
  ``ideal``                    noiseless Aer, all-to-all connectivity.
  ``noisy:<fake>``             Aer with the noise model of a fake IBM backend, e.g.
                               ``noisy:fake_torino``; transpiled to its coupling map.
  ``noisy:<fake>:idle``        same, plus explicit idle delays during mid-circuit
                               measurement / reset / feed-forward (see noise.py).
  ``ibm:<backend_name>``       real hardware via Qiskit Runtime SamplerV2 (see
                               scripts/hardware.py for the batch submit/retrieve flow).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from . import analysis, circuits, noise

FAKE_BACKENDS = {
    "fake_torino": "FakeTorino",
    "fake_fez": "FakeFez",
    "fake_marrakesh": "FakeMarrakesh",
    "fake_kingston": "FakeKingston",
    "fake_brisbane": "FakeBrisbane",
    "fake_sherbrooke": "FakeSherbrooke",
}


def get_fake_backend(name: str):
    from qiskit_ibm_runtime import fake_provider
    return getattr(fake_provider, FAKE_BACKENDS[name])()


@dataclass
class Job:
    method: str
    phi: float
    t: int
    kwargs: dict = field(default_factory=dict)
    circuit: QuantumCircuit | None = None
    transpiled: QuantumCircuit | None = None

    @property
    def label(self) -> str:
        extra = "".join(f"_{k}={v}" for k, v in sorted(self.kwargs.items()))
        return f"{self.method}_t{self.t}_phi{self.phi:.6f}{extra}"


def choose_patch(backend, size: int = 7) -> list[int]:
    """Pick one connected patch of physical qubits that every method will share.

    patch[0] is the system qubit: the qubit whose own readout error plus the best
    readout + CZ errors of its neighbours is smallest. The rest of the patch is filled
    breadth-first (nearest qubits first, ties broken by readout error), so
    patch[1:1+deg] are direct neighbours of the system qubit.
    Using one patch removes "which qubits did the transpiler pick" as a confounder
    when comparing methods.
    """
    tgt = backend.target
    cmap = backend.coupling_map
    twoq = next(n for n in ("cz", "ecr", "cx") if n in tgt.operation_names)

    def ro(q):
        ip = tgt["measure"].get((q,))
        return ip.error if ip is not None and ip.error is not None else 1.0

    def e2(a, b):
        ip = tgt[twoq].get((a, b)) or tgt[twoq].get((b, a))
        return ip.error if ip is not None and ip.error is not None else 1.0

    best, best_score = None, float("inf")
    for s in range(backend.num_qubits):
        nb = sorted(set(cmap.neighbors(s)), key=lambda n: ro(n) + e2(s, n))
        if len(nb) < 2:
            continue
        score = ro(s) + sum(ro(n) + e2(s, n) for n in nb[:2])
        if score < best_score:
            best, best_score = s, score
    patch, frontier = [best], [best]
    while len(patch) < size and frontier:
        nxt = []
        for q in frontier:
            cand = sorted((n for n in set(cmap.neighbors(q)) if n not in patch),
                          key=lambda n: ro(n) + e2(q, n))
            for n in cand:
                if n not in patch and len(patch) < size:
                    patch.append(n)
                    nxt.append(n)
        frontier = nxt
    return patch


def patch_layout(qc: QuantumCircuit, patch: list[int]) -> list[int]:
    """Initial layout for our circuits: ancillas on the patch neighbours, sys on patch[0]."""
    n_anc = qc.num_qubits - 1  # every builder puts the system qubit last
    return patch[1:1 + n_anc] + [patch[0]]


def transpile_for(qc: QuantumCircuit, backend=None, seed: int = 1234,
                  optimization_level: int = 3, patch: list[int] | None = None,
                  ) -> QuantumCircuit:
    if backend is None:
        return transpile(qc, basis_gates=["cx", "u", "p", "h", "x", "measure", "reset",
                                          "if_else", "delay"],
                         optimization_level=1, seed_transpiler=seed)
    layout = patch_layout(qc, patch) if patch else None
    return transpile(qc, backend=backend, optimization_level=optimization_level,
                     seed_transpiler=seed, initial_layout=layout)


def resource_summary(tqc: QuantumCircuit, backend=None) -> dict:
    """Counts that matter for noise, from a transpiled circuit (control flow included)."""
    ops: dict[str, int] = {}

    def walk(c: QuantumCircuit, mult: int = 1):
        for inst in c.data:
            op = inst.operation
            if op.name == "if_else":
                ops["if_else"] = ops.get("if_else", 0) + mult
                walk(op.blocks[0], mult)
                continue
            ops[op.name] = ops.get(op.name, 0) + mult

    walk(tqc)
    used = {q for inst in tqc.data for q in inst.qubits
            if inst.operation.name not in ("barrier", "delay")}
    twoq = sum(v for k, v in ops.items() if k in ("cz", "cx", "ecr", "swap", "cp"))
    out = {
        "n_qubits": len(used),
        "depth": tqc.depth(lambda i: i.operation.name not in ("barrier", "delay")),
        "two_qubit_gates": twoq,
        "mid_circuit_measure_or_reset": 0,
        "ops": ops,
    }
    # number of measure/reset that are followed by more work on the same qubit
    qidx = {q: i for i, q in enumerate(tqc.qubits)}
    last = {}
    for k, inst in enumerate(tqc.data):
        if inst.operation.name in ("barrier", "delay"):
            continue
        for q in inst.qubits:
            last[qidx[q]] = k
    out["mid_circuit_measure_or_reset"] = sum(
        1 for k, inst in enumerate(tqc.data)
        if inst.operation.name in ("measure", "reset")
        and any(last[qidx[q]] > k for q in inst.qubits))
    if backend is not None:
        out["est_duration_us"] = 1e6 * noise.estimated_duration(tqc, backend)
        layout = tqc.layout.final_index_layout() if tqc.layout is not None else None
        out["physical_qubits"] = layout
    return out


def _is_dynamic(qc: QuantumCircuit) -> bool:
    return any(inst.operation.name in ("if_else", "reset") for inst in qc.data) or \
        _has_mid_circuit_measure(qc)


def _has_mid_circuit_measure(qc: QuantumCircuit) -> bool:
    seen_measured = set()
    for inst in qc.data:
        name = inst.operation.name
        if name in ("barrier", "delay"):
            continue
        if name == "measure":
            seen_measured |= set(inst.qubits)
        elif seen_measured & set(inst.qubits):
            return True
    return False


def run_sim(jobs: list[Job], target: str = "ideal", shots: int = 4000, seed: int = 7,
            noise_scale: dict | None = None, ff_latency: float = noise.DEFAULT_FF_LATENCY,
            layout: str = "patch") -> list[dict]:
    """layout: 'patch' (all methods share one qubit patch, default) or 'free'."""
    """Run jobs on an Aer target and return one record per job (counts + resources)."""
    parts = target.split(":")
    backend = None
    idle = False
    if parts[0] == "ideal":
        sim = AerSimulator(seed_simulator=seed)
    elif parts[0] == "noisy":
        backend = get_fake_backend(parts[1])
        idle = len(parts) > 2 and parts[2] == "idle"
        nm = noise.noise_model(backend, **(noise_scale or {}))
        sim = AerSimulator(noise_model=nm, seed_simulator=seed)
    else:
        raise ValueError(f"run_sim cannot execute target {target!r}")

    patch = choose_patch(backend) if (backend is not None and layout == "patch") else None
    tqcs = []
    for job in jobs:
        job.circuit = job.circuit or circuits.build(job.method, job.phi, job.t, **job.kwargs)
        tqc = transpile_for(job.circuit, backend, patch=patch)
        if idle:
            tqc = noise.insert_idle_delays(tqc, backend, ff_latency)
        job.transpiled = tqc
        tqcs.append(tqc)

    # NOTE: static and dynamic circuits are submitted in *separate* batches on purpose.
    # With qiskit-aer 0.18.x and a full-device noise model, batching a dynamic circuit
    # (if_else) together with static circuits silently returns all-zero counts for the
    # static ones (found 2026-12-05; see tests/test_qpe.py::test_noisy_batch_regression).
    all_counts: list = [None] * len(tqcs)
    for want_dynamic in (False, True):
        idx = [i for i, q in enumerate(tqcs) if _is_dynamic(q) == want_dynamic]
        if idx:
            res = sim.run([tqcs[i] for i in idx], shots=shots).result()
            for k, i in enumerate(idx):
                all_counts[i] = res.get_counts(k)
    records = []
    for i, job in enumerate(jobs):
        raw = all_counts[i]
        counts = analysis.majority_counts(raw, job.t, job.kwargs.get("repeat", 1))
        records.append({
            "label": job.label, "method": job.method, "phi": job.phi, "t": job.t,
            "kwargs": job.kwargs, "target": target, "shots": shots,
            "noise_scale": noise_scale or {}, "ff_latency": ff_latency if idle else None,
            "layout": layout, "patch": patch,
            "counts": counts,
            **({"raw_counts": raw} if job.kwargs.get("repeat", 1) > 1 else {}),
            "resources": resource_summary(job.transpiled, backend),
        })
    return records
