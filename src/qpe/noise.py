"""Noise models and idle-time handling for simulating IBM hardware with Aer.

Why this module exists
----------------------
``NoiseModel.from_backend`` attaches errors to gates, measurements and ``delay``
instructions, but a qubit that simply *waits* gets no error unless the circuit
contains an explicit delay. For ordinary circuits Qiskit's scheduler inserts those
delays; for dynamic circuits (mid-circuit measurement + ``if_else``) Qiskit refuses
to schedule. Iterative QPE is exactly the case where waiting matters: the system
qubit sits in |1> (and decays toward |0>) during every mid-circuit measurement,
reset and feed-forward decision. ``insert_idle_delays`` adds those delays so the
simulator can see that error.
"""

from __future__ import annotations

import copy

from qiskit import QuantumCircuit
from qiskit.circuit import Delay, IfElseOp
from qiskit_aer.noise import NoiseModel

# Assumed classical feed-forward latency for one if_else decision. IBM documents
# this as hardware dependent; treat it as a model parameter and sweep it.
DEFAULT_FF_LATENCY = 1.0e-6


def scaled_backend(backend, gate: float = 1.0, readout: float = 1.0, idle: float = 1.0):
    """Deep copy of a (fake) backend with error components scaled.

    gate    : multiplies every 1q/2q gate error rate.
    readout : multiplies measurement error rates.
    idle    : multiplies decoherence rates (T1 and T2 are divided by it).
    Setting a factor to 0 switches that component off (idle=0 -> T1=T2=inf).
    """
    b = copy.deepcopy(backend)
    tgt = b.target
    for name in tgt.operation_names:
        if name in ("delay", "if_else", "for_loop", "switch_case", "while_loop"):
            continue
        factor = readout if name == "measure" else gate
        if name == "reset":
            factor = readout
        props = tgt[name]
        for qargs, ip in props.items():
            if ip is None or ip.error is None:
                continue
            ip.error = min(ip.error * factor, 0.75)
    for qp in tgt.qubit_properties or []:
        if qp is None:
            continue
        if idle == 0:
            qp.t1, qp.t2 = 1e9, 1e9
        else:
            if qp.t1 is not None:
                qp.t1 = qp.t1 / idle
            if qp.t2 is not None:
                qp.t2 = qp.t2 / idle
    return b


def noise_model(backend, gate: float = 1.0, readout: float = 1.0, idle: float = 1.0,
                ) -> NoiseModel:
    """Noise model of ``backend`` with optional component scaling (see scaled_backend)."""
    b = scaled_backend(backend, gate, readout, idle) if (gate, readout, idle) != (1, 1, 1) else backend
    return NoiseModel.from_backend(
        b,
        gate_error=gate > 0,
        readout_error=readout > 0,
        thermal_relaxation=idle > 0,
    )


def _duration(target, name: str, qubit: int) -> float:
    try:
        ip = target[name][(qubit,)]
        if ip is not None and ip.duration:
            return float(ip.duration)
    except KeyError:
        pass
    return 0.0


def insert_idle_delays(tqc: QuantumCircuit, backend,
                       ff_latency: float = DEFAULT_FF_LATENCY) -> QuantumCircuit:
    """Add explicit delays on waiting qubits of a transpiled dynamic circuit.

    Model (serial; exact for IPE, an over-estimate when ops could overlap):
      * a mid-circuit ``measure`` or ``reset`` on qubit q makes every other active
        qubit wait for its duration (consecutive measures form one parallel layer);
      * each ``if_else`` makes every active qubit wait ``ff_latency`` (the decision
        time); its body is then executed normally.
    Terminal measurements add nothing (nothing waits after them).
    """
    target = backend.target
    dt = backend.dt
    qidx = {q: i for i, q in enumerate(tqc.qubits)}
    active = sorted({qidx[q] for inst in tqc.data for q in inst.qubits
                     if inst.operation.name not in ("barrier", "delay")})
    # last index at which each qubit is used, to identify terminal measurements
    last_use: dict[int, int] = {}
    for k, inst in enumerate(tqc.data):
        if inst.operation.name in ("barrier", "delay"):
            continue
        for q in inst.qubits:
            last_use[qidx[q]] = k

    out = tqc.copy_empty_like()
    pending_layer: dict[int, float] = {}  # qubit -> duration of current measure layer

    def flush():
        if not pending_layer:
            return
        dur = max(pending_layer.values())
        for q in active:
            if q not in pending_layer:
                out.append(Delay(int(round(dur / dt)), unit="dt"), [tqc.qubits[q]])
        pending_layer.clear()

    for k, inst in enumerate(tqc.data):
        name = inst.operation.name
        qs = [qidx[q] for q in inst.qubits]
        if name in ("measure", "reset") and any(last_use[q] > k for q in qs):
            out.append(inst)
            for q in qs:
                pending_layer[q] = max(pending_layer.get(q, 0.0), _duration(target, name, q))
            continue
        if name in ("measure", "reset"):  # terminal: no waiting afterwards
            out.append(inst)
            continue
        flush()
        if isinstance(inst.operation, IfElseOp):
            for q in active:
                out.append(Delay(int(round(ff_latency / dt)), unit="dt"), [tqc.qubits[q]])
        out.append(inst)
    flush()
    return out


def estimated_duration(tqc: QuantumCircuit, backend,
                       ff_latency: float = DEFAULT_FF_LATENCY) -> float:
    """Rough serial wall-clock estimate (seconds) of one shot of a transpiled circuit.

    Uses the critical path over qubits with gate durations from the target, with
    if_else costing ``ff_latency`` plus its body. Good enough for comparing methods.
    """
    target = backend.target
    qidx = {q: i for i, q in enumerate(tqc.qubits)}
    clock: dict[int, float] = {}

    def run(circ: QuantumCircuit, qmap):
        for inst in circ.data:
            op = inst.operation
            qs = [qmap[q] for q in inst.qubits]
            if op.name == "barrier":
                tmax = max((clock.get(q, 0.0) for q in qs), default=0.0)
                for q in qs:
                    clock[q] = tmax
                continue
            start = max((clock.get(q, 0.0) for q in qs), default=0.0)
            if isinstance(op, IfElseOp):
                # decision waits on all qubits involved; then body
                for q in qs:
                    clock[q] = start + ff_latency
                body = op.blocks[0]
                run(body, {bq: qs[i] for i, bq in enumerate(body.qubits)})
                continue
            if op.name == "delay":
                dur = op.duration * (backend.dt if op.unit == "dt" else 1.0)
            else:
                try:
                    ip = target[op.name][tuple(qs)]
                    dur = float(ip.duration) if ip is not None and ip.duration else 0.0
                except KeyError:
                    dur = 0.0
            for q in qs:
                clock[q] = start + dur

    run(tqc, qidx)
    return max(clock.values(), default=0.0)
