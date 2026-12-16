"""Circuit builders for quantum phase estimation (QPE) of a single-qubit phase gate.

Conventions (used everywhere in this package)
--------------------------------------------
* The unitary is U = P(2*pi*phi) = diag(1, exp(2*pi*i*phi)) with phi in [0, 1).
* The system qubit is prepared in the eigenstate |1>, whose eigenphase is phi.
* A t-bit estimate is an integer x in [0, 2**t); the estimate of phi is x / 2**t.
* Classical bit k of the output register has weight 2**k, so ``int(bitstring, 2)``
  of a Qiskit counts key is x directly.
* "Ancilla j" (j = 0..t-1) is the one that picks up the phase of U**(2**j), i.e.
  exp(2*pi*i * 2**j * phi). In the exact case phi = 0.phi_1 phi_2 ... phi_t (binary),
  2**j * phi mod 1 = 0.phi_{j+1} ... phi_t, so after decoding ancilla j holds
  phi_{j+1}, which has weight 2**(t-1-j) in x. It is measured into clbit t-1-j.

Three families are provided; all produce the *same* output distribution in the
absence of noise (Griffiths & Niu 1996, semiclassical Fourier transform):

* ``standard_qpe``   - t ancillas + inverse QFT (the Lecture 7 algorithm).
* ``iterative_qpe``  - 1 ancilla, t rounds of mid-circuit measurement, reset and
                       classically controlled phase corrections (Kitaev / IPEA,
                       Dobsicek et al. 2007).
* ``hybrid_qpe``     - m ancillas, ceil(t/m) rounds; each round is an m-qubit QPE
                       block whose phase is corrected using bits measured in earlier
                       rounds. m = 1 is IPE, m = t is standard QPE.
"""

from __future__ import annotations

from math import pi

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

POWER_MODES = ("native", "repeated")


def _controlled_power(qc: QuantumCircuit, phi: float, power: int, ctrl, target,
                      power_mode: str = "native") -> None:
    """Apply controlled-U**power with U = P(2*pi*phi).

    ``native``   : one CP(2*pi*phi*power) gate (exploits that powers of a phase gate
                   are phase gates; cost independent of power).
    ``repeated`` : ``power`` copies of CP(2*pi*phi), separated by barriers so the
                   transpiler cannot merge them. This mimics a black-box U whose
                   powers must be built by repetition (Lecture 7, slide 23: O(T)
                   queries to the base unitary).
    """
    if power_mode == "native":
        qc.cp(2 * pi * phi * power, ctrl, target)
    elif power_mode == "repeated":
        for _ in range(power):
            qc.cp(2 * pi * phi, ctrl, target)
            qc.barrier(ctrl, target)
    else:
        raise ValueError(f"power_mode must be one of {POWER_MODES}")


def standard_qpe(phi: float, t: int, power_mode: str = "native",
                 measure: bool = True, inject: tuple[int, ...] = (),
                 inject_early: tuple[int, ...] = ()) -> QuantumCircuit:
    """Textbook QPE: H^t, controlled powers, inverse QFT, measure.

    inject: ancilla indices whose output bit is deliberately flipped before measurement
            ("late": after the ancilla has finished acting as a control in the QFT).
    inject_early: flip ancilla j right after its Hadamard, *before* it controls the
            remaining inverse-QFT rotations. By the semiclassical equivalence this
            reproduces exactly what a readout error does in iterative QPE.

    The inverse QFT is written out by hand (H + controlled phase rotations, no SWAPs:
    the bit reversal is absorbed into which classical bit each ancilla is measured
    into). Gate count: t H, t(t-1)/2 controlled rotations, as on Lecture 7 slide 13.
    """
    anc = QuantumRegister(t, "anc")
    sys = QuantumRegister(1, "sys")
    c = ClassicalRegister(t, "c")
    qc = QuantumCircuit(anc, sys, c, name=f"QPE_t{t}")

    qc.x(sys[0])  # eigenstate |1>
    qc.h(anc)
    for j in range(t):
        _controlled_power(qc, phi, 2**j, anc[j], sys[0], power_mode)

    # Inverse QFT, processing the most-magnified ancilla (j = t-1) first.
    for j in reversed(range(t)):
        for l in range(t - 1, j, -1):
            qc.cp(-2 * pi / 2 ** (l - j + 1), anc[l], anc[j])
        qc.h(anc[j])
        if j in inject_early:
            qc.x(anc[j])

    if measure:
        for j in range(t):
            if j in inject:
                qc.x(anc[j])
            qc.measure(anc[j], c[t - 1 - j])
    return qc


def _majority(bits):
    """Classical expression: majority vote of an odd number of clbits."""
    from itertools import combinations

    from qiskit.circuit.classical import expr
    k = len(bits) // 2 + 1
    terms = []
    for combo in combinations(bits, k):
        term = combo[0]
        for b in combo[1:]:
            term = expr.logic_and(term, b)
        terms.append(term)
    out = terms[0]
    for term in terms[1:]:
        out = expr.logic_or(out, term)
    return out


def vote_clbit(t: int, j: int, i: int) -> int:
    """Clbit index of the i-th repeated measurement of ancilla j (i = 0 is the 'main' one)."""
    return t * i + (t - 1 - j)


def iterative_qpe(phi: float, t: int, power_mode: str = "native",
                  reset_mode: str = "reset", inject: tuple[int, ...] = (),
                  repeat: int = 1) -> QuantumCircuit:
    """Iterative phase estimation with one ancilla and classical feed-forward.

    Round order is j = t-1, t-2, ..., 0 (least significant bit of x first). Before the
    final Hadamard of round j, the phase contributed by the already-measured, less
    significant bits is removed with classically controlled P(-2*pi/2**(l-j+1)) gates.

    reset_mode:
      ``reset``     : use the hardware ``reset`` instruction between rounds.
      ``cond_x``    : re-use the measurement just taken: if it read 1, apply X.
                      Saves one measurement per round, but a readout error then
                      also leaves the ancilla in the wrong state.

    inject: ancilla indices j whose measured bit is deliberately flipped (an X right
    before the measurement). With ``reset_mode='reset'`` this is exactly a readout error
    of probability 1 on that bit, which lets hardware test the propagation model.

    repeat: measure the ancilla ``repeat`` (odd) times in a row and feed forward the
    majority vote. This is the repeated-measurement baseline for readout mitigation
    with feed-forward (in the spirit of Koh, Koh & Thompson, PRX Quantum 7, 010317
    (2026); check that paper for their exact protocol). The register then has
    t * repeat bits: clbit ``vote_clbit(t, j, i)`` holds measurement i of ancilla j.
    Use ``analysis.majority_counts`` to turn the raw counts into t-bit counts.
    """
    if repeat < 1 or repeat % 2 == 0:
        raise ValueError("repeat must be a positive odd integer")
    if repeat > 1 and reset_mode != "reset":
        raise ValueError("repeat > 1 only supported with reset_mode='reset'")
    anc = QuantumRegister(1, "anc")
    sys = QuantumRegister(1, "sys")
    c = ClassicalRegister(t * repeat, "c")
    qc = QuantumCircuit(anc, sys, c, name=f"IPE_t{t}" + (f"_r{repeat}" if repeat > 1 else ""))

    def recorded(l):
        """Condition for 'recorded bit of ancilla l is 1' (single bit or majority)."""
        if repeat == 1:
            return (c[vote_clbit(t, l, 0)], 1)
        return _majority([c[vote_clbit(t, l, i)] for i in range(repeat)])

    qc.x(sys[0])
    for round_idx, j in enumerate(reversed(range(t))):
        if round_idx > 0:
            if reset_mode == "reset":
                qc.reset(anc[0])
            elif reset_mode == "cond_x":
                with qc.if_test((c[t - 1 - (j + 1)], 1)):
                    qc.x(anc[0])
            else:
                raise ValueError("reset_mode must be 'reset' or 'cond_x'")
        qc.h(anc[0])
        _controlled_power(qc, phi, 2**j, anc[0], sys[0], power_mode)
        for l in range(t - 1, j, -1):
            with qc.if_test(recorded(l)):
                qc.p(-2 * pi / 2 ** (l - j + 1), anc[0])
        qc.h(anc[0])
        if j in inject:
            qc.x(anc[0])
        for i in range(repeat):
            qc.measure(anc[0], c[vote_clbit(t, j, i)])
    return qc


def block_schedule(t: int, m: int) -> list[list[int]]:
    """Split ancilla indices j = t-1..0 into rounds of at most m, most-magnified first."""
    js = list(reversed(range(t)))
    return [js[i:i + m] for i in range(0, t, m)]


def hybrid_qpe(phi: float, t: int, m: int, power_mode: str = "native") -> QuantumCircuit:
    """Block-iterative QPE: m ancillas re-used over ceil(t/m) rounds.

    In each round the ancillas for indices j in the block are prepared, kicked back,
    corrected with classically controlled phases for every bit measured in earlier
    rounds, decoded by an inverse QFT restricted to the block, and measured.
    """
    if not 1 <= m <= t:
        raise ValueError("need 1 <= m <= t")
    blocks = block_schedule(t, m)
    anc = QuantumRegister(m, "anc")
    sys = QuantumRegister(1, "sys")
    c = ClassicalRegister(t, "c")
    qc = QuantumCircuit(anc, sys, c, name=f"HQPE_t{t}_m{m}")
    qc.x(sys[0])

    measured: list[int] = []  # ancilla indices j already measured (classical)
    for b_idx, block in enumerate(blocks):
        # physical ancilla for logical index j
        phys = {j: anc[r] for r, j in enumerate(block)}
        if b_idx > 0:
            for j in block:
                qc.reset(phys[j])
        for j in block:
            qc.h(phys[j])
            _controlled_power(qc, phi, 2**j, phys[j], sys[0], power_mode)
        for j in block:  # block is in decreasing j order
            for l in sorted(measured, reverse=True):
                with qc.if_test((c[t - 1 - l], 1)):
                    qc.p(-2 * pi / 2 ** (l - j + 1), phys[j])
            for l in block:
                if l > j:
                    qc.cp(-2 * pi / 2 ** (l - j + 1), phys[l], phys[j])
            qc.h(phys[j])
        for j in block:
            qc.measure(phys[j], c[t - 1 - j])
        measured.extend(block)
    return qc


def build(method: str, phi: float, t: int, **kw) -> QuantumCircuit:
    """Dispatch by name: 'qpe', 'ipe', or 'hqpe<m>' (e.g. 'hqpe2')."""
    if method == "qpe":
        return standard_qpe(phi, t, **kw)
    if method == "ipe":
        return iterative_qpe(phi, t, **kw)
    if method.startswith("hqpe"):
        return hybrid_qpe(phi, t, int(method[4:]), **kw)
    raise ValueError(f"unknown method {method!r}")
