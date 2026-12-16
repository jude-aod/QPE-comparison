"""Analytic predictions for QPE output distributions.

* ``ideal_distribution``     - noiseless t-bit QPE (Fejer kernel, Lecture 7 slide 20).
* ``qpe_readout_model``      - standard QPE + independent terminal readout errors.
* ``ipe_readout_model``      - iterative QPE + mid-circuit readout errors that are fed
                               forward into later corrections (and optionally into a
                               measure-and-flip reset). Exact, by enumerating paths.
* ``depolarized``            - mixture with the uniform distribution (global
                               depolarizing toy model), used for fitting a fidelity.

All distributions are numpy arrays indexed by the integer outcome x (see circuits.py).
"""

from __future__ import annotations

import numpy as np


def ideal_distribution(phi: float, t: int) -> np.ndarray:
    """P(x) = |(1/T) sum_k exp(2 pi i k (phi - x/T))|^2 for x = 0..T-1, T = 2**t."""
    T = 2**t
    k = np.arange(T)
    x = np.arange(T)
    amps = np.exp(2j * np.pi * np.outer(phi - x / T, k)).sum(axis=1) / T
    p = np.abs(amps) ** 2
    return p / p.sum()


def nearest_index(phi: float, t: int) -> int:
    T = 2**t
    return int(np.round(phi * T)) % T


def circular_error(x: np.ndarray | int, phi: float, t: int) -> np.ndarray:
    """Distance on the unit circle between x/T and phi (phase is defined mod 1)."""
    d = np.abs(np.asarray(x) / 2**t - phi) % 1.0
    return np.minimum(d, 1.0 - d)


def success_probability(p: np.ndarray, phi: float, t: int) -> float:
    """Probability of the grid point nearest to phi."""
    return float(p[nearest_index(phi, t)])


def within_one_bin(p: np.ndarray, phi: float, t: int) -> float:
    """Probability that |x/T - phi|_circ < 1/T (the two grid points bracketing phi)."""
    x = np.arange(len(p))
    return float(p[circular_error(x, phi, t) < 1.0 / 2**t - 1e-12].sum())


def worst_case_success(t: int) -> float:
    """Lower bound 4/pi^2 approached as t grows for phi exactly between grid points."""
    return success_probability(ideal_distribution(0.5 / 2**t, t), 0.5 / 2**t, t)


# --------------------------------------------------------------------------------
# Readout-error models
# --------------------------------------------------------------------------------

def _flip(b: int, p01: float, p10: float) -> dict[int, float]:
    """Readout channel: true bit b -> recorded bit r. p01 = P(r=1|b=0), p10 = P(r=0|b=1)."""
    if b == 0:
        return {0: 1 - p01, 1: p01}
    return {1: 1 - p10, 0: p10}


def _per_anc(v, t: int) -> list[float]:
    """Scalar -> same value for every ancilla j; sequence -> indexed by ancilla j."""
    if np.ndim(v) == 0:
        return [float(v)] * t
    v = list(v)
    assert len(v) == t
    return [float(x) for x in v]


def qpe_readout_model(phi: float, t: int, p01, p10=None) -> np.ndarray:
    """Standard QPE with independent terminal readout errors on every ancilla.

    p01, p10 may be scalars or length-t sequences indexed by ancilla j (j = 0 is the
    ancilla with U**1; it is measured into clbit t-1, the most significant bit of x).
    """
    p10 = p01 if p10 is None else p10
    p01s, p10s = _per_anc(p01, t), _per_anc(p10, t)
    ideal = ideal_distribution(phi, t)
    T = 2**t
    M = np.array([[1.0]])
    for k in range(t):  # clbit k (weight 2**k) belongs to ancilla j = t-1-k
        j = t - 1 - k
        M1 = np.array([[1 - p01s[j], p10s[j]], [p01s[j], 1 - p10s[j]]])  # M1[r, b]
        M = np.kron(M1, M)  # the new (higher) clbit goes on top
    out = M @ ideal
    assert out.shape == (T,)
    return out


def ipe_readout_model(phi: float, t: int, p01, p10=None,
                      reset_mode: str = "ideal", p_reset: float = 0.0) -> np.ndarray:
    """Iterative QPE where each mid-circuit measurement has readout error.

    The *recorded* bit (possibly wrong) is what drives the later feed-forward
    corrections and what ends up in the output. This is the key difference from
    standard QPE, where readout happens once at the end and cannot propagate.

    reset_mode:
      ``ideal``  : ancilla always restarts in |0>, except with probability p_reset
                   it restarts in |1> (imperfect hardware reset).
      ``cond_x`` : reset is "flip if recorded bit was 1"; a readout error therefore
                   leaves the ancilla in |1>.
    An ancilla that starts in |1> adds a half turn to the decoded phase, i.e. it flips
    the ideal outcome of the next round.
    """
    p10 = p01 if p10 is None else p10
    p01s, p10s = _per_anc(p01, t), _per_anc(p10, t)
    T = 2**t
    out = np.zeros(T)

    # state: (recorded bits as {j: r}, ancilla_start_state) -> probability
    states: dict[tuple[tuple[tuple[int, int], ...], int], float] = {((), 0): 1.0}
    for j in reversed(range(t)):
        new_states: dict = {}
        for (rec_t, a0), prob in states.items():
            rec = dict(rec_t)
            theta = (2**j) * phi - sum(r / 2 ** (l - j + 1) for l, r in rec.items())
            theta += 0.5 * a0
            p1 = np.sin(np.pi * theta) ** 2
            for b, pb in ((0, 1 - p1), (1, p1)):
                if pb == 0:
                    continue
                for r, pr in _flip(b, p01s[j], p10s[j]).items():
                    if pr == 0:
                        continue
                    # ancilla state at the start of the next round
                    if reset_mode == "cond_x":
                        nxt = {0: 1.0} if r == b else {1: 1.0}
                    elif reset_mode == "ideal":
                        nxt = {0: 1 - p_reset, 1: p_reset} if p_reset else {0: 1.0}
                    else:
                        raise ValueError(reset_mode)
                    rec2 = tuple(sorted({**rec, j: r}.items()))
                    for a1, pa in nxt.items():
                        if pa == 0:
                            continue
                        key = (rec2, a1)
                        new_states[key] = new_states.get(key, 0.0) + prob * pb * pr * pa
        states = new_states

    for (rec_t, _), prob in states.items():
        x = sum(r << (t - 1 - j) for j, r in rec_t)
        out[x] += prob
    return out


def depolarized(p: np.ndarray, lam: float) -> np.ndarray:
    """(1 - lam) * p + lam * uniform."""
    return (1 - lam) * p + lam / len(p)


def fit_depolarizing(p_emp: np.ndarray, p_ref: np.ndarray) -> float:
    """Least-squares lam in p_emp ~ (1-lam) p_ref + lam/T, clipped to [0, 1]."""
    u = np.full_like(p_ref, 1.0 / len(p_ref))
    d = u - p_ref
    denom = float(d @ d)
    if denom == 0:
        return 0.0
    lam = float((p_emp - p_ref) @ d / denom)
    return min(max(lam, 0.0), 1.0)


def vote_readout(p01, p10, repeat: int):
    """Effective readout error of a majority vote over ``repeat`` independent reads.

    Assumes the repeated reads of one ancilla are independent and that the qubit does
    not flip between them (T1 decay between reads is ignored). Works elementwise on
    scalars or sequences."""
    from math import comb

    def maj(p):
        return sum(comb(repeat, k) * p**k * (1 - p) ** (repeat - k)
                   for k in range(repeat // 2 + 1, repeat + 1))
    if np.ndim(p01) == 0:
        return maj(float(p01)), maj(float(p10))
    return [maj(float(p)) for p in p01], [maj(float(p)) for p in p10]
