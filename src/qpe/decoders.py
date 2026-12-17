"""Decoders: turn a histogram of QPE outcomes into a phase estimate.

This is the optional extension (PLAN.md, part B): "better decoding for real hardware".
Every decoder takes counts over the t-bit outcome x and returns an estimate of phi in
[0, 1). They differ in what they assume about noise:

  mode          top bar of the histogram (what the lecture does)            -> grid
  tensored      invert a per-bit readout confusion matrix (the standard,
                IBM-style "readout mitigation"; assumes every measurement is
                terminal, which is false for feed-forward), then top bar     -> grid
  fit_ideal     maximum likelihood fit of phi to the *whole* histogram with
                the noiseless Fejer kernel (+ uniform background weight lam)  -> continuous
  fit_tensored  same fit, but on the tensored-mitigated histogram            -> continuous
  fit_readout   maximum likelihood with the feed-forward-aware readout model
                (theory.ipe_readout_model / qpe_readout_model) using
                *calibrated* readout errors, + uniform background lam        -> continuous

The continuous decoders can beat the 1/2**t grid ("super-resolution"). Rounding them to
the nearest grid point gives a grid decoder that can be compared with ``mode``.

Batching: ``split_counts`` divides one histogram into independent batches of shots so
that each decoder's error distribution (not just one number) can be measured.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import theory

FINE_GRID = 4096           # candidate phases for the continuous fits
LAMBDAS = np.linspace(0.0, 0.95, 39)  # candidate background weights


# ---------------------------------------------------------------------------------
# readout calibration
# ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Readout:
    """Per-ancilla readout errors, indexed by ancilla j (see circuits.py conventions)."""
    p01: tuple[float, ...]   # P(read 1 | was 0)
    p10: tuple[float, ...]   # P(read 0 | was 1)

    @classmethod
    def uniform(cls, t: int, p01: float, p10: float | None = None) -> "Readout":
        p10 = p01 if p10 is None else p10
        return cls((p01,) * t, (p10,) * t)

    def voted(self, repeat: int) -> "Readout":
        a, b = theory.vote_readout(list(self.p01), list(self.p10), repeat)
        return Readout(tuple(a), tuple(b))


def ancilla_qubits(method: str, t: int, physical_qubits: list[int]) -> list[int]:
    """Physical qubit read out for ancilla j = 0..t-1 (from runner.resource_summary)."""
    if method == "qpe":
        return list(physical_qubits[:t])
    if method == "ipe":
        return [physical_qubits[0]] * t
    raise ValueError(f"decoders support 'qpe' and 'ipe', not {method!r}")


def readout_from_target(backend, method: str, t: int, physical_qubits: list[int]) -> Readout:
    """Symmetric readout errors as reported by the backend's calibration data."""
    errs = [backend.target["measure"][(q,)].error for q in ancilla_qubits(method, t, physical_qubits)]
    return Readout(tuple(errs), tuple(errs))


def readout_from_cal_records(cal_records: list[dict], method: str, t: int,
                             physical_qubits: list[int]) -> Readout:
    """Asymmetric readout errors measured by hardware.py's ``cal_prep0/1`` circuits."""
    per_q: dict[int, dict[int, float]] = {}
    for rec in cal_records:
        if rec.get("kind") != "cal":
            continue
        qubits, prep, shots = rec["qubits"], rec["prep"], sum(rec["counts"].values())
        for i, q in enumerate(qubits):
            ones = sum(n for k, n in rec["counts"].items() if k.replace(" ", "")[::-1][i] == "1")
            per_q.setdefault(q, {})[prep] = ones / shots
    anc = ancilla_qubits(method, t, physical_qubits)
    p01 = tuple(per_q[q][0] for q in anc)          # read 1 when prepared 0
    p10 = tuple(1 - per_q[q][1] for q in anc)      # read 0 when prepared 1
    return Readout(p01, p10)


def cal_twice_rates(cal_records: list[dict], read: int = 0) -> dict[int, tuple[float, float]]:
    """Per-physical-qubit (p01, p10) from hardware.py's ``cal_twice0/1`` circuits.

    Each cal_twice circuit prepares |prep> on every listed qubit and measures it twice in
    a row: clbit 2i = first read of qubits[i], clbit 2i+1 = second read. The first read
    (``read=0``) is followed by more work on the same qubit, so it is a *mid-circuit*
    measurement, the kind IPE feeds forward. ``read=1`` gives the second (terminal) read
    compared with the prepared state; it also contains any flip caused by the first
    measurement, so it is reported for diagnostics, not used as a readout error.
    """
    per_q: dict[int, dict[int, float]] = {}
    for rec in cal_records:
        if rec.get("kind") != "cal_twice":
            continue
        qubits, prep, shots = rec["qubits"], rec["prep"], sum(rec["counts"].values())
        for i, q in enumerate(qubits):
            ones = sum(n for k, n in rec["counts"].items()
                       if k.replace(" ", "")[::-1][2 * i + read] == "1")
            per_q.setdefault(q, {})[prep] = ones / shots
    return {q: (d[0], 1 - d[1]) for q, d in per_q.items() if 0 in d and 1 in d}


def readout_from_cal_twice(cal_records: list[dict], method: str, t: int,
                           physical_qubits: list[int]) -> Readout:
    """Readout errors with the *mid-circuit* rate where the measurement is mid-circuit.

    IPE measures ancilla j = t-1, ..., 1 mid-circuit (more rounds follow on the same
    qubit) and only j = 0 last. So for IPE, ancillas j >= 1 get the first-read rates of
    the cal_twice circuits and j = 0 gets the terminal rate from the ``cal`` circuits.
    Standard QPE measures everything at the end, so it gets the terminal rates. Falls
    back to terminal rates for a qubit without cal_twice data.
    """
    term = readout_from_cal_records(cal_records, method, t, physical_qubits)
    if method != "ipe":
        return term
    mid = cal_twice_rates(cal_records, read=0)
    anc = ancilla_qubits(method, t, physical_qubits)
    p01, p10 = list(term.p01), list(term.p10)
    for j in range(1, t):
        if anc[j] in mid:
            p01[j], p10[j] = mid[anc[j]]
    return Readout(tuple(p01), tuple(p10))


# ---------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------

def counts_vector(counts: dict[str, int], t: int) -> np.ndarray:
    h = np.zeros(2**t, dtype=np.int64)
    for k, n in counts.items():
        h[int(k.replace(" ", ""), 2)] += n
    return h


def split_counts(h: np.ndarray, n_batches: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Split a histogram into n_batches disjoint, equally sized random batches of shots
    (equivalent to shuffling the individual shots and cutting them into pieces)."""
    total = int(h.sum())
    size = total // n_batches
    rest = h.copy()
    out = []
    for _ in range(n_batches):
        b = rng.multivariate_hypergeometric(rest, size)
        rest -= b
        out.append(b)
    return out


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Closest probability vector in Euclidean distance (Smolin, Gambetta, Smith 2012 style)."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1))[0][-1]
    theta = (css[rho] - 1) / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def tensored_mitigate(p: np.ndarray, t: int, ro: Readout) -> np.ndarray:
    """Standard readout mitigation: apply the inverse of the per-bit confusion matrices
    (clbit k belongs to ancilla j = t-1-k), then project to a probability vector."""
    v = p.reshape([2] * t)  # axis 0 = clbit t-1 (C order: most significant first)
    for k in range(t):
        j = t - 1 - k
        M = np.array([[1 - ro.p01[j], ro.p10[j]], [ro.p01[j], 1 - ro.p10[j]]])  # M[r, b]
        axis = t - 1 - k
        v = np.moveaxis(np.tensordot(np.linalg.inv(M), v, axes=([1], [axis])), 0, axis)
    return _project_simplex(v.reshape(-1))


@lru_cache(maxsize=64)
def _table(kind: str, t: int, ro: Readout | None, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Model probabilities P(x | phi) for candidate phases phi = k/n. Shape (n, 2**t)."""
    phis = np.arange(n) / n
    if kind == "ideal":
        rows = [theory.ideal_distribution(ph, t) for ph in phis]
    elif kind == "qpe":
        rows = [theory.qpe_readout_model(ph, t, list(ro.p01), list(ro.p10)) for ph in phis]
    elif kind == "ipe":
        rows = [theory.ipe_readout_model(ph, t, list(ro.p01), list(ro.p10)) for ph in phis]
    else:
        raise ValueError(kind)
    return phis, np.array(rows)


def _ml_fit(weights: np.ndarray, table: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
    """Maximize sum_x w_x log((1-lam) P(x|phi) + lam/T) over the phi and lam grids."""
    phis, P = table
    T = P.shape[1]
    best = (-np.inf, 0.0, 0.0)
    for lam in LAMBDAS:
        ll = np.log((1 - lam) * P + lam / T + 1e-300) @ weights
        k = int(np.argmax(ll))
        if ll[k] > best[0]:
            best = (ll[k], phis[k], lam)
    return float(best[1]), float(best[2])


# ---------------------------------------------------------------------------------
# decoders
# ---------------------------------------------------------------------------------

DECODERS = ("mode", "tensored", "fit_ideal", "fit_tensored", "fit_readout")


def decode(h: np.ndarray, t: int, decoder: str, method: str = "ipe",
           readout: Readout | None = None, n_grid: int = FINE_GRID) -> float:
    """Estimate phi in [0, 1) from histogram h (counts over x) with the named decoder."""
    T = 2**t
    p = h / h.sum()
    if decoder == "mode":
        return int(np.argmax(h)) / T
    if decoder == "tensored":
        return int(np.argmax(tensored_mitigate(p, t, readout))) / T
    if decoder == "fit_ideal":
        return _ml_fit(h.astype(float), _table("ideal", t, None, n_grid))[0]
    if decoder == "fit_tensored":
        q = tensored_mitigate(p, t, readout) * h.sum()  # pseudo-counts
        return _ml_fit(q, _table("ideal", t, None, n_grid))[0]
    if decoder == "fit_readout":
        return _ml_fit(h.astype(float), _table(method, t, readout, n_grid))[0]
    raise ValueError(f"unknown decoder {decoder!r}; choose from {DECODERS}")


def evaluate(h: np.ndarray, phi: float, t: int, method: str, readout: Readout,
             n_batches: int = 20, seed: int = 0, decoders=DECODERS) -> dict[str, dict]:
    """Split h into batches, decode each, and summarize the estimation error per decoder.

    Returns {decoder: {"mean_abs_err", "rmse", "p_correct_bin", "full_data_err"}} where
    p_correct_bin = fraction of batches whose estimate rounds to the grid point nearest
    phi, and full_data_err uses all shots at once.
    """
    rng = np.random.default_rng(seed)
    batches = split_counts(h, n_batches, rng)
    k0 = theory.nearest_index(phi, t)
    T = 2**t
    out = {}
    for d in decoders:
        ests = np.array([decode(b, t, d, method, readout) for b in batches])
        err = theory.circular_error(ests * T, phi, t)  # circular_error expects x = est*T
        bins = np.round(ests * T).astype(int) % T
        full = decode(h, t, d, method, readout)
        out[d] = {
            "mean_abs_err": float(err.mean()),
            "rmse": float(np.sqrt((err**2).mean())),
            "p_correct_bin": float((bins == k0).mean()),
            "full_data_err": float(theory.circular_error(full * T, phi, t)),
            "full_data_est": float(full),
        }
    return out
