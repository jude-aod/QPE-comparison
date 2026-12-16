"""Turn measurement counts into distributions and the metrics used in the report."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from . import theory


def counts_to_dist(counts: dict[str, int], t: int) -> np.ndarray:
    """Counts keyed by Qiskit bitstrings (clbit t-1 ... clbit 0) -> P(x)."""
    p = np.zeros(2**t)
    for key, n in counts.items():
        key = key.replace(" ", "")
        p[int(key, 2)] += n
    return p / p.sum()


def majority_counts(counts: dict[str, int], t: int, repeat: int) -> dict[str, int]:
    """Raw counts of an ``iterative_qpe(..., repeat=r)`` circuit -> t-bit counts of the
    majority-voted (i.e. fed-forward) bits. Clbit layout: see circuits.vote_clbit."""
    if repeat == 1:
        return dict(counts)
    out: dict[str, int] = {}
    for key, n in counts.items():
        bits = key.replace(" ", "")[::-1]  # bits[k] = clbit k
        x = 0
        for k in range(t):  # clbit k of the t-bit answer
            votes = sum(int(bits[t * i + k]) for i in range(repeat))
            x |= (votes > repeat // 2) << k
        kk = format(x, f"0{t}b")
        out[kk] = out.get(kk, 0) + n
    return out


def tvd(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.abs(p - q).sum())


def hellinger_fidelity(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(np.sqrt(p * q)) ** 2)


@dataclass
class Metrics:
    p_success: float          # P(nearest grid point)
    p_within_bin: float       # P(|err| < 1/T)
    mean_error: float         # E|phi_est - phi|_circ
    mean_error_if_wrong: float  # E[|err| | not nearest grid point]
    rms_error: float
    tvd_ideal: float          # distance to the noiseless distribution
    lam_fit: float            # fitted global-depolarizing weight
    p_success_ideal: float

    def as_dict(self) -> dict:
        return asdict(self)


def metrics(p: np.ndarray, phi: float, t: int) -> Metrics:
    x = np.arange(len(p))
    err = theory.circular_error(x, phi, t)
    ideal = theory.ideal_distribution(phi, t)
    k0 = theory.nearest_index(phi, t)
    wrong = x != k0
    p_wrong = p[wrong].sum()
    return Metrics(
        p_success=float(p[k0]),
        p_within_bin=theory.within_one_bin(p, phi, t),
        mean_error=float(p @ err),
        mean_error_if_wrong=float(p[wrong] @ err[wrong] / p_wrong) if p_wrong > 0 else 0.0,
        rms_error=float(np.sqrt(p @ err**2)),
        tvd_ideal=tvd(p, ideal),
        lam_fit=theory.fit_depolarizing(p, ideal),
        p_success_ideal=float(ideal[k0]),
    )


def shot_noise_tvd(p: np.ndarray, shots: int, n_trials: int = 200,
                   rng: np.random.Generator | None = None) -> float:
    """Expected TVD between p and an empirical histogram of `shots` samples from p."""
    rng = rng or np.random.default_rng(0)
    vals = [tvd(rng.multinomial(shots, p) / shots, p) for _ in range(n_trials)]
    return float(np.mean(vals))
