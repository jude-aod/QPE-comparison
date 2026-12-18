import numpy as np
import pytest
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError

from qpe import analysis, circuits, theory

SIM = AerSimulator(seed_simulator=11)
METHODS = ["qpe", "ipe", "hqpe2", "hqpe3"]


def run(qc, shots, sim=SIM):
    tqc = transpile(qc, sim, optimization_level=1, seed_transpiler=3)
    return sim.run(tqc, shots=shots).result().get_counts()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("t", [3, 4, 5])
def test_exact_phase_is_deterministic(method, t):
    if method.startswith("hqpe") and int(method[4:]) > t:
        pytest.skip()
    rng = np.random.default_rng(t)
    for k in rng.choice(2**t, size=3, replace=False):
        counts = run(circuits.build(method, k / 2**t, t), 200)
        assert analysis.counts_to_dist(counts, t)[k] == 1.0, (method, t, k, counts)


@pytest.mark.parametrize("method", METHODS + ["ipe_condx"])
def test_nonexact_matches_fejer(method):
    t, phi, shots = 4, 0.3141, 40000
    kw = {}
    if method == "ipe_condx":
        method, kw = "ipe", {"reset_mode": "cond_x"}
    p = analysis.counts_to_dist(run(circuits.build(method, phi, t, **kw), shots), t)
    ideal = theory.ideal_distribution(phi, t)
    assert analysis.tvd(p, ideal) < 3 * analysis.shot_noise_tvd(ideal, shots)


def test_repeated_power_mode_matches():
    t, phi = 3, 0.27
    p = analysis.counts_to_dist(run(circuits.build("qpe", phi, t, power_mode="repeated"), 40000), t)
    assert analysis.tvd(p, theory.ideal_distribution(phi, t)) < 0.02


def test_hybrid_m_equals_t_is_standard():
    a = circuits.hybrid_qpe(0.3, 4, 4)
    assert a.count_ops().get("if_else", 0) == 0
    assert a.count_ops().get("reset", 0) == 0


def test_readout_models_reduce_to_ideal():
    for phi in [0.25, 0.3141, 0.7]:
        ideal = theory.ideal_distribution(phi, 4)
        assert np.allclose(theory.qpe_readout_model(phi, 4, 0.0), ideal)
        assert np.allclose(theory.ipe_readout_model(phi, 4, 0.0), ideal)
        assert np.isclose(theory.ipe_readout_model(phi, 4, 0.05, 0.02).sum(), 1.0)


@pytest.mark.parametrize("reset_mode", ["reset", "cond_x"])
def test_readout_models_match_aer(reset_mode):
    """The analytic readout-propagation model agrees with Aer + readout noise."""
    p01, p10, t, phi, shots = 0.04, 0.08, 4, 0.3141, 60000
    nm = NoiseModel()
    nm.add_all_qubit_readout_error(ReadoutError([[1 - p01, p01], [p10, 1 - p10]]))
    sim = AerSimulator(noise_model=nm, seed_simulator=5)
    p_ipe = analysis.counts_to_dist(
        run(circuits.iterative_qpe(phi, t, reset_mode=reset_mode), shots, sim), t)
    p_qpe = analysis.counts_to_dist(run(circuits.standard_qpe(phi, t), shots, sim), t)
    model_ipe = theory.ipe_readout_model(phi, t, p01, p10,
                                         reset_mode="ideal" if reset_mode == "reset" else "cond_x")
    model_qpe = theory.qpe_readout_model(phi, t, p01, p10)
    tol_ipe = 3 * analysis.shot_noise_tvd(model_ipe, shots)
    tol_qpe = 3 * analysis.shot_noise_tvd(model_qpe, shots)
    assert analysis.tvd(p_ipe, model_ipe) < tol_ipe
    assert analysis.tvd(p_qpe, model_qpe) < tol_qpe


def test_noisy_batch_regression():
    """Static QPE must still work when run after a dynamic circuit on a noisy fake device."""
    from qpe.runner import Job, run_sim
    jobs = [Job("ipe", 0.625, 3), Job("qpe", 0.625, 3)]
    recs = run_sim(jobs, "noisy:fake_torino", 1000)
    for r in recs:
        assert max(r["counts"], key=r["counts"].get) == "101", r


@pytest.mark.parametrize("method", ["qpe", "ipe"])
def test_injected_flip_matches_model(method):
    """A deliberate X before measuring ancilla j == readout error of prob. 1 on bit j."""
    t, phi, shots = 4, 0.3141, 40000
    for j in (0, 2, 3):
        eps = [1.0 if k == j else 0.0 for k in range(t)]
        p = analysis.counts_to_dist(run(circuits.build(method, phi, t, inject=(j,)), shots), t)
        model = (theory.qpe_readout_model if method == "qpe" else theory.ipe_readout_model)(phi, t, eps)
        assert analysis.tvd(p, model) < 3 * analysis.shot_noise_tvd(model, shots) + 0.005


def test_early_injection_in_qpe_equals_ipe_readout_error():
    """Semiclassical equivalence: an error before the bit is used as a control in the
    inverse QFT behaves exactly like a fed-forward readout error in IPE."""
    t, phi, shots = 4, 0.71, 40000
    for j in (1, 3):
        eps = [1.0 if k == j else 0.0 for k in range(t)]
        p = analysis.counts_to_dist(run(circuits.standard_qpe(phi, t, inject_early=(j,)), shots), t)
        model = theory.ipe_readout_model(phi, t, eps)
        assert analysis.tvd(p, model) < 3 * analysis.shot_noise_tvd(model, shots) + 0.005


# ---------------------------------------------------------------- extension: decoders
from qpe import decoders as D  # noqa: E402


def test_majority_vote_circuit_matches_vote_model():
    """IPE with 3 repeated reads + majority feed-forward == IPE readout model with the
    effective (voted) readout error."""
    p01, p10, t, phi, shots = 0.05, 0.08, 4, 0.3141, 60000
    nm = NoiseModel()
    nm.add_all_qubit_readout_error(ReadoutError([[1 - p01, p01], [p10, 1 - p10]]))
    sim = AerSimulator(noise_model=nm, seed_simulator=9)
    raw = run(circuits.iterative_qpe(phi, t, repeat=3), shots, sim)
    p = analysis.counts_to_dist(analysis.majority_counts(raw, t, 3), t)
    a, b = theory.vote_readout(p01, p10, 3)
    model = theory.ipe_readout_model(phi, t, a, b)
    assert analysis.tvd(p, model) < 3 * analysis.shot_noise_tvd(model, shots) + 0.005


def test_tensored_mitigation_inverts_terminal_readout():
    t, ro = 4, D.Readout.uniform(4, 0.04, 0.07)
    ideal = theory.ideal_distribution(0.3141, t)
    noisy = theory.qpe_readout_model(0.3141, t, list(ro.p01), list(ro.p10))
    assert analysis.tvd(D.tensored_mitigate(noisy, t, ro), ideal) < 1e-9


def test_tensored_mitigation_is_wrong_for_feed_forward():
    """The key observation of the extension: standard mitigation cannot undo IPE errors."""
    t, ro = 4, D.Readout.uniform(4, 0.04, 0.07)
    ideal = theory.ideal_distribution(0.3141, t)
    noisy = theory.ipe_readout_model(0.3141, t, list(ro.p01), list(ro.p10))
    # QPE: residual 1e-9 (previous test). IPE: residual ~0.02 that no inversion removes.
    assert analysis.tvd(D.tensored_mitigate(noisy, t, ro), ideal) > 0.01


@pytest.mark.parametrize("method", ["qpe", "ipe"])
def test_fit_readout_is_unbiased_with_infinite_shots(method):
    t, ro = 4, D.Readout.uniform(4, 0.03, 0.06)
    model = theory.qpe_readout_model if method == "qpe" else theory.ipe_readout_model
    # Phases are kept away from grid points k/16: right next to a grid point, phi and its
    # mirror image (2k/16 - phi) give nearly identical histograms ("mirror ambiguity").
    for phi in (0.1, 0.3441, 0.77):
        w = model(phi, t, list(ro.p01), list(ro.p10)) * 1e6
        est = D.decode(w, t, "fit_readout", method, ro)
        assert theory.circular_error(est * 2**t, phi, t) < 0.05 / 2**t


def _synthetic_cal(qubits, p01, p10, kind, shots, rng):
    """Calibration records like hardware.py produces, from known readout errors.
    kind 'cal': one read; 'cal_twice': two independent reads (clbits 2i, 2i+1)."""
    reads = 1 if kind == "cal" else 2
    recs = []
    for prep in (0, 1):
        flip = np.array([p01[q] if prep == 0 else p10[q] for q in qubits])
        bits = np.full((shots, len(qubits) * reads), prep)
        for i in range(len(qubits)):
            for r in range(reads):
                f = rng.random(shots) < flip[i]
                bits[f, reads * i + r] ^= 1
        counts: dict[str, int] = {}
        for row in bits:
            k = "".join(map(str, row[::-1]))  # clbit 0 rightmost, as in Qiskit
            counts[k] = counts.get(k, 0) + 1
        recs.append(dict(kind=kind, prep=prep, qubits=list(qubits), counts=counts))
    return recs


def test_readout_from_cal_twice_recovers_mid_circuit_errors():
    rng = np.random.default_rng(1)
    qubits, shots = [29, 28, 36], 20000
    term01, term10 = {29: 0.01, 28: 0.02, 36: 0.015}, {29: 0.03, 28: 0.05, 36: 0.04}
    mid01, mid10 = {29: 0.04, 28: 0.06, 36: 0.05}, {29: 0.09, 28: 0.12, 36: 0.10}
    cal = (_synthetic_cal(qubits, term01, term10, "cal", shots, rng)
           + _synthetic_cal(qubits, mid01, mid10, "cal_twice", shots, rng))
    rates = D.cal_twice_rates(cal)
    tol = 4 * np.sqrt(0.12 / shots)
    for q in qubits:
        assert abs(rates[q][0] - mid01[q]) < tol and abs(rates[q][1] - mid10[q]) < tol
    # IPE on physical qubit 28 (ancilla), sys on 29: j >= 1 mid-circuit, j = 0 terminal
    t, phys = 4, [28, 29]
    ro = D.readout_from_cal_twice(cal, "ipe", t, phys)
    assert abs(ro.p10[0] - term10[28]) < tol
    assert all(abs(ro.p10[j] - mid10[28]) < tol for j in range(1, t))
    assert all(abs(ro.p01[j] - mid01[28]) < tol for j in range(1, t))
    # standard QPE measures everything at the end: terminal rates only
    ro_q = D.readout_from_cal_twice(cal, "qpe", 3, [28, 36, 29, 99])
    assert abs(ro_q.p10[0] - term10[28]) < tol and abs(ro_q.p10[1] - term10[36]) < tol


def test_split_counts_preserves_shots():
    h = np.array([5, 0, 17, 3, 25, 0, 0, 10])
    parts = D.split_counts(h, 6, np.random.default_rng(0))
    assert all(p.sum() == 10 for p in parts)
    assert np.all(np.sum(parts, axis=0) <= h)
