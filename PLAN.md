# Project plan: Standard vs. Iterative Quantum Phase Estimation on Real Hardware

*Course: CS 198-148 Quantum Algorithms DeCal, Lecture 7 (QFT & QPE). Project shape:
"Implement and analyze" (guidelines §2). Deliverable: a 5–8 page research-style PDF
(`TeamXX_Final.pdf`) with a public code link and an AI-usage statement.*

> ⚠️ **Deadline check:** the guidelines say the report was due **Fri Dec 11**. As of
> 2026-12-16 that date has passed. Confirm the actual deadline with course staff and
> put it here: **Deadline: ____**.

**How to use this file:** it says *what* we are doing and *why*. The work itself
(tasks, owners, status) lives in [AGENTS.md](AGENTS.md). Update the "Status" lines
here when a finding changes. Don't track tasks here.

---

## Part A: Core goal (required; must be finished first)

This is exactly the approved project description. Everything in Part A must be in the
report.

### A.1 Question
On real IBM quantum hardware, which version of quantum phase estimation gives more
accurate answers for 2–6 bits of precision?

* **Standard QPE** (Lecture 7): t ancillas, controlled powers of U, inverse QFT.
* **Iterative QPE (IPE)** (Kitaev 1995, cited in Lecture 7): one ancilla, one bit per
  round, mid-circuit measurement + reset, and classically controlled phase corrections
  (feed-forward) based on bits already measured.

Test problem: U = P(2πφ) (a single-qubit phase gate). We choose φ, so the right answer
is known. The system qubit is prepared in the eigenstate |1⟩.

### A.2 What we measure
For each method and t = 2…6, at three phases per t (`exact`: representable with t bits;
`third`: φ = 1/3; `halfbin`: exactly between two grid points, the worst case):
* **accuracy:** P(correct) = P(nearest grid point); P(within one grid step);
* **how far off when wrong:** mean circular error |φ̃ − φ|, overall and given wrong;
* **circuit size** after compiling for the real device: qubits, two-qubit gates (incl.
  SWAPs), depth, mid-circuit measurements, estimated time per shot;
* **comparison to theory:** the noiseless Fejér-kernel distribution (Lecture 7
  slides 19–23) and total-variation distance to it.

### A.3 Three settings
1. **Aer, noiseless.** Should match theory exactly. *Status: done ✅. All methods
   match the Fejér kernel to shot noise (tests).*
2. **Aer, realistic noise** (noise models of IBM Heron devices `ibm_torino`, `ibm_fez`,
   `ibm_marrakesh`). *Status: done ✅.* IPE beats standard QPE for every t ≥ 3. At t = 6
   on the Torino model: 0.84 vs 0.60 correct. Error budget: standard QPE loses to
   **gate errors** (more qubits plus SWAPs), IPE to **waiting time** during mid-circuit
   measurements. We added that waiting-time noise to the simulator ourselves, because
   Qiskit's scheduler can't add it to circuits with feed-forward.
3. **Real IBM hardware.** *Status: code ready and rehearsed offline; **waiting for a
   human to run it** (see A.4).*

### A.4 Hardware run (human-only steps)
Only a human with an IBM Quantum account can do these. Agents must never submit jobs
or handle API keys. Exact commands are in AGENTS.md (tasks H1–H4).

* **Tier A = suite `core`:** 30 QPE circuits + 4 readout-calibration circuits,
  4000 shots, **≈ 1.7 min QPU time** (rough estimate from `hardware.py plan`).
* Run `smoke` (2 tiny circuits, ≈ 0.3 min) first to check the account and backend.
* All methods are placed on **one shared patch of physical qubits**, so we compare
  methods and not qubit quality.
* After retrieval, the **digital twin** re-simulates the *exact same compiled circuits*
  with that day's calibration data. That gives hardware vs. twin vs. theory.
* The manifest stores job IDs, layout and a calibration snapshot, so results can be
  re-fetched later.

### A.5 Definition of done (Part A)
- [ ] Hardware `core` results retrieved, twin run, figures regenerated with hardware data
- [ ] Report sections: intro, background (QPE, IPE, semiclassical equivalence), methods,
      results (noiseless, noisy, resources, hardware), conclusion with limitations
- [ ] Claims checked against `results/*.json` through scripts (no hand-copied numbers)
- [ ] References read by a human; AI statement written; public code link
- [ ] 5–8 pages; `TeamXX_Final.pdf`

**Fallback:** if hardware access never arrives, Part A is still a complete report on
settings 1–2. Hardware becomes "ready-to-run next step" (the script is done).

---

## Part B: Optional extension: better decoding for real hardware

Only start Part B tasks that need hardware or report space after Part A is safe. Code
and simulation for Part B are already done, so the remaining cost is a second hardware
tier (≈ 2.6 min QPU) and one report section.

### B.1 Idea (plain words)
QPE ends with a histogram of answers from thousands of shots. The lecture's decoder
takes the **top bar**. Two things can do better:
1. **Fit the whole histogram.** Its shape tells you where φ sits *between* grid points,
   so the answer can beat the 1/2ᵗ grid ("super-resolution").
2. **Handle readout errors correctly.** IBM's standard readout fix (invert each qubit's
   0↔1 confusion matrix) assumes every measurement happens at the end. In IPE a misread
   bit is *fed forward* and changes the later rounds, so that fix is mathematically
   wrong. We have an exact model of how misreads spread through feed-forward
   (`theory.ipe_readout_model`), and a decoder that uses it.

### B.2 Framing against current research (abstracts read; full papers still to read)
* Readout-error mitigation for mid-circuit measurement + feed-forward is an active
  2024–2026 topic: **Koh, Koh & Thompson, PRX Quantum 7, 010317 (2026)**
  [arXiv:2406.07611] (general protocol, up to ~60% error reduction; tested on resets,
  GHZ, teleportation, *not* phase estimation). **Jang et al., arXiv:2611.41265 (Nov 2026)**:
  PEC + ZNE for mid-circuit measurements, *tested on adaptive phase estimation* on a
  KRISS superconducting chip. Also Gupta et al. 2023 (PEC for dynamic circuits, IBM),
  Santos & Uzdin 2025, Shirgure & Niu 2026 ("branching errors", IBM hardware).
* Fitting all of the data, not the top bar, is how modern single-ancilla
  ("early fault-tolerant") phase estimation works: Lin & Tong, PRX Quantum 3, 010318
  (2022); Ding & Lin, QCELS, PRX Quantum 4, 020331 (2023); Blunt et al., PRX Quantum 4,
  040341 (2023, on Rigetti hardware with readout mitigation); Kimmel, Low & Yoder,
  PRA 92, 062315 (2015); Dutkiewicz, Terhal & O'Brien, Quantum 6, 830 (2022).
* Baseline hardware study: Córcoles et al., PRL 127, 100501 (2021): adaptive vs.
  non-adaptive QPE on IBM hardware; the advantage needs low noise and low latency.

**Our positioning:** the papers above use general-purpose fixes that cost extra
circuits or extra measurements (PEC/ZNE sampling overhead, repeated measurements). We
test an **algorithm-aware decoder**. It knows the structure of IPE, needs no extra
circuits, and only post-processes the same histogram. On the same hardware data we
compare four decoders: (a) top bar, (b) standard readout fix, (c) a repeated-
measurement majority-vote baseline *in the spirit of* Koh et al., (d) our fit.
⚠️ Jang et al. also use phase estimation as their test case, so read it before
claiming anything as new.

### B.3 Results so far (simulation)
* **Standard fix vs. ours (theory, unlimited shots, t = 5, 25 phases):** for standard
  QPE the standard fix is exact (bias ≤ 0.004 grid steps). For IPE the standard fix
  leaves a bias of up to **0.37 grid steps**. That is *worse than no fix* (0.13–0.20).
  Our fit: 0.004. (fig `decoders`, panel a; unit tests.)
* **Device-noise simulation (Torino model, t = 6, 200 shots per estimate):** fitting the
  whole histogram is **15–20× more accurate** than the top bar for both methods. Our
  noise-aware fit adds only a little on top here, because the qubits we use have only
  ~1% readout error. **So the size of the readout-fix effect on hardware depends on the
  real mid-circuit readout error**, which the calibration circuits measure.
* **Error injection (supporting evidence):** deliberately flipping the first-measured
  bit barely hurts IPE on generic phases (0.81 → 0.80 within one step, noiseless) but
  drops standard QPE to 0.09. Flipping it *before* the inverse QFT uses it makes
  standard QPE behave exactly like IPE. This shows *how* misreads spread through
  feed-forward (fig `inject_fake_torino`).
* **Known limitation: mirror ambiguity.** Just next to a grid point, φ and its mirror
  image give almost the same histogram, so a fit can pick the wrong side. Generic test
  phases are chosen ≥ 0.15 grid steps away from grid points; report this honestly.

### B.4 Hardware for Part B (tier B, human-run, only if budget remains)
`decode` (28 circuits incl. the 3-vote IPE baseline) + `inject` (24) ≈ 2.6 min QPU.
Analysis is one command (`scripts/decode_eval.py <results>`) and was rehearsed on
fake-backend data in hardware format.

### B.5 Definition of done (Part B)
- [ ] Koh et al. and Jang et al. read in full; positioning paragraph written
- [ ] Tier-B hardware results decoded; hardware panel added to `decoders` and
      `inject` figures
- [ ] Mid-circuit readout error estimated from the `cal_twice` circuits and used in the
      IPE model
- [ ] One report section (≈ 1–1.5 pages)

---

## Part C: Extra simulation results (already done; include if space allows)
Hybrid "m bits per round" QPE (never wins; heavy-hex has no triangles, so m ≥ 2 needs
SWAPs), "repeated powers" mode (generic black-box U cost, Lecture 7 slide 23),
noise ablation, gate-vs-readout crossover map, feed-forward latency sweep. Figures exist
in `figures/`.

---

## Report outline (5–8 pages)
1. Abstract
2. Introduction: QPE and Shor (Lecture 7); IPE; related work; contributions
3. Background: QPE, Fejér kernel, 4/π² bound; IPE and the semiclassical equivalence
   (Griffiths & Niu 1996): a controlled rotation followed by measuring its control =
   measure first, then a classically controlled rotation
4. Methods: circuits, phases, metrics, noise models (incl. idle), shared qubit patch,
   hardware protocol
5. Results A: noiseless, resources, noisy simulation + error budget, hardware vs. twin
6. Results B (optional): decoders, error injection
7. Conclusion: limitations (toy U; exact eigenstate; one device and day; transpiler
   randomness; mirror ambiguity), pitfalls (Aer batching bug; no scheduling with
   control flow), next steps
8. References
9. AI usage statement (required; from `report/ai_log.md`)

## References (status)
Abstract or metadata checked by AI search: Koh/Koh/Thompson 2026; Jang et al. 2026;
Gupta et al. 2023; Santos & Uzdin 2025; Shirgure & Niu 2026; Córcoles et al. 2021;
Lin & Tong 2022; Ding & Lin 2023; Blunt et al. 2023; Kimmel/Low/Yoder 2015;
Dutkiewicz/Terhal/O'Brien 2022; Govia et al. 2023 (mid-circuit measurement
benchmarking); Hothem, Hines et al. 2024.
Standard references still to check: Kitaev 1995 (arXiv:quant-ph/9511026); Griffiths &
Niu, PRL 76, 3228 (1996); Dobšíček et al., PRA 76, 030306(R) (2007); Nielsen & Chuang
§5.2; Cleve et al., Proc. R. Soc. A 454, 339 (1998).
**Course rule:** a human must read every paper before it is cited. An AI having read
the abstract does not count.
