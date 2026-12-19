# AGENTS.md: how to work on this project (for humans and AI agents)

Read this file first, every session. It holds the task board, the rules, and the log.
[PLAN.md](PLAN.md) explains *what* the project is and *why*; this file tracks *who does
what, in what order*.

---

## 0. Start-of-session checklist (agents: do this before anything else)

1. Read §1 (rules) and §3 (task board). Pick a task whose status is `todo` and whose
   dependencies are `done`. Prefer tasks your role may do (**[HUMAN]** = humans only).
2. **Claim it:** change its status to `doing (<your name or agent>, <date>)` *before*
   you start, and save the file. If a task is already `doing`, don't touch its files.
3. Run the tests: `PYTHONPATH=src .venv/bin/python -m pytest -q tests` (all must pass).
4. Do the task. Touch only the files listed for it. If you must touch others, say so
   in the log.
5. **Finish:** run the tests again; regenerate figures if results changed
   (`scripts/plots.py`); set status to `done (<date>)`; add one line to §5 Log
   (what changed, result files, key numbers); add an entry to `report/ai_log.md` if an
   AI did any of it (course rule, see §1).
6. If you learned something that changes the plan (a result, a dead end, a bug), update
   the matching "Status" line in PLAN.md and say so in the log.
7. If you stop partway, set status to `blocked: <why>` or back to `todo` with a note.
   Never leave a stale `doing`.

New task? Add a row to the right table in §3 with the next free ID, a "done when", the
files it touches, and its dependencies. Split anything bigger than ~2 hours.

---

## 1. Rules

**Hardware and secrets**
* Running on real IBM hardware is part of the core goal, and **only a human does it**.
  Agents must **never** run `scripts/hardware.py submit/retrieve/twin` against an
  `ibm_*` backend, never create or modify IBM accounts, and never read, print, store or
  commit API tokens. Agents *may* run everything with `--backend fake_*` (offline
  rehearsal; free; it never contacts IBM).
* Tokens live only in the human's local Qiskit config (`save_account`). Never in the
  repo, never in chat logs.
* QPU time is limited (rough estimates: tier A ≈ 1.7 min, tier B ≈ 2.6 min). Always
  run `hardware.py plan` first, and the `smoke` suite before a big submission.

**Honesty (course guidelines §6: violating these fails the project)**
* No fabricated references, quotes, numbers or results. A paper may be cited only after
  a **human** has read it. AI summaries of abstracts don't count.
* Every number in the report must come from a file in `results/` via a script. Don't
  hand-edit `results/*.json` or `figures/*`. Regenerate them.
* Log every AI contribution in `report/ai_log.md` (tool, task, how it was verified).
* Report negative results and limitations plainly (see PLAN.md: mirror ambiguity, Aer
  batching bug, small readout-fix effect at low readout error).

**Git**
* Don't add `Co-Authored-By` (or other AI attribution) trailers to commits. Record AI
  help in `report/ai_log.md` instead.
* Course materials (`docs/*.pdf`) are git-ignored on purpose. Don't commit them.

**Scope**
* **Part A (core) comes first.** Don't spend report space or QPU budget on Part B until
  the Part A tasks marked as blockers are done.

---

## 2. Quick reference

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
export PYTHONPATH=src                       # or prefix every command with it
.venv/bin/python -m pytest -q tests                              # 33 tests
.venv/bin/python scripts/run_sims.py all --backend fake_torino   # all simulations (~5 min)
.venv/bin/python scripts/plots.py                                # all figures
.venv/bin/python scripts/summarize.py noisy_fake_torino          # metrics table, any results file
.venv/bin/python scripts/decode_eval.py decode_fake_torino       # Part B decoders, any results file
.venv/bin/python scripts/hardware.py plan   --backend fake_torino --suite core   # offline rehearsal
.venv/bin/python scripts/hardware.py submit --backend fake_torino --suite core --dry-run
.venv/bin/python scripts/plots.py hardware                       # S1 figure, newest hw run (real beats dry run)
.venv/bin/python scripts/tables.py --sim noisy_fake_torino       # S2 LaTeX tables -> report/tables/
.venv/bin/python scripts/decode_eval.py hw_..._results --readout mid   # S4: IPE uses mid-circuit readout
cd report && latexmk -pdf main.tex                               # report (set \hwbackend in main.tex)
```

**Repo map**

| Path | What | Notes |
|---|---|---|
| `src/qpe/circuits.py` | standard / iterative / hybrid QPE builders, `inject`, `repeat` (votes) | conventions in module docstring |
| `src/qpe/theory.py` | Fejér kernel; exact readout-error models (incl. feed-forward) | |
| `src/qpe/analysis.py` | metrics, majority-vote decoding of raw counts | |
| `src/qpe/decoders.py` | Part B: top bar, standard readout fix, histogram fits | |
| `src/qpe/noise.py` | device noise models, idle-delay insertion | |
| `src/qpe/runner.py` | shared qubit patch, transpile, simulate, resource counts | runs static/dynamic circuits in separate batches (Aer bug) |
| `src/qpe/experiments.py` | phases, t values, results I/O | |
| `scripts/run_sims.py` | all simulator experiments → `results/` | |
| `scripts/hardware.py` | **human-run** hardware workflow (plan/submit/retrieve/twin) | suites in `SUITES` (tier A/B) |
| `scripts/decode_eval.py` | Part B decoder comparison → `results/decode_eval_*.json` | |
| `scripts/plots.py` | every figure → `figures/` | `plots.py hardware [name]` for the S1 figure |
| `scripts/tables.py` | LaTeX tables → `report/tables/` | |
| `report/` | `main.tex` + `sections/*.tex`, `refs.bib` (all UNVERIFIED until R1), `tables/`, `ai_log.md` | set `\hwbackend` in `main.tex` after H1 |

**Conventions** (don't break them; tests depend on them): U = P(2πφ), φ ∈ [0,1),
eigenstate |1⟩; integer outcome x, estimate x/2ᵗ; clbit k has weight 2ᵏ; ancilla j
picks up U^(2ʲ) and is measured into clbit t−1−j; IPE measures j = t−1 first. Results
files: `results/<experiment>_<backend>.json`; hardware: `results/hw_<backend>_<stamp>_*`.

---

## 3. Task board

Status values: `todo` · `doing (<who>, <date>)` · `done (<date>)` · `blocked: <why>`.
**Lane** = who can do it in parallel. Tasks in different lanes don't touch the same
files, so two people (or agents) can work at once. **Deps** must be `done` first.

### Lane H: Hardware (**[HUMAN] only**, sequential)

| ID | Task | Deps | Done when | Status |
|---|---|---|---|---|
| H1 | **[HUMAN]** Get IBM Quantum access (course credits or IBM's free Open Plan; check current terms). Save the account locally: `from qiskit_ibm_runtime import QiskitRuntimeService; QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="…", instance="…")`. Pick a Heron backend that supports dynamic circuits and write its name here: **ibm_fez** (also available: ibm_kingston) (**note: `ibm_torino` was retired 2026-04-01**; `ibm_fez` / `ibm_marrakesh` are on the Open Plan and already have matching `noisy_fake_*` simulations, so the S1 figure gets sim points. Then set `\hwbackend` in `report/main.tex`.) | – | `QiskitRuntimeService().backend("<name>")` works | done (2026-12-17) |
| H2 | **[HUMAN]** Smoke test: `hardware.py plan --backend <ibm> --suite smoke`, then `submit --backend <ibm> --suite smoke`, then `retrieve --manifest results/hw_…_manifest.json` | H1 | results file exists, P(correct) for t=2 looks sane (> 0.8) | todo |
| H3 | **[HUMAN]** Tier A run: `plan` then `submit --suite core`; `retrieve`; then `twin --manifest … --idle` and `twin --manifest …` (no idle) | H2 | `hw_*_results.json`, `hw_*_twin.json`, `hw_*_twin_idle.json` in `results/`; job IDs in manifest | todo |
| H4 | **[HUMAN]** *(optional, Part B)* Tier B run if budget remains: `submit --suite decode inject`; `retrieve`; `twin --idle` | H3, B1 decided | results files exist | todo |
| H5 | **[HUMAN]** Create the shared/public git repo (guidelines §5 require a public code link). Don't commit `.venv/` or tokens (`.gitignore` covers `.venv`) | – | repo URL: https://github.com/jude-aod/QPE-comparison (public; course PDFs in `docs/` are git-ignored) | done (2026-12-16) |

### Lane S: Analysis code (agents OK; prepare now with dry-run data)

| ID | Task | Files | Deps | Done when | Status |
|---|---|---|---|---|---|
| S1 | Hardware-vs-twin-vs-sim-vs-theory figure for tier A (P(correct) vs t, per method; error-when-wrong). Build and test on a fake dry run (`submit --backend fake_torino --suite core --dry-run`, then `twin`), then rerun on real data after H3 | `scripts/plots.py` (new `fig_hardware`) | – | figure renders from a dry-run results file; regenerated after H3 | code done (2026-12-16), dry-run figure renders; **rerun `plots.py hardware` after H3** |
| S2 | Hardware tables for the report: resources (qubits, CZ, depth, mid-circuit ops, est. µs) and accuracy per t, read from results JSON; output LaTeX `tabular` to `report/tables/` | `scripts/tables.py` (new) | – | `report/tables/*.tex` generated by script | done (2026-12-16) |
| S3 | After H3: analyse tier A. Does IPE still win? Compare with the idle-aware twin vs. plain twin (which predicts hardware better?). Update PLAN.md A.3 status | `scripts/*`, PLAN.md | H3, S1 | numbers in log + PLAN.md | todo |
| S4 | Read `cal_twice` circuits → estimate *mid-circuit* readout error per qubit (first of two reads vs. prepared state); add `readout_from_cal_twice` to `decoders.py` and a flag in `decode_eval.py` to use it for IPE | `src/qpe/decoders.py`, `scripts/decode_eval.py`, tests | – | unit test on synthetic counts; works on dry-run file | done (2026-12-16) |
| S5 | *(Part B)* Hardware dots on `inject` and `decoders` figures | `scripts/plots.py` (`fig_inject`, `fig_decoders`) | H4 | figures show hardware | todo |
| S6 | *(Part B, optional research)* Add system-qubit T1 decay (idle) to the IPE likelihood; check whether it reduces the remaining bias on device-noise sims | `src/qpe/theory.py`, `decoders.py` | – | sim table before/after | todo |

### Lane W: Writing (humans; agents may draft, humans must check and edit)

| ID | Task | Files | Deps | Done when | Status |
|---|---|---|---|---|---|
| W1 | Report skeleton: LaTeX `report/main.tex` with all sections from PLAN.md outline, figure includes, bib file | `report/main.tex`, `report/refs.bib` | – | compiles to PDF | done (2026-12-16) |
| W2 | Background: QPE + Fejér kernel + 4/π² bound; IPE + semiclassical equivalence (short proof). **A human re-derives the IPE correction angles and the equivalence by hand** (needed for the AI statement's verification) | `report/sections/background.tex` | W1 | section written + derivation checked by a human | todo |
| W3 | Methods: circuits (use `figures/circuit_*`), phases, metrics, noise models (why idle delays were added), shared qubit patch, hardware protocol | `report/sections/methods.tex` | W1 | written | todo |
| W4 | Results (simulation): noiseless, resources, noisy + error budget (figs `noiseless_t4`, `resources_torino`, `noisy_success`, `ablation_fake_torino`) | `report/sections/results_sim.tex` | W1 | written; every number traceable to results/ | todo |
| W5 | Results (hardware) | `report/sections/results_hw.tex` | S3 | written | todo |
| W6 | Intro + related work + contributions; conclusion with limitations, dead ends, next steps | `report/sections/intro.tex`, `conclusion.tex` | R1 | written | todo |
| W7 | *(Part B)* Extension section: decoders + error injection, positioned against Koh et al. / Jang et al. | `report/sections/extension.tex` | R2, S5 or sim-only | written | todo |
| W8 | **[HUMAN]** AI usage statement (tools, tasks, verification, 3–5 prompts) from `report/ai_log.md` | `report/sections/ai.tex` | – | written by a human | draft done (Claude, 2026-12-18); **humans: check every sentence, confirm or delete the two red \todo checks, compile** |
| W9 | Final pass: 5–8 pages, all figures regenerate, tests pass, code link, `TeamXX_Final.pdf` | – | all | submitted | todo |

### Lane R: Reading (**[HUMAN]** reads; agents may help find and summarize, never cite unread work)

| ID | Task | Deps | Done when | Status |
|---|---|---|---|---|
| R1 | Read the core references: Kitaev 1995; Griffiths & Niu 1996; Dobšíček et al. 2007; Córcoles et al. 2021; Nielsen & Chuang §5.2. Note what Córcoles et al. compared, so we don't overclaim | – | notes in `report/reading_notes.md`; `refs.bib` entries verified | todo |
| R2 | *(Part B)* Read Koh, Koh & Thompson 2026 (does their protocol = our 3-vote baseline? fix the `repeat` docstring if not) and Jang et al. 2026 (what exactly is new in ours vs. theirs?) | – | positioning paragraph in reading notes | todo |
| R3 | *(Part B, optional)* Skim Lin & Tong 2022, Ding & Lin 2023, Blunt et al. 2023 for the "fit the whole histogram" framing | – | 3–5 lines each in notes | todo |

### Done

| ID | Task | Done |
|---|---|---|
| D1 | Circuits (standard, iterative, hybrid), theory, noise models, runner, 32 tests | 2026-12-05/16 |
| D2 | All simulation experiments + figures (noiseless, resources, 3 noise models, ablation, crossover, latency, injection) | 2026-12-05 |
| D3 | Hardware workflow incl. tiers, shared qubit patch, calibration circuits, twin; offline rehearsal passes | 2026-12-16 |
| D4 | Part B code: decoders, 3-vote IPE, `decode_eval.py`, `decoders` figure, decode simulation | 2026-12-16 |

**Critical path (Part A):** H1 → H2 → H3 → S3 → W5 → W9. Everything else can run in
parallel with it. Start W1–W4, R1, S1, S2 right away.

---

## 4. Known pitfalls

* **Aer batching bug** (qiskit-aer 0.18.x): static and dynamic circuits in one batch
  under a full-device noise model → static ones silently return all zeros. `runner.py`
  batches them separately; regression test exists. Keep it that way.
* **No scheduling with control flow:** Qiskit refuses to schedule dynamic circuits, so
  idle noise is added by `noise.insert_idle_delays` (an approximation; feed-forward
  latency is an assumed parameter, default 1 µs).
* **Mirror ambiguity** in histogram fits next to grid points (see PLAN.md B.3).
* **Classical-expression conditions** (majority vote, `repeat=3`) work in Aer and
  transpile for the Heron target. That they *run* on the real device is checked by
  tier B only. If it fails there, drop the vote variant.
* Hardware results include calibration records (`kind == "cal"`/`"cal_twice"`). Scripts
  that loop over records must skip them (see `summarize.py`).

---

## 5. Log (newest first, one line per finished task or finding)

* 2026-12-18 · Claude (agent) · W8 drafted at the user's request: `report/sections/ai.tex` (tools, tasks, verification, 4 prompts) from `report/ai_log.md`. Two red `\todo` lines remain for human-only checks (hand re-derivation + code review; papers read). Not compiled (no LaTeX on this machine). Tests: 33 pass.

* 2026-12-17 · human · H1 done: account saved locally; `QiskitRuntimeService().backends()` lists ibm_fez, ibm_kingston. Using ibm_fez.

* 2026-12-16 · Claude (agent) · S1/S2/S4/W1. New `fig_hardware` (`plots.py hardware`),
  `scripts/tables.py`, `decoders.cal_twice_rates` / `readout_from_cal_twice` +
  `decode_eval.py --readout mid`, LaTeX skeleton `report/main.tex` (compiles; red
  placeholders until hardware files exist). All rehearsed on a fake_torino dry run
  (`results/hw_fake_torino_20261216_200723_*`, labelled DRY RUN, not for the report).
  Dry run: exact phase t=6 P(correct) qpe 0.593 / ipe 0.919; idle twin 0.589 / 0.837.
  Mixed static+dynamic SamplerV2 job on the fake backend did *not* hit the Aer batching
  bug. Note: `hardware.py` docstring said core = ~45 circuits incl. hqpe2; it is 30 + 4
  cal (fixed docstring). ibm_torino retired 2026-04-01 (IBM announcement): docs now point
  to ibm_fez / ibm_marrakesh; core plan on both fake models ≈ 1.7 min QPU. Tests: 33 pass.

* 2026-12-16 · Claude (agent) · Git repo created and pushed to GitHub (H5). Commits must not carry AI co-author trailers (team preference).

* 2026-12-16 · Claude (agent) · Restructured into Part A (core) / Part B (extension).
  Hardware suites now tiered (`smoke`, `core` = qpe+ipe only, `decode`, `inject`,
  `hybrid`, …). Added decoders, 3-vote IPE, `decode_eval.py`, `decoders` figure. Found:
  standard readout fix biases IPE by up to 0.37 grid steps (theory); whole-histogram
  fit is 15–20× more accurate than the top bar in device-noise simulation. Tests: 32
  pass.
* 2026-12-05 · Claude (agent) · Initial code, simulations, figures, PLAN.md. Found the
  Aer batching bug; IPE beats standard QPE in all noisy simulations for t ≥ 3.
