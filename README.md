# Standard vs. Iterative Quantum Phase Estimation on IBM hardware

Final project for CS 198-148 Quantum Algorithms DeCal (Fall 2026), based on Lecture 7
(QFT & QPE).

* [PLAN.md](PLAN.md): what we are doing and why (core goal + optional extension)
* [AGENTS.md](AGENTS.md): task board, rules (incl. human-only hardware steps), log. **Start here.**

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

All commands below assume `PYTHONPATH=src` and the venv's python.

## Reproduce

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q tests          # 32 tests
PYTHONPATH=src .venv/bin/python scripts/run_sims.py all      # simulator experiments -> results/
PYTHONPATH=src .venv/bin/python scripts/plots.py             # figures/
PYTHONPATH=src .venv/bin/python scripts/summarize.py noisy_fake_torino   # metrics table
PYTHONPATH=src .venv/bin/python scripts/decode_eval.py decode_fake_torino # extension: decoders
```

## Real hardware (human-run only)

See AGENTS.md tasks H1–H4 and the docstring of `scripts/hardware.py`. A full offline rehearsal on a fake device:

```bash
PYTHONPATH=src .venv/bin/python scripts/hardware.py submit --backend fake_torino --dry-run
```

## Layout

- `src/qpe/circuits.py`: standard, iterative and block-hybrid QPE circuits
- `src/qpe/theory.py`: Fejér-kernel distribution, readout-error propagation models
- `src/qpe/noise.py`: device noise models, component scaling, idle-delay insertion
- `src/qpe/runner.py`: shared qubit patch, transpile, run, resource counts
- `src/qpe/decoders.py`: extension: histogram decoders and readout handling
- `scripts/`: experiments, hardware workflow, plotting
