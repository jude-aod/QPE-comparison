# AI usage log (for the required AI statement, guidelines §6)

Record: date, tool, task, representative prompt, what we did with the output, how we verified.

| Date | Tool | Task | Verification |
|---|---|---|---|
| 2026-12-18 | Claude Code (Claude Opus 5.5) | Drafted the AI usage statement (`report/sections/ai.tex`) from this log | Authors to check every sentence; human-only checks left as red \todo lines |
| 2026-12-16 | Claude (Claude Opus 5.5, Claude app agent) | S1 hardware figure (`fig_hardware`), S2 `scripts/tables.py`, S4 mid-circuit readout from `cal_twice` (`readout_from_cal_twice`, `decode_eval --readout mid`), W1 LaTeX skeleton + `refs.bib` (standard refs only, all marked UNVERIFIED), docstring fix in `hardware.py` | New unit test recovers known mid-circuit/terminal readout errors from synthetic calibration counts; 33 tests pass; whole pipeline run on a fake_torino dry run + both twins; figure, tables and PDF inspected visually. **TODO: humans check refs.bib metadata (R1) and review the new code.** |
| 2026-12-16 | Claude Code (Claude Opus 5.5) | Literature search for the extension (abstracts only, via web search; humans must read the papers); restructured PLAN.md into core + extension; wrote decoders, 3-vote IPE circuit, decode_eval script, AGENTS.md | 32 unit tests incl. vote circuit vs. model, standard readout fix exact for QPE but not for IPE, unbiasedness of the noise-aware fit. **TODO: humans read Koh et al. 2026 / Jang et al. 2026 and check the framing.** |
| 2026-12-05 | Claude Code (Claude Opus 5.5) | Scoped the project from DESCRIPTION.md + Lecture 7; drafted PLAN.md; wrote first versions of circuits, theory models, noise handling, experiment and hardware scripts | 23 unit tests: methods vs. Fejér kernel; analytic readout model vs. Aer; regression test for an Aer batching bug. **TODO: teammates re-derive the readout-propagation model by hand and review every module.** |

Representative prompt (2026-12-05): "See the docs directory … start working on/drafting a plan
for the project … go above and beyond and discover something completely new."
