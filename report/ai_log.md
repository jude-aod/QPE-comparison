# AI usage log (for the required AI statement, guidelines §6)

Record: date, tool, task, representative prompt, what we did with the output, how we verified.

| Date | Tool | Task | Verification |
|---|---|---|---|
| 2026-12-16 | Claude Code (Claude Opus 5.5) | Literature search for the extension (abstracts only, via web search; humans must read the papers); restructured PLAN.md into core + extension; wrote decoders, 3-vote IPE circuit, decode_eval script, AGENTS.md | 32 unit tests incl. vote circuit vs. model, standard readout fix exact for QPE but not for IPE, unbiasedness of the noise-aware fit. **TODO: humans read Koh et al. 2026 / Jang et al. 2026 and check the framing.** |
| 2026-12-05 | Claude Code (Claude Opus 5.5) | Scoped the project from DESCRIPTION.md + Lecture 7; drafted PLAN.md; wrote first versions of circuits, theory models, noise handling, experiment and hardware scripts | 23 unit tests: methods vs. Fejér kernel; analytic readout model vs. Aer; regression test for an Aer batching bug. **TODO: teammates re-derive the readout-propagation model by hand and review every module.** |

Representative prompt (2026-12-05): "See the docs directory … start working on/drafting a plan
for the project … go above and beyond and discover something completely new."
