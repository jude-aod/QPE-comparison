"""Print a metrics table for a results file: python scripts/summarize.py noisy_fake_torino"""
import json, sys
import pandas as pd
from qpe import analysis
from qpe.experiments import RESULTS

def table(name):
    rows = []
    for r in json.loads((RESULTS / f"{name}.json").read_text()):
        if r.get("kind", "qpe") != "qpe":  # skip hardware calibration circuits
            continue
        p = analysis.counts_to_dist(r["counts"], r["t"])
        m = analysis.metrics(p, r["phi"], r["t"]).as_dict()
        base = {k: r.get(k) for k in ("target", "method", "t", "phase_name", "ablation",
                                       "gate_scale", "readout_scale", "ff_latency_s")}
        kw = r.get("kwargs") or {}
        base["power_mode"] = kw.get("power_mode", "native")
        base["variant"] = (("inject" if kw.get("inject") else "inject_early" if kw.get("inject_early")
                            else f"vote{kw['repeat']}" if kw.get("repeat", 1) > 1 else "plain"))
        base["two_q"] = r["resources"]["two_qubit_gates"]
        base["dur_us"] = r["resources"].get("est_duration_us")
        rows.append({**base, **m})
    return pd.DataFrame(rows).dropna(axis=1, how="all")

if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    df = table(sys.argv[1])
    cols = [c for c in ["target","variant","power_mode","ablation","phase_name","method","t","two_q","dur_us",
            "p_success","p_success_ideal","p_within_bin","mean_error","mean_error_if_wrong","lam_fit"] if c in df]
    print(df[cols].sort_values([c for c in ["target","power_mode","ablation","phase_name","t","method"] if c in df]).round(3).to_string(index=False))
