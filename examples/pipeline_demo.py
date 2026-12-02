"""V4 demonstration: attribution over a real pipeline, not a single resampling step.

Run from the repository root:

    python examples/pipeline_demo.py

It writes ``examples/out/topology.json``, two figures and a ``.sra_bug_report``. The numbers it
prints are the argument: three of four nodes look harmless when checked one at a time, and the
chain as a whole is off by more than one hundred per cent.
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from sra_opt.attribution import (DeficitGame, counterfactuals, exact_shapley,  # noqa: E402
                                 interactions)
from sra_opt.deadlock import (DeadlockGuard, DeadlockTriggered, TopologicalGuard,  # noqa: E402
                              LIABILITY_PHRASE)
from sra_opt.pipeline import RecordSet, standard_pipeline  # noqa: E402
from sra_opt.profiles import BETA, PROFILES  # noqa: E402
from sra_opt.visualizer_v3 import (signed_matrix, waterfall,  # noqa: E402
                                   write_bug_report)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
FEATURE = "zcr_per_second"
RATIOS = (2.5, 4.0, 6.25, 12.5, 25.0, 50.0)


def build():
    records = RecordSet(n_records=4, seed=1)
    pipeline = standard_pipeline(FEATURE, band=20.0, seconds=10.0)
    return records, pipeline


def interaction_matrix(nodes, inter):
    """Pairwise interaction indices as a symmetric matrix, NaN on the diagonal and below."""
    n = len(nodes)
    M = np.full((n, n), np.nan)
    for row in inter["pairs"]:
        a, b = row["pair"]
        i, j = nodes.index(a), nodes.index(b)
        M[i, j] = M[j, i] = row["interaction"]
    return M


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    records, pipeline = build()
    game = DeficitGame(pipeline, records, ratio=2.5)
    nodes = pipeline.names

    singles = {n: game.value(frozenset([n])) for n in nodes}
    pairs = {"+".join(p): game.value(frozenset(p))
             for p in itertools.combinations(nodes, 2)}
    full = game.value(frozenset(nodes))
    shap = exact_shapley(game, nodes)
    inter = interactions(game, nodes)
    cf = counterfactuals(game, nodes)

    print("pipeline:", " -> ".join(nodes))
    print("feature :", FEATURE, "at r =", game.ratio)
    print("\nsingle-node checks (a naive audit stops here):")
    for n, v in singles.items():
        print("   %-12s %.4f" % (n, v))
    print("   %-12s %.4f" % ("ALL FOUR", full))
    print("\nShapley:")
    for n, v in sorted(shap["shapley"].items(), key=lambda kv: -kv[1]):
        print("   %-12s %+.4f  (%+.0f%%)" % (n, v, 100 * v / max(shap["full"], 1e-12)))
    print("\ninteractions (negative = the pair cancels):")
    for row in inter["pairs"]:
        if abs(row["interaction"]) > 1e-6:
            print("   %-24s %+.4f  %s" % ("+".join(row["pair"]), row["interaction"],
                                          row["reading"]))
    print("\ncounterfactual repair effects:")
    for n, rec in cf["per_node"].items():
        print("   %-12s %+.4f  %s" % (n, rec["absolute_change"], rec["verdict"]))

    # ---- figures
    M = interaction_matrix(nodes, inter)
    hm = signed_matrix(os.path.join(OUT, "topology_heatmap.png"), nodes, nodes, M,
                       title="Topology heatmap: pairwise interaction, negative cancels")
    contribs = [{"label": "%s  (%+.0f%%)" % (n, 100 * v / max(shap["full"], 1e-12)),
                 "delta": float(v)} for n, v in shap["shapley"].items()]
    wf = waterfall(os.path.join(OUT, "attribution_waterfall.png"), contribs,
                   baseline=shap["full"],
                   title="Attribution: Shapley share of the end-to-end deficit")

    # ---- the commit gate
    guard = TopologicalGuard(root=OUT, guard=DeadlockGuard(root=OUT))
    guard.register_weights(shap["shapley"])
    tampered = dict(shap["shapley"])
    tampered["feature"] = 0.0
    try:
        guard.check_commit(target="pipeline_config.bin", weights=tampered)
        tamper = {"caught": False}
    except DeadlockTriggered as exc:
        tamper = {"caught": True, "reason": exc.reason, "exit_code": exc.exit_code}
    waiver = guard.check_commit(target="pipeline_config.bin", weights=shap["shapley"],
                                allow_waiver=True, waiver_phrase=LIABILITY_PHRASE)

    # ---- profiles
    profile_rows = {}
    for key, prof in PROFILES.items():
        try:
            profile_rows[key] = {"ok": True, "exact_below": prof.exact_below,
                                 "would_use": "exact" if len(nodes) <= prof.exact_below
                                 else ("surrogate" if prof.allow_surrogate else "refuse")}
        except Exception as exc:  # noqa: BLE001 - the refusal is the interesting case
            profile_rows[key] = {"ok": False, "error": str(exc)}

    report = {
        "pipeline": pipeline.as_dict(),
        "ratio": game.ratio,
        "single_node": {k: round(v, 6) for k, v in singles.items()},
        "pair": {k: round(v, 6) for k, v in pairs.items()},
        "all_nodes": round(full, 6),
        "shapley": shap["shapley"],
        "shapley_full": shap["full"],
        "interactions": inter,
        "counterfactuals": cf,
        "every_node_compliant": all(v <= 1e-6 for k, v in singles.items()
                                    if k in ("anti_alias", "resample")),
        "commit_gate": {"tamper": tamper, "waiver": waiver},
        "profiles": profile_rows,
        "beta_shell_refuses_surrogate": not BETA.allow_surrogate,
    }
    with open(os.path.join(OUT, "topology.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)

    write_bug_report(os.path.join(OUT, ".sra_bug_report"), report, seed=1,
                     command="python examples/pipeline_demo.py",
                     inputs={"feature": FEATURE, "ratios": list(RATIOS),
                             "records": records.n_records})

    print("\nfigures:", os.path.basename(hm), os.path.basename(wf))
    print("tamper at commit:", tamper)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
