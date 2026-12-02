"""Attribution over the pipeline: Shapley, counterfactuals, and the pairs that cancel.

The question V4 exists for is not "how much does the grid matter" but "which node in the chain
is responsible, and would fixing it help". Those are different questions, and the second one is
the one a user acts on. This module answers both, and keeps them apart:

* **Shapley values** allocate the end-to-end deficit across the stages that were degraded. The
  value function is ``v(S) = deficit when exactly the stages in S are degraded``, so the game is
  well defined and the allocation has the usual efficiency property: the Shapley values sum to
  the full degradation deficit. That is what makes "node A carries 70 %" a meaningful sentence.

  It is also why the sentence can mislead. Shapley is a *marginal* allocation over coalitions,
  not a causal effect. A node can carry a large share precisely because it is paired with a
  partner that hides its damage — which is the case the design calls attribution tyranny.

* **Counterfactuals** answer the actionable question: with everything else held at its real
  setting, does ``do(node = correct)`` change the end-to-end deficit? If a node carries 70 % of
  the allocation but its repair moves nothing, the allocation is describing a cancellation, not
  a cause.

* **Interaction indices** find the cancelling pairs. For nodes *i*, *j*,

      I_ij = v({i,j}) - v({i}) - v({j}) + v({})

  is negative exactly when the two together do less damage than the sum of their separate
  damages — "rob a wall to patch another". This is the detection the design asks for, and it is
  not mutual information: MI is non-negative, symmetric in a way that discards sign, and cannot
  distinguish cancellation from reinforcement. A signed interaction is what the question needs.

Cost: exact Shapley needs ``2**n`` evaluations. At four or five stages that is nothing; at
twelve it is 4096 runs and at twenty it is a million. :func:`surrogate_attribution` therefore
samples a subset of coalitions, fits a surrogate, ranks the nodes, and spends the remaining
budget verifying the ones it flagged — the same predict-then-verify trade as the grid search.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from .pipeline import Pipeline, RecordSet

try:
    from sklearn.ensemble import RandomForestRegressor

    _HAVE_SKLEARN = True
except Exception:  # pragma: no cover
    _HAVE_SKLEARN = False


# ---------------------------------------------------------------------- value function
@dataclass
class DeficitGame:
    """``v(S)``: the deficit caused by degrading exactly the stages in ``S``.

    The reference is the *correct* pipeline at the same grid, not the correct pipeline at a
    finer grid. That choice is what makes the game about the nodes rather than about the grid:
    both sides see the same rate ratio, so whatever is left over is attributable to the
    degradations. Measuring against a finer reference instead would bury every node effect
    under the grid change itself, which is how a single-point check ends up reporting that
    everything is fine.
    """

    pipeline: Pipeline
    records: RecordSet
    ratio: float
    cache: dict = field(default_factory=dict, init=False)
    calls: int = field(default=0, init=False)

    @property
    def target_fs(self) -> float:
        return self.ratio * self.pipeline.band

    def reference(self) -> np.ndarray:
        """Per-record feature values from the correct pipeline at this ratio."""
        key = ("__ref__",)
        if key not in self.cache:
            fs = self.target_fs
            self.cache[key] = np.array([
                self.pipeline.feature_value(x, self.records.fs_ref, fs, frozenset())
                for x in self.records.signals])
            self.calls += 1
        return self.cache[key]

    def value(self, degraded) -> float:
        """Median relative deficit against the correct pipeline at the same grid."""
        fs_key = frozenset(degraded)
        if fs_key in self.cache:
            return self.cache[fs_key]
        if not fs_key:
            self.cache[fs_key] = 0.0
            return 0.0
        ref = self.reference()
        fs = self.target_fs
        arm = np.array([self.pipeline.feature_value(x, self.records.fs_ref, fs, fs_key)
                        for x in self.records.signals])
        self.calls += 1
        val = float(np.median(np.abs(arm - ref) / (np.abs(ref) + 1e-12)))
        self.cache[fs_key] = val
        return val


# ---------------------------------------------------------------------- exact Shapley
def exact_shapley(game: DeficitGame, nodes: list[str] | None = None,
                  max_nodes: int = 12) -> dict:
    """All ``2**n`` coalitions, then the Shapley allocation. Refuses to run past ``max_nodes``."""
    nodes = nodes or game.pipeline.names
    n = len(nodes)
    if n > max_nodes:
        raise ValueError("%d nodes is 2**%d coalesced runs; use surrogate_attribution"
                         % (n, n))
    values = {}
    for r in range(n + 1):
        for subset in itertools.combinations(range(n), r):
            key = frozenset(nodes[i] for i in subset)
            values[key] = game.value(key)

    phi = {}
    for i, name in enumerate(nodes):
        others = [j for j in range(n) if j != i]
        total = 0.0
        for r in range(n):
            weight = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
            for subset in itertools.combinations(others, r):
                s = frozenset(nodes[j] for j in subset)
                total += weight * (values[s | {name}] - values[s])
        phi[name] = total
    return {
        "shapley": {k: round(v, 6) for k, v in phi.items()},
        "full": round(values[frozenset(nodes)], 6),
        "empty": round(values[frozenset()], 6),
        "nodes": nodes,
        "coalitions": len(values),
        "calls": game.calls,
        "values": {"|".join(sorted(k)) or "(none)": round(v, 6) for k, v in values.items()},
    }


# ---------------------------------------------------------------------- surrogate path
def surrogate_attribution(game: DeficitGame, nodes: list[str] | None = None,
                          n_samples: int = 24, verify_top: int = 3,
                          seed: int = 0) -> dict:
    """Sample coalitions, fit a surrogate, then verify the nodes it ranks highest.

    The surrogate never decides alone: the top ``verify_top`` nodes are re-evaluated exactly,
    and the report says which numbers were predicted and which were paid for.
    """
    nodes = nodes or game.pipeline.names
    n = len(nodes)
    rng = np.random.default_rng(seed)
    samples: dict[frozenset, float] = {}
    full = frozenset(nodes)
    empty = frozenset()
    for key in (empty, full, frozenset([nodes[0]]) if n else empty):
        samples[key] = game.value(key)
    while len(samples) < min(n_samples, 2 ** n):
        r = int(rng.integers(1, max(n, 2)))
        subset = frozenset(nodes[i] for i in rng.choice(n, size=min(r, n), replace=False))
        samples[subset] = game.value(subset)

    keys = list(samples)
    X = np.array([[1.0 if name in k else 0.0 for name in nodes] for k in keys])
    y = np.array([samples[k] for k in keys])

    if _HAVE_SKLEARN and len(keys) >= 8:
        model = RandomForestRegressor(n_estimators=120, random_state=seed).fit(X, y)
        predict = lambda M: model.predict(M)  # noqa: E731
        kind = "random forest"
    else:
        # with too few samples to fit anything, fall back to a main-effects linear model
        coef, *_ = np.linalg.lstsq(np.column_stack([X, np.ones(len(X))]), y, rcond=None)
        predict = lambda M: np.column_stack([M, np.ones(len(M))]) @ coef  # noqa: E731
        kind = "main-effects linear"

    # rank nodes by the surrogate's leave-one-out style effect: full minus "all but i"
    effects = {}
    for i, name in enumerate(nodes):
        without = np.array([[0.0 if j == i else 1.0 for j in range(n)]])
        effects[name] = float(predict(np.ones((1, n)))[0] - predict(without)[0])

    verified = {}
    for name in sorted(effects, key=lambda k: -abs(effects[k]))[:verify_top]:
        without = frozenset(n for n in nodes if n != name)
        verified[name] = {"predicted_effect": round(effects[name], 6),
                         "measured_effect": round(game.value(full) - game.value(without), 6)}
    for rec in verified.values():
        rec["error"] = round(abs(rec["measured_effect"] - rec["predicted_effect"]), 6)

    return {
        "method": "surrogate attribution (%s)" % kind,
        "samples": len(samples),
        "coalitions_possible": 2 ** n,
        "predicted_effects": {k: round(v, 6) for k, v in effects.items()},
        "verified": verified,
        "calls": game.calls,
        "note": "effects are the surrogate's full-minus-without difference; the top nodes were "
                "re-measured, the rest are predictions",
    }


# ---------------------------------------------------------------------- counterfactuals
def counterfactuals(game: DeficitGame, nodes: list[str] | None = None) -> dict:
    """``do(node = correct)`` with everything else at its real (fully degraded) setting."""
    nodes = nodes or game.pipeline.names
    full = frozenset(nodes)
    base = game.value(full)
    out = {}
    for name in nodes:
        with_fixed = frozenset(n for n in nodes if n != name)
        after = game.value(with_fixed)
        out[name] = {
            "deficit_before": round(base, 6),
            "deficit_after": round(after, 6),
            "absolute_change": round(after - base, 6),
            "relative_change": round((after - base) / (base + 1e-12), 4),
        }
    # a node is worth repairing only if repairing it makes things better
    for name, rec in out.items():
        rec["verdict"] = ("repairing it helps" if rec["absolute_change"] < -1e-6
                          else "repairing it changes nothing" if abs(rec["absolute_change"]) <= 1e-6
                          else "repairing it makes the deficit worse")
    return {"full_deficit": round(base, 6), "per_node": out,
            "note": "a large Shapley share with a zero effect here is a cancellation, not a cause"}


# ---------------------------------------------------------------------- interactions
def interactions(game: DeficitGame, nodes: list[str] | None = None) -> dict:
    """Signed pairwise interaction indices; negative means the pair cancels."""
    nodes = nodes or game.pipeline.names
    single = {nm: game.value(frozenset([nm])) for nm in nodes}
    pair = {}
    for a, b in itertools.combinations(nodes, 2):
        pair[(a, b)] = game.value(frozenset([a, b]))
    base = game.value(frozenset())
    rows = []
    for (a, b), vab in pair.items():
        idx = vab - single[a] - single[b] + base
        rows.append({"pair": [a, b], "interaction": round(idx, 6),
                     "v_pair": round(vab, 6),
                     "v_a": round(single[a], 6), "v_b": round(single[b], 6),
                     "reading": "cancels" if idx < -1e-6 else
                                "reinforces" if idx > 1e-6 else "independent"})
    rows.sort(key=lambda r: r["interaction"])
    return {
        "pairs": rows,
        "cancelling": [r["pair"] for r in rows if r["interaction"] < -1e-6],
        "note": "I_ij = v(ij) - v(i) - v(j) + v(); mutual information cannot produce this sign, "
                "which is why the detector is an interaction index and not an MI estimate",
    }


# ---------------------------------------------------------------------- the whole report
def attribute(game: DeficitGame, exact_below: int = 6, n_samples: int = 24,
              seed: int = 0) -> dict:
    """Shapley (exact or surrogate), counterfactuals and interactions in one report."""
    nodes = game.pipeline.names
    if len(nodes) <= exact_below:
        shap = exact_shapley(game, nodes)
    else:
        shap = surrogate_attribution(game, nodes, n_samples=n_samples, seed=seed)
    cf = counterfactuals(game, nodes)
    inter = interactions(game, nodes)

    # the finding worth surfacing: a node that carries a big share and repairs to nothing
    misled = []
    if "shapley" in shap:
        for name, share in shap["shapley"].items():
            rec = cf["per_node"][name]
            if share > 0.15 * max(shap["full"], 1e-12) and abs(rec["absolute_change"]) <= 1e-6:
                misled.append({"node": name, "shapley": share,
                               "repair_effect": rec["absolute_change"]})
    return {
        "pipeline": game.pipeline.as_dict(),
        "ratio": game.ratio,
        "shapley": shap,
        "counterfactuals": cf,
        "interactions": inter,
        "attribution_tyranny": misled,
        "calls": game.calls,
    }
