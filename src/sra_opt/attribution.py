"""Coalitional allocation, conditional repair, and interaction on an explicit loss scale."""
from __future__ import annotations

import itertools
import math
import random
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
            "note": "repair effects are conditional on all other nodes being degraded; they are not Shapley allocations"}


# ---------------------------------------------------------------------- interactions
def interactions(game: DeficitGame, nodes: list[str] | None = None) -> dict:
    """Deviation from additivity with all other nodes correct, on this loss scale."""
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
                     "reading": "subadditive" if idx < -1e-6 else
                                "superadditive" if idx > 1e-6 else "additive-within-tolerance"})
    rows.sort(key=lambda r: r["interaction"])
    return {
        "pairs": rows,
        "subadditive_pairs": [r["pair"] for r in rows if r["reading"] == "subadditive"],
        "cancelling": [r["pair"] for r in rows if r["reading"] == "subadditive"],
        "note": "I_ij is relative to an all-correct background. Negative means subadditive loss, "
                "not opposing signed errors, malicious intent or mutual information. cancelling is a legacy alias.",
    }



def _count(x, name, minimum=0):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(x)


def _sample_masks(n, count, seed):
    """Floyd sampling: exactly count distinct masks; no exponential enumeration or retry loop."""
    full = (1 << n) - 1
    rng = random.Random(seed)
    sampled = set()
    for j in range(full - 1 - (count - 2), full - 1):
        k = rng.randrange(j + 1)
        sampled.add(j if k in sampled else k)
    return [0, full] + [i + 1 for i in sorted(sampled)]


def surrogate_attribution(game: DeficitGame, nodes=None, n_samples=24, verify_top=3,
                          seed=0, *, permutations=64, budget_units=None, reserve_hidden=False):
    """Permutation Shapley on a fitted coalition game; targeted measurements verify *repair*.

    A budget unit is one distinct requested coalition, not a record, CPU second or a
    held-out accuracy estimate. DeficitGame may additionally evaluate the common reference.
    An optional floor(15% of budget) goes exclusively to low-|share| nodes. Empirical
    verification can reuse training coalitions and is labelled accordingly.
    """
    nodes = list(game.pipeline.names if nodes is None else nodes)
    n = len(nodes)
    if not n or len(set(nodes)) != n or not set(nodes).issubset(game.pipeline.names):
        raise ValueError('expected unique known nodes and a nonempty game')
    n_samples = _count(n_samples, 'n_samples', 2)
    permutations = _count(permutations, 'permutations', 1)
    verify_top = min(n, _count(verify_top, 'verify_top'))
    total = (_count(budget_units, 'budget_units', 2) if budget_units is not None
             else n_samples + verify_top)
    reserve = (15 * total // 100) if reserve_hidden else 0
    main = total - reserve
    # Preserve room for requested targeted checks before choosing the pilot size.
    n_fit = min(1 << n, n_samples, max(2, main - verify_top))
    masks = _sample_masks(n, n_fit, seed)
    full = masks[1]
    bits = [1 << i for i in range(n)]
    def row(mask):
        return [int(bool(mask & b)) for b in bits]
    def measure(mask):
        v = float(game.value(frozenset(nm for b, nm in zip(bits, nodes) if mask & b)))
        if not np.isfinite(v):
            raise ValueError('nonfinite coalition loss')
        return v
    start = game.calls
    obs = {m: measure(m) for m in masks}
    X = np.asarray([row(m) for m in masks], dtype=float)
    y = np.array(list(obs.values()))
    if _HAVE_SKLEARN and n_fit >= 8:
        model = RandomForestRegressor(n_estimators=64, random_state=seed).fit(X, y)
        predict = model.predict
        kind = 'random forest'
    else:
        coef, *_ = np.linalg.lstsq(np.column_stack([X, np.ones(n_fit)]), y, rcond=None)
        def predict(x):
            return x @ coef[:-1] + coef[-1]
        kind = 'linear'
    # Observed coalitions override model predictions (in particular both endpoints).
    # One permutation costs n+1 proxy lookups; never form the full coalition powerset.
    def estimate(path):
        vals = np.empty(len(path))
        unknown = []
        for j, m in enumerate(path):
            if m in obs:
                vals[j] = obs[m]
            else:
                unknown.append(j)
        for offset in range(0, len(unknown), 128):
            batch = unknown[offset:offset + 128]
            vals[batch] = predict(np.asarray([row(path[j]) for j in batch], dtype=float))
        return vals
    rng = np.random.default_rng(seed)
    phi = np.zeros(n)
    for _ in range(permutations):
        order = rng.permutation(n)
        path = [0]
        for i in order:
            path.append(path[-1] | bits[i])
        phi[order] += np.diff(estimate(path))
    phi /= permutations
    without = [full ^ b for b in bits]
    repairs = obs[full] - estimate(without)
    ranking = sorted(range(n), key=lambda i: (-abs(phi[i]), i))
    hidden = sorted(range(n), key=lambda i: (abs(phi[i]), i))[:(3*n+9)//10]
    measured = dict(obs)
    def audit(indices, allowance, skip=()):
        checked = {}
        spent = 0
        for i in indices:
            key = without[i]
            if nodes[i] in skip:
                continue
            if key not in measured:
                if spent >= allowance:
                    continue
                measured[key] = measure(key)
                spent += 1
            effect = obs[full] - measured[key]
            checked[nodes[i]] = {'predicted_effect': float(repairs[i]), 'measured_effect': effect,
                                 'error': abs(float(repairs[i])-effect), 'used_in_fit': key in obs}
        return checked, spent
    verified, extra = audit(ranking[:verify_top], main - n_fit)
    hidden_checks, hidden_spent = audit(hidden, reserve, verified) if reserve else ({}, 0)
    return {'method': f'permutation Shapley on measured/predicted game ({kind})',
            'nodes': nodes, 'full': obs[full], 'empty': obs[0], 'samples': n_fit,
            'coalitions_possible': full+1, 'permutations': permutations,
            'shapley': dict(zip(nodes, map(float, phi))),
            'predicted_effects': dict(zip(nodes, map(float, repairs))),
            'verified': verified, 'hidden_candidates': [nodes[i] for i in hidden],
            'hidden_verified': hidden_checks, 'calls': game.calls, 'calls_delta': game.calls-start,
            'budget': {'units': 'distinct requested coalitions (reference excluded)',
                       'total': total, 'main_used': n_fit+extra, 'reserved': reserve,
                       'reserve_used': hidden_spent, 'total_used': len(measured)},
            'note': 'shapley averages marginal increments of the surrogate game over random orders; '
                    'verified and predicted_effects describe full-minus-without repair, not Shapley accuracy.'}


def attribute(game: DeficitGame, exact_below: int = 6, n_samples: int = 24,
              seed: int = 0, *, verify_top: int = 3, permutations: int = 64,
              budget_units=None, reserve_hidden=False) -> dict:
    """Exact small-game audit; bounded surrogate diagnostics for larger games."""
    nodes = game.pipeline.names
    n = len(nodes)
    if n <= exact_below:
        if budget_units is not None and _count(budget_units, 'budget_units') < (1 << n):
            raise ValueError('budget insufficient for exact attribution')
        shap = exact_shapley(game, nodes)
        cf = counterfactuals(game, nodes)
        inter = interactions(game, nodes)
    else:
        shap = surrogate_attribution(game, nodes, n_samples, verify_top, seed,
                                     permutations=permutations, budget_units=budget_units,
                                     reserve_hidden=reserve_hidden)
        checks = {**shap['verified'], **shap['hidden_verified']}
        cf = {'full_deficit': shap['full'], 'coverage': 'verified nodes only', 'per_node': {
            nm: {'absolute_change': -r['measured_effect'], 'deficit_before': shap['full'],
                 'deficit_after': shap['full']-r['measured_effect']} for nm, r in checks.items()}}
        inter = {'pairs': [], 'cancelling': [], 'subadditive_pairs': [],
                 'coverage': 'not measured on budgeted surrogate path'}
    misled = [{'node': nm, 'shapley': shap['shapley'][nm], 'repair_effect': rec['absolute_change']}
              for nm, rec in cf['per_node'].items()
              if shap['shapley'][nm] > 0.15*max(shap['full'], 1e-12)
              and abs(rec['absolute_change']) <= 1e-6]
    return {'pipeline': game.pipeline.as_dict(), 'ratio': game.ratio, 'shapley': shap,
            'counterfactuals': cf, 'interactions': inter, 'attribution_tyranny': misled,
            'calls': game.calls}
