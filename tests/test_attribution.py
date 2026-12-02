"""Tests for the V4 attribution layer: pipeline graph, Shapley, counterfactuals, guards."""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from sra_opt.attribution import (DeficitGame, counterfactuals, exact_shapley,  # noqa: E402
                                 interactions, surrogate_attribution)
from sra_opt.deadlock import (DeadlockTriggered, LIABILITY_PHRASE,  # noqa: E402
                              TopologicalGuard)
from sra_opt.pipeline import RecordSet, standard_pipeline  # noqa: E402
from sra_opt import profiles  # noqa: E402

FEATURE = "zcr_per_second"


@pytest.fixture(scope="module")
def rig():
    records = RecordSet(n_records=3, seed=1)
    pipeline = standard_pipeline(FEATURE, band=20.0, seconds=10.0)
    return records, pipeline


@pytest.fixture(scope="module")
def game(rig):
    records, pipeline = rig
    return DeficitGame(pipeline, records, ratio=2.5)


# ---------------------------------------------------------------------- pipeline
def test_pipeline_has_the_four_stages(rig):
    _, pipeline = rig
    assert pipeline.names == ["anti_alias", "resample", "segment", "feature"]


def test_correct_pipeline_is_the_reference(game):
    assert game.value(frozenset()) == 0.0


def test_degrading_the_pipeline_changes_the_value(game):
    full = frozenset(game.pipeline.names)
    assert game.value(full) > 0.0


def test_reference_is_the_correct_pipeline_at_the_same_grid(game):
    """The reference must not be a finer grid, or every node effect hides under the grid."""
    ref = game.reference()
    again = np.array([game.pipeline.feature_value(x, game.records.fs_ref, game.target_fs,
                                                  frozenset())
                      for x in game.records.signals])
    assert np.allclose(ref, again)


def test_value_is_cached_and_counted(game):
    key = frozenset(["segment"])
    game.value(key)
    before = game.calls
    game.value(key)
    assert game.calls == before


# ---------------------------------------------------------------------- Shapley
def test_efficiency_holds(game):
    """The Shapley shares must sum to the full coalition's value."""
    shap = exact_shapley(game)
    total = sum(shap["shapley"].values())
    assert total == pytest.approx(shap["full"], abs=2e-6)


def test_shapley_covers_every_coalition(game):
    shap = exact_shapley(game)
    n = len(game.pipeline.names)
    assert shap["coalitions"] == 2 ** n


def test_shapley_refuses_an_exponential_node_count(game):
    with pytest.raises(ValueError, match="surrogate_attribution"):
        exact_shapley(game, nodes=game.pipeline.names + [f"pad{i}" for i in range(10)])


def test_surrogate_verifies_its_top_nodes(game):
    out = surrogate_attribution(game, n_samples=12, verify_top=2, seed=3)
    assert out["samples"] < out["coalitions_possible"]
    assert len(out["verified"]) == 2
    for rec in out["verified"].values():
        assert "measured_effect" in rec and "predicted_effect" in rec
        assert rec["error"] >= 0.0


# ---------------------------------------------------------------------- interactions
def test_a_known_pair_cancels(game):
    """segment and feature oppose each other, so their interaction must be negative."""
    out = interactions(game)
    pairs = {tuple(r["pair"]): r for r in out["pairs"]}
    assert pairs[("segment", "feature")]["interaction"] < 0
    assert pairs[("segment", "feature")]["reading"] == "subadditive"


def test_a_known_pair_reinforces(game):
    """Bypassing the filter and decimating are harmless alone and worse together."""
    out = interactions(game)
    pairs = {tuple(r["pair"]): r for r in out["pairs"]}
    assert pairs[("anti_alias", "resample")]["interaction"] > 0
    assert pairs[("anti_alias", "resample")]["reading"] == "superadditive"


def test_interaction_formula_matches_its_definition(game):
    out = interactions(game)
    row = out["pairs"][0]
    a, b = row["pair"]
    expected = (game.value(frozenset([a, b])) - game.value(frozenset([a]))
                - game.value(frozenset([b])) + game.value(frozenset()))
    assert row["interaction"] == pytest.approx(round(expected, 6), abs=1e-6)


def test_the_note_says_why_mi_is_not_used(game):
    assert "mutual information" in interactions(game)["note"]


# ---------------------------------------------------------------------- counterfactuals
def test_counterfactual_covers_every_node(game):
    cf = counterfactuals(game)
    assert set(cf["per_node"]) == set(game.pipeline.names)
    for rec in cf["per_node"].values():
        assert rec["verdict"] in ("repairing it helps", "repairing it changes nothing",
                                  "repairing it makes the deficit worse")


def test_repairing_the_metadata_bug_helps(game):
    cf = counterfactuals(game)
    assert cf["per_node"]["feature"]["absolute_change"] < 0


# ---------------------------------------------------------------------- the guard
def test_commit_gate_catches_edited_weights(tmp_path, game):
    guard = TopologicalGuard(root=str(tmp_path), waiver_enabled=True)
    shap = exact_shapley(game)["shapley"]
    original = dict(shap)
    guard.register_weights(shap)
    with pytest.raises(DeadlockTriggered, match="weights changed") as exc:
        guard.check_commit(target="pipeline.bin", weights=dict(shap, feature=0.0),
                           allow_waiver=True, waiver_phrase=LIABILITY_PHRASE)
    assert exc.value.exit_code == 3
    assert guard.frozen and not guard.weights_digest and not guard._weights
    assert shap == original  # caller's data is never erased
    with pytest.raises(DeadlockTriggered, match="frozen"):
        guard.register_weights(shap)
    with pytest.raises(DeadlockTriggered, match="frozen"):
        guard.check_commit(target="pipeline.bin", weights=shap,
                           allow_waiver=True, waiver_phrase=LIABILITY_PHRASE)


def test_unregistered_commit_refused_even_with_waiver(tmp_path):
    guard = TopologicalGuard(root=str(tmp_path), waiver_enabled=True)
    with pytest.raises(DeadlockTriggered, match="no registered"):
        guard.check_commit(target="x", weights={}, allow_waiver=True, waiver_phrase=LIABILITY_PHRASE)
    assert guard.frozen


def test_reregistration_cannot_replace_snapshot(tmp_path):
    guard = TopologicalGuard(root=str(tmp_path))
    guard.register_weights({"A": -1})
    with pytest.raises(DeadlockTriggered, match="already registered"):
        guard.register_weights({"A": 42})
    assert guard.frozen


@pytest.mark.parametrize("enabled,requested,phrase", [
    (False, True, LIABILITY_PHRASE), (True, False, LIABILITY_PHRASE),
    (True, True, " " + LIABILITY_PHRASE), (True, True, "yes"),
])
def test_waiver_policy_and_exact_phrase(tmp_path, enabled, requested, phrase):
    guard = TopologicalGuard(root=str(tmp_path), waiver_enabled=enabled)
    guard.register_weights({"A": 1})
    with pytest.raises(DeadlockTriggered, match="not authorized"):
        guard.check_commit(target="x", weights={"A": 1}, allow_waiver=requested, waiver_phrase=phrase)
    assert guard.frozen


def test_waiver_only_authorizes_one_preflight(tmp_path):
    target = tmp_path / "pipeline.bin"
    guard = TopologicalGuard(root=str(tmp_path), waiver_enabled=True)
    guard.register_weights({"A": -1.0})
    out = guard.check_commit(target=str(target), weights={"A": -1.0},
                             allow_waiver=True, waiver_phrase=LIABILITY_PHRASE)
    assert out["authorized"] and out["waived"] and not out["committed"]
    assert not target.exists()
    with pytest.raises(DeadlockTriggered):
        guard.check_commit(target=str(target), weights={"A": -1.0})


def test_the_trace_records_the_tamper(tmp_path, game):
    import json

    guard = TopologicalGuard(root=str(tmp_path))
    shap = exact_shapley(game)["shapley"]
    guard.register_weights(shap)
    with pytest.raises(DeadlockTriggered):
        guard.check_commit(target="pipeline.bin", weights=dict(shap, feature=0.0))
    lines = (tmp_path / ".sra_deadlock").read_text(encoding="utf-8").strip().splitlines()
    body = json.loads(lines[-1])
    assert body["event"] == "deadlock"
    assert body["detail"]["phase"] == "tamper"


# ---------------------------------------------------------------------- profiles
def test_four_profiles_exist():
    assert set(profiles.PROFILES) == {"alpha", "beta", "super-gamma", "regular-gamma"}


def test_beta_refuses_a_surrogate(rig):
    _, pipeline = rig
    beta = profiles.get("beta")
    assert beta.allow_surrogate is False
    assert beta.exact_below >= 4


def test_alpha_accepts_a_surrogate():
    assert profiles.get("alpha").allow_surrogate is True


def test_unknown_profile_raises():
    with pytest.raises(KeyError):
        profiles.get("gamma")


def test_profile_apply_uses_exact_when_it_can(rig, game):
    out = profiles.apply(profiles.get("beta"), game)
    assert out["mode"] == "exact"
    assert "shapley" in out["attribution"]["shapley"]


def test_profile_apply_refuses_when_it_must(rig):
    """A ten-node pipeline under the Beta shell must refuse rather than predict."""
    records, _ = rig
    from sra_opt.pipeline import Pipeline, make_anti_alias

    stages = [make_anti_alias(20.0) for _ in range(profiles.get("beta").exact_below + 2)]
    wide = Pipeline(stages, band=20.0, feature=FEATURE)
    wide.stages = [type(s)(f"{s.name}_{i}", s.kind, s.correct, s.degraded, s.note)
                   for i, s in enumerate(stages)]
    g = DeficitGame(wide, records, ratio=2.5)
    with pytest.raises(RuntimeError, match="refuses"):
        profiles.apply(profiles.get("beta"), g)
