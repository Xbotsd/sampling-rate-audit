"""The four shells of V4, as presets rather than four codebases.

The design asks for four audiences with different defaults: an embedded engineer who needs a
cheap local answer, a theorist who wants the full counterfactual and will not accept a
surrogate, a teacher who wants a deliberately misleading DAG to hand to students, and a
beginner who needs the puzzle to be solvable without understanding the statistics first.

Four forks of the same kernel would drift apart within a release. Four presets cannot: they
share one implementation and differ only in the knobs below, which also means a bug fixed once
is fixed in all four. The one place they genuinely differ is the guard: the theorist's shell
refuses to run on a surrogate at all, and the beginner's shell refuses to record a liability
waiver.

Naming follows the design's matrix: Alpha, Beta, Super-Gamma, Regular-Gamma.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    """One shell: defaults plus the guard policy that shell is allowed to use."""

    key: str
    label: str
    audience: str
    exact_below: int          # node count under which Shapley is computed exactly
    n_samples: int            # coalitions sampled when the surrogate is used
    verify_top: int           # surrogate-ranked nodes re-measured exactly
    allow_surrogate: bool
    allow_liability_waiver: bool
    default_ratio: float
    reports: tuple[str, ...]

    def as_dict(self) -> dict:
        return {"key": self.key, "label": self.label, "audience": self.audience,
                "exact_below": self.exact_below, "n_samples": self.n_samples,
                "verify_top": self.verify_top, "allow_surrogate": self.allow_surrogate,
                "allow_liability_waiver": self.allow_liability_waiver,
                "default_ratio": self.default_ratio, "reports": list(self.reports)}


ALPHA = Profile(
    key="alpha", label="Alpha", audience="hardware and embedded engineers",
    exact_below=3, n_samples=10, verify_top=1, allow_surrogate=True,
    allow_liability_waiver=True, default_ratio=2.5,
    reports=("topology_heatmap",),
)

BETA = Profile(
    key="beta", label="Beta", audience="research and theory",
    exact_below=12, n_samples=0, verify_top=0, allow_surrogate=False,
    allow_liability_waiver=False, default_ratio=2.5,
    reports=("topology_heatmap", "attribution_waterfall", "bug_report"),
)

SUPER_GAMMA = Profile(
    key="super-gamma", label="Super-Gamma", audience="teachers and administrators",
    exact_below=12, n_samples=0, verify_top=0, allow_surrogate=False,
    allow_liability_waiver=False, default_ratio=2.5,
    reports=("topology_heatmap", "attribution_waterfall", "trap_dag"),
)

REGULAR_GAMMA = Profile(
    key="regular-gamma", label="Regular-Gamma", audience="students and newcomers",
    exact_below=6, n_samples=16, verify_top=2, allow_surrogate=True,
    allow_liability_waiver=False, default_ratio=2.5,
    reports=("topology_heatmap", "hint"),
)

PROFILES = {p.key: p for p in (ALPHA, BETA, SUPER_GAMMA, REGULAR_GAMMA)}


def get(key: str) -> Profile:
    try:
        return PROFILES[key]
    except KeyError:
        raise KeyError("unknown profile %r; choose from %s"
                       % (key, sorted(PROFILES))) from None


def apply(profile: Profile, game, **kwargs) -> dict:
    """Run attribution under a profile's policy, refusing what that shell may not do."""
    from .attribution import attribute

    options = dict(kwargs)
    if set(options) - {'seed', 'permutations', 'reserve_hidden', 'budget_units'}:
        raise TypeError('unsupported attribution option')

    n = len(game.pipeline.names)
    if n <= profile.exact_below:
        return {"mode": "exact", "attribution": attribute(game, exact_below=profile.exact_below, **options)}
    if not profile.allow_surrogate:
        raise RuntimeError(
            "the %s shell refuses to attribute %d nodes on a surrogate: %d coalitions is "
            "%d runs, and a predicted share is not an attribution"
            % (profile.label, n, 2 ** n, n))
    return {"mode": "surrogate",
            "attribution": attribute(game, exact_below=profile.exact_below,
                                     n_samples=profile.n_samples, verify_top=profile.verify_top,
                                     **options)}
