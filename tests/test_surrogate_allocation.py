"""Definition and cost regressions using analytic games with independent call accounting."""
import pytest

from sra_opt.attribution import attribute, exact_shapley, interactions, surrogate_attribution
from sra_opt.profiles import ALPHA, apply


class Game:
    ratio = 2.5

    def __init__(self, n, loss):
        self.names = [f'n{i}' for i in range(n)]
        self.pipeline = self
        self.loss = loss
        self.calls = 0

    def value(self, nodes):
        self.calls += 1
        return self.loss(nodes)

    def as_dict(self):
        return {'names': self.names}


def test_and_game_separates_share_from_repair():
    game = Game(2, lambda s: float(len(s) == 2))
    exact = exact_shapley(game)['shapley']
    out = surrogate_attribution(game, n_samples=4, permutations=1024)
    assert exact == {'n0': .5, 'n1': .5}
    assert sum(out['shapley'].values()) == pytest.approx(1)
    assert out['shapley'] == pytest.approx(exact, abs=.05)
    assert out['predicted_effects'] == {'n0': 1, 'n1': 1}


def test_large_game_budgeted_end_to_end():
    game = Game(32, lambda s: len(s) + 8*('n1' in s))
    result = apply(ALPHA, game, budget_units=20, reserve_hidden=True, permutations=4)
    sh = result['attribution']['shapley']
    assert sh['coalitions_possible'] == 2**32
    assert sh['budget']['total_used'] == game.calls <= 20
    assert sh['budget']['reserved'] == 3
    assert sh['budget']['reserve_used'] == 3
    assert len(sh['hidden_candidates']) == 10
    assert len(sh['verified']) == ALPHA.verify_top == 1
    assert set(sh['hidden_verified']).issubset(sh['hidden_candidates'])
    assert sum(sh['shapley'].values()) == pytest.approx(40)
    assert result['attribution']['interactions']['coverage'].startswith('not measured')


def test_subadditive_can_mean_saturation_not_cancellation():
    game = Game(2, lambda s: min(1, len(s)))
    row = interactions(game)['pairs'][0]
    assert row['interaction'] == -1
    assert row['reading'] == 'subadditive'


def test_exact_refuses_before_measurement_when_budget_short():
    game = Game(3, len)
    with pytest.raises(ValueError, match='budget'):
        attribute(game, budget_units=7)
    assert game.calls == 0
