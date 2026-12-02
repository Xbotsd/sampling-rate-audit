"""Feed-forward signal graph with explicit parents and mean joins on identical grids."""
from graphlib import CycleError, TopologicalSorter
from typing import Mapping

import numpy as np
from leakage_audit import REGISTRY
from .pipeline import Stage, make_resample


class SignalDAG:
    def __init__(self, stages, parents: Mapping, sink, band=20., feature='std'):
        self.nodes = {s.name: s for s in stages}
        self.parents = {n: tuple(p) for n, p in parents.items()}
        if len(self.nodes) != len(stages) or set(self.nodes) != set(parents) or sink not in parents:
            raise ValueError('expected unique stage names and one parent list per stage')
        if any(set(p) - self.nodes.keys() or len(p) != len(set(p)) for p in self.parents.values()):
            raise ValueError('unknown or duplicate parent')
        try:
            self.names = list(TopologicalSorter(self.parents).static_order())
        except CycleError as exc:
            raise ValueError('cycle in signal graph') from exc
        live = {sink}
        for n in reversed(self.names):
            if n in live:
                live.update(self.parents[n])
        if set(self.nodes) != live:
            raise ValueError('all nodes must feed the selected sink')
        self.sink, self.band, self.feature = sink, band, feature

    def feature_value(self, x, fs, target_fs, degraded=frozenset()):
        if set(degraded) - self.nodes.keys():
            raise ValueError('unknown intervention')
        out = {}
        for n in self.names:
            inputs = [out[p] for p in self.parents[n]] or [(x, fs)]
            y, rate = inputs[0]
            if any(a.shape != y.shape or f != rate for a, f in inputs):
                raise ValueError('unaligned join: independently align sampling rates and windows first')
            y = y.copy() if len(inputs) == 1 else np.mean([a for a, _ in inputs], axis=0)
            out[n] = self.nodes[n].apply(y, rate, target_fs, degraded=n in degraded)
        y, rate = out[self.sink]
        return float(REGISTRY[self.feature][0](y, rate))

    def as_dict(self):
        return {'parents': self.parents, 'nodes': self.names, 'sink': self.sink,
                'feature': self.feature, 'band': self.band, 'join': 'aligned arithmetic mean'}


def teaching_graph(band=20., gain_error=.5):
    """Teacher fixture: opposite gain errors cancel exactly at a two-channel mean."""
    if not 0 < gain_error < 1:
        raise ValueError('gain_error must be between 0 and 1')
    identity = lambda x, fs, target: (x, fs)
    def channel(name, factor):
        return Stage(name, 'gain', identity, lambda x, fs, target: (x * factor, fs))
    stages = [make_resample(band), channel('left', 1+gain_error), channel('right', 1-gain_error),
              Stage('mean', 'join', identity, identity)]
    return SignalDAG(stages, {'mean': ('left', 'right'), 'left': ('resample',),
                             'right': ('resample',), 'resample': ()}, 'mean', band)


class ProbeSession:
    """Student sandbox: one virtual coin per previously unseen coalition measurement."""
    def __init__(self, game, coins):
        if not isinstance(coins, int) or coins < 0:
            raise ValueError('nonnegative integer budget required')
        self.game, self.remaining, self.history = game, coins, {}

    def probe(self, nodes):
        key = frozenset(nodes)
        if key - set(self.game.pipeline.names):
            raise ValueError('unknown node')
        if key not in self.history:
            if not self.remaining:
                raise ValueError('no probe credits left')
            self.history[key] = self.game.value(key)
            self.remaining -= 1
        return self.history[key]
