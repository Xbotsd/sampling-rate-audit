import numpy as np
import pytest
from sra_opt.pipeline import Stage, RecordSet
from sra_opt.topology import teaching_graph, SignalDAG, ProbeSession
from sra_opt.attribution import DeficitGame, exact_shapley


def test_fork_join_has_measured_compensation():
    graph = teaching_graph(band=5.)
    game = DeficitGame(graph, RecordSet(n_records=2, duration=2., band=5., content_hz=15., fs_ref=100.), 4.)
    session = ProbeSession(game, 3)
    for node in ('left','right'):
        assert session.probe([node]) == pytest.approx(.25)
    assert session.probe(['left','right']) < 1e-10
    assert session.probe(['right','left']) < 1e-10
    with pytest.raises(ValueError, match='credits'):
        session.probe(['mean'])
    # Repairing both gains cancels their error; a degraded upstream sampler need not cancel.
    assert sum(exact_shapley(game)['shapley'].values()) == pytest.approx(game.value(graph.names), abs=3e-6)


def test_cycle_and_misaligned_join_rejected():
    ident = lambda x,fs,t: (x,fs)
    a,b = [Stage(n,'stage',ident,ident) for n in ('a','b')]
    with pytest.raises(ValueError, match='cycle'):
        SignalDAG([a,b], {'a':['b'],'b':['a']}, 'b')
    c = Stage('c','short',lambda x,fs,t:(x[:-1],fs),ident)
    g = SignalDAG([a,b,c], {'a':[], 'c':[], 'b':['a','c']}, 'b')
    with pytest.raises(ValueError, match='unaligned'):
        g.feature_value(np.arange(8.), 10., 8.)
