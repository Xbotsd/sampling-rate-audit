"""Synthetic chain and fork/join sandbox. No physical output or device connection."""
import json
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sra_opt.pipeline import standard_pipeline, RecordSet
from sra_opt.attribution import DeficitGame, exact_shapley, interactions, counterfactuals
from sra_opt.profiles import get, apply
from sra_opt.deadlock import TopologicalGuard, DeadlockTriggered
from sra_opt.visualizer_v3 import signed_matrix, attribution_waterfall, write_bug_report
from sra_opt.topology import teaching_graph, ProbeSession

OUT = Path(__file__).resolve().parent / 'out'


def compliance(singles, tolerance):
    passed = [n for n, d in singles.items() if d <= tolerance]
    return {'tolerance': tolerance, 'passed': passed, 'count': len(passed), 'total': len(singles),
            'every_node_compliant': bool(singles) and len(passed) == len(singles)}


def main(out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records = RecordSet(n_records=4, seed=1)
    pipe = standard_pipeline('zcr_per_second')
    game = DeficitGame(pipe, records, ratio=2.5)
    nodes = pipe.names
    shap = exact_shapley(game)
    inter = interactions(game)
    matrix = np.full((len(nodes), len(nodes)), np.nan)
    for row in inter['pairs']:
        i,j = (nodes.index(n) for n in row['pair'])
        matrix[i,j] = matrix[j,i] = row['interaction']
    signed_matrix(str(out/'topology_heatmap.png'), nodes, nodes, matrix,
                  title='Pair interaction at the clean baseline', low_label='subadditive', high_label='superadditive')
    attribution_waterfall(str(out/'attribution_waterfall.png'), shap['shapley'], shap['empty'], shap['full'])
    singles = {n:game.value({n}) for n in nodes}
    guard = TopologicalGuard(root=str(out))
    guard.register_weights(shap['shapley'])
    checks = []
    for w in (dict(shap['shapley'], feature=0.), shap['shapley']):
        try:
            guard.check_commit(target='simulation', weights=w)
        except DeadlockTriggered as exc:
            checks.append(exc.exit_code)
    # Independent, aligned measurement branches with opposite gain errors.
    teacher = teaching_graph()
    lesson = DeficitGame(teacher, records, ratio=2.5)
    student = ProbeSession(lesson, 3)
    probes = {label:student.probe(label.split('+')) for label in ('left','right','left+right')}
    shell_results = {key:apply(get(key), DeficitGame(teacher, records, ratio=2.5),
                               **({'budget_units':16,'reserve_hidden':True} if key=='alpha' else {})) for key in
                     ('alpha','beta','super-gamma','regular-gamma')}
    stats = compliance(singles, 1e-6)
    report = {'pipeline':pipe.as_dict(), 'ratio':game.ratio, 'single_node':singles, 'all_nodes':shap['full'],
              'compliance':stats, 'every_node_compliant':stats['every_node_compliant'],
              'shapley':shap['shapley'], 'counterfactuals':counterfactuals(game), 'interactions':inter,
              'guard_refusal_codes':checks, 'physical_write':False,
              'lesson':{'graph':teacher.as_dict(),'paid_probes':probes,'coins_remaining':student.remaining},
              'profiles':shell_results}
    (out/'topology.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    write_bug_report(str(out/'.sra_bug_report'), report, 1, 'python examples/pipeline_demo.py',
                     {'feature':pipe.feature,'records':4,'ratio':2.5})
    print('Single-node passes: {count}/{total} at {tolerance};'.format(**stats), 'chain deficit:', shap['full'])
    print('Fork/join probes:', probes, '| refusal codes:', checks)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
