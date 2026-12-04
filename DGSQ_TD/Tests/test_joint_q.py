import json
from pathlib import Path
import numpy as np
from Tests import generate
from Code.Method.dgsq import DGSQTD, QPolicy

C = json.loads((Path(__file__).resolve().parents[1]/'configs/default.json').read_text())

def test_binary_policy_probabilities():
    p = QPolicy(C, np.random.default_rng(1))
    states = [(0,1,0,0), (1,1,0,0), (2,1,0,0)]
    for s in states:
        _, probs = p.action(s)
        np.testing.assert_allclose(probs, [.5, .5])
    p.q[states[1]] = [1., 2.]
    _, probs = p.action(states[1])
    expected = np.exp(np.array([1., 2.]) / C['tau'])
    np.testing.assert_allclose(probs, expected / expected.sum())
    for s in (states[0], states[2]):
        np.testing.assert_allclose(p.action(s)[1], [.5, .5])
    p.q[states[1]] += 10000.
    np.testing.assert_allclose(p.action(states[1])[1], probs)


def test_real_actions_successors_replay():
    c = dict(C, tasks=100, recruit_count=4)
    d = generate(np.linspace(5,25,100), 8, .2, 17)
    s,f,e,g,q = DGSQTD(c,3.5,17).run(d, dynamic=False, enforce_money=True)
    records = e.attrs['decisions']
    by_id = {r['decision_id']:r for r in records}
    assert s['GSQ'] == sum(r['action'] for r in records)
    assert {(r['regular_task'],r['user']) for r in records if r['action']} == set(zip(g.task,g.user))
    assert s['q_pending'] <= 8
    for m in {r['regular_task'] for r in records}:
        group=[r for r in records if r['regular_task']==m]
        assert len({r['user'] for r in group}) == len(group)
        for r in group:
            np.testing.assert_allclose(r['no_issue_probability'] + r['issue_probability'], 1)
            np.testing.assert_allclose(r['issue_probability'],
                                       1 / (1 + np.exp(-r['q_advantage'] / c['tau'])))
    replay=np.zeros_like(q)
    for r in sorted((r for r in records if r['updated']),key=lambda r:r['next_decision_id']):
        nxt=by_id[r['next_decision_id']]
        assert nxt['user']==r['user'] and nxt['regular_task']>r['regular_task']
        assert nxt['state']==r['next_state']
        key=r['state']+(r['action'],)
        np.testing.assert_allclose(replay[key],r['q_before'])
        np.testing.assert_allclose(replay[nxt['state']].max(),r['bootstrap_q'])
        replay[key]+=c['alpha']*(r['reward']+c['gamma']*replay[nxt['state']].max()-replay[key])
    np.testing.assert_allclose(q,replay)
    assert np.max(np.abs(q))<=40


def test_equal_prior_independent_of_candidate_count():
    p = QPolicy(C, np.random.default_rng(17))
    for n in (1, 10, 100):
        for _ in range(n):
            _, probs = p.action((0,1,0,0))
            np.testing.assert_allclose(probs, [.5, .5])


def test_only_one_gsq_between_regular_tasks():
    from unittest.mock import patch
    c = dict(C, tasks=8, recruit_count=4)
    d = generate(np.linspace(5, 25, 8), 4, .2, 17)
    with patch.object(QPolicy, 'action', return_value=(1, np.array([0., 1.]))):
        s, f, e, g, q = DGSQTD(c, 3.5, 17).run(d, dynamic=False)
    first = g[g.task == 1]
    assert len(first) == 1
    np.testing.assert_array_equal(g.slot, [2, 4, 6, 8])
    assert (g.system_interval >= 1).all()
    assert s['GSQ'] == 4
    assert not g.duplicated(['task', 'user']).any()
    np.testing.assert_array_equal(np.sort(np.r_[f.slot, g.slot]), np.arange(1, 9))
    assert s['GSQ'] == sum(r['action'] for r in e.attrs['decisions'])
