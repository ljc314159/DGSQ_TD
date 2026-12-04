"""Regression tests for publication accounting and actual Q transitions."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from Tests import generate
from Code.Method.dgsq import QPolicy
from Tests import run_protocol

C=json.loads((Path(__file__).resolve().parents[1]/'configs'/'default.json').read_text())

class Scheduler(unittest.TestCase):
    def fixture(self, users=10, tasks=500):
        c=dict(C,tasks=tasks)
        d=generate(np.linspace(5,25,tasks),users,.2,17)
        return d,c

    def test_fixed_frequency_independent_of_users(self):
        for n in (1,4,10,20):
            d,c=self.fixture(n)
            for method,gap,expected in [('Fixed Low',9,50),('Fixed High',2,166)]:
                s,f,e,g,q=run_protocol(d,c,3.5,17,method,dynamic=False)
                self.assertEqual(s['GSQ'],expected)
                self.assertEqual(s['regular_tasks'],500-expected)
                self.assertEqual(s['total_tasks'],500)
                np.testing.assert_array_equal(g.system_interval, gap)
                np.testing.assert_array_equal(g.slot, np.arange(gap+1,501,gap+1))
                self.assertEqual(s['initial_GSQ'],n)
                self.assertEqual(s['GSQ_user_assignments'],expected)
                self.assertEqual(s['regular_user_reports'],min(n,c['recruit_count'])*(500-expected))
                self.assertEqual(len(e[e.gsq==1]),expected)
                self.assertEqual(len(e[e.gsq==0]),min(n,c['recruit_count'])*(500-expected))
                np.testing.assert_array_equal(np.sort(np.r_[f.slot,g.slot]),np.arange(1,501))
                self.assertTrue((e.groupby('slot').gsq.nunique()==1).all())

    def test_random_is_publication_level(self):
        # Reconstruct the independent schedule RNG. With 20 users, the fixed
        # seed has no exhaustion of the one-report-per-user gold pool.
        d,c=self.fixture(20)
        s,f,e,g,q=run_protocol(d,c,3.5,17,'Random',dynamic=False)
        expected=np.flatnonzero(np.random.default_rng(np.random.SeedSequence([17,26])).random(499)<c['random_probability'])+2
        np.testing.assert_array_equal(g.slot,expected)
        self.assertEqual(s['GSQ'],len(expected))
        self.assertEqual(s['total_tasks'],500)
        self.assertEqual(f.slot.iloc[0],1)
        self.assertFalse(g.duplicated(['task','user']).any())
        self.assertTrue((g.system_interval==0).any(), 'Random permits consecutive GSQs')

    def test_both_q_actions_use_real_successors(self):
        d,c=self.fixture(4,100)
        counter=iter([0,1]*1000)
        def alternate(self, state):
            chosen = next(counter)
            probs = np.zeros(2)
            probs[chosen] = 1.
            return chosen, probs
        with patch.object(QPolicy,'action',alternate):
            s,f,e,g,q=run_protocol(d,c,3.5,17,dynamic=False)
        records=e.attrs['decisions']; by_id={r['decision_id']:r for r in records}
        self.assertEqual(s['q_decisions'],len(records))
        self.assertEqual(s['q_updates']+s['q_pending'],len(records))
        self.assertLessEqual(s['q_pending'],4)
        self.assertEqual(s['GSQ'],sum(r['action'] for r in records))
        self.assertTrue(all(r['interval']>=1 for r in records))
        self.assertEqual({r['action'] for r in records if r['updated']},{0,1})
        # Replay the updates in their actual chronological order, checking every
        # successor state and Eq. (13), and reproduce the complete final Q table.
        replay=np.zeros_like(q)
        updates=sorted((r for r in records if r['updated']),key=lambda r:r['next_decision_id'])
        for r in updates:
            nxt=by_id[r['next_decision_id']]
            self.assertEqual(r['user'],nxt['user'])
            self.assertEqual(r['next_state'],nxt['state'])
            self.assertGreater(nxt['regular_task'],r['regular_task'])
            same_user=[a for a in records if a['user']==r['user'] and a['decision_id']>r['decision_id']]
            self.assertEqual(nxt['decision_id'],same_user[0]['decision_id'])
            completed=len(e[(e.gsq==0)&(e.user==r['user'])&
                            (e.task>r['regular_task'])&(e.task<=nxt['regular_task'])])
            self.assertEqual(nxt['interval'],completed+(0 if r['action'] else r['interval']))
            key=r['state']+(r['action'],)
            self.assertAlmostEqual(r['q_before'],replay[key])
            self.assertAlmostEqual(r['bootstrap_q'],replay[nxt['state']].max())
            replay[key]+=(c['alpha']*(r['reward']+c['gamma']*replay[nxt['state']].max()-replay[key]))
            self.assertAlmostEqual(r['q_after'],replay[key])
        np.testing.assert_allclose(q,replay)
        self.assertTrue(any(r['action']==1 and r['bootstrap_q']>0 for r in updates))
        self.assertTrue(all(r['next_state'] is None for r in records if not r['updated']))
        self.assertTrue(np.max(abs(q))<=40)

    def test_dgsq_no_consecutive_gsq_and_one_candidate(self):
        d,c=self.fixture(10,100)
        # Even when the policy always issues, a regular task must intervene.
        with patch.object(QPolicy,'action',return_value=(1,np.array([0.,1.]))):
            s,f,e,g,q=run_protocol(d,c,3.5,17,dynamic=False)
        self.assertEqual(s['GSQ'],50)
        self.assertEqual(s['regular_tasks'],50)
        np.testing.assert_array_equal(g.slot,np.arange(2,101,2))
        self.assertTrue((g.system_interval>=1).all())
        records=e.attrs['decisions']
        self.assertEqual(len(records),50)
        self.assertEqual(len({r['publication_slot'] for r in records}),len(records))
        self.assertTrue(all(r['action']==1 for r in records))
        # Even when the policy never issues, only one candidate is sampled.
        with patch.object(QPolicy,'action',return_value=(0,np.array([1.,0.]))):
            s,f,e,g,q=run_protocol(d,c,3.5,17,dynamic=False)
        self.assertEqual(s['GSQ'],0)
        self.assertEqual(s['q_decisions'],99)
        records=e.attrs['decisions']
        self.assertEqual(len({r['publication_slot'] for r in records}),99)

    def test_horizons_and_caps(self):
        d,c=self.fixture(5,50)
        for method in ('DGSQ-TD','Fixed Low','Fixed High','Random','None'):
            s,f,e,g,q=run_protocol(d,c,3.5,17,method,dynamic=False,budget=3,total_slots=False)
            self.assertEqual(len(f),50)
            self.assertEqual(s['total_tasks'],50+s['GSQ'])
            self.assertLessEqual(s['GSQ'],3)
            self.assertEqual(f.slot.iloc[-1],s['total_tasks'])
            s,f,e,g,q=run_protocol(d,c,3.5,17,method,dynamic=False,budget=0)
            self.assertEqual(s['GSQ'],0)
            self.assertEqual(s['q_decisions'],0)
            self.assertEqual(s['regular_tasks'],50)
        c=dict(c,tasks=1)
        s,f,e,g,q=run_protocol(d,c,3.5,17,dynamic=False)
        self.assertEqual(s['total_tasks'],1)
        self.assertEqual(s['q_decisions'],0)

    def test_money_guard_before_action(self):
        d,c=self.fixture(10,50)
        with patch.object(QPolicy,'action',side_effect=AssertionError('No affordable candidate')):
            s,f,e,g,q=run_protocol(d,dict(c,eta=0.),3.5,17,dynamic=False,enforce_money=True)
        self.assertEqual(s['GSQ'],0)
        self.assertEqual(s['q_decisions'],0)
        self.assertEqual(s['money_balance'],0)
        for method in ('DGSQ-TD','Fixed High','Random'):
            s,f,e,g,q=run_protocol(d,c,3.5,17,method,dynamic=False,enforce_money=True)
            ledger=0.
            for slot,events in e.groupby('slot',sort=True):
                ledger+=c['eta']*c['task_reward'] if events.gsq.iloc[0]==0 else -events.payment.sum()
                self.assertGreaterEqual(ledger,-1e-12)
            self.assertAlmostEqual(ledger,s['money_balance'])

    def test_reproducibility(self):
        d,c=self.fixture(10,75)
        a=run_protocol(d,c,3.5,17,dynamic=False); b=run_protocol(d,c,3.5,17,dynamic=False)
        self.assertEqual(a[0],b[0]); self.assertEqual(a[2].attrs['decisions'],b[2].attrs['decisions'])
        np.testing.assert_array_equal(a[4],b[4])

if __name__=='__main__':unittest.main()
