"""DGSQ-TD numerical method (Eqs. 1–13, 24–34). Shared Q-table and per-user Boltzmann action selection."""
import numpy as np
import pandas as pd

from Code.Method.dgsq_recruitment import recruit_by_reputation
from Code.Method.Baselines._common import reputation, aggregate, payment, metrics, auc, GoldPool


def state(r, interval, temp, errors, c):
    """Discretize the four-dimensional state (Sec. 5.1.1, Table 2)."""
    if len(temp):
        sigma = float(np.std(temp))
    else:
        sigma = 0.
    if len(errors):
        mre = float(np.mean(errors))
    else:
        mre = 0.
    # Popoviciu bound for a [0,1] variable.
    values = [r, interval, min(1., 2 * sigma), min(1., mre)]
    state_keys = ['reputation', 'interval', 'std', 'recentmre']
    discrete_values = []
    for key, value in zip(state_keys, values):
        bin_index = np.searchsorted(c['bins'][key], value, side='right')
        discrete_values.append(int(bin_index))
    return tuple(discrete_values), sigma

def reward_components(action, old, new, interval, sigma, c):
    """Eqs. (8)–(12), with phi=1/zeta, beta=zeta, psi=(n2-n1)/2. Zeta is fitted before evaluation; positive overrides are available for sensitivity experiments."""
    z = float(c['zeta'])
    if not np.isfinite(z) or z <= 0:
        raise ValueError('zeta must be finite and positive (Eqs. 8, 10)')
    if action:
        de = abs(new - old)
    else:
        de = 0.
    d = z - de
    base = np.sign(d) * (-np.expm1(-abs(d) / z))
    stability = np.exp(-c['stability_lambda'] * sigma**2)
    effect = 0.
    freq = 0.
    if action:
        if de > 0:
            effect = min(1., de / z)
        else:
            effect = -1.
        a, b = c['n1'], c['n2']
        if b <= a:
            raise ValueError('n2 must exceed n1 (Eq. 11)')
        if a < interval <= b:
            freq = 1.
        else:
            interval_deviation = max(0, a - interval, interval - b)
            frequency_scale = (b - a) / 2
            freq = -min(1., interval_deviation / frequency_scale)
    return dict(delta_E=float(de), base=float(base), effectiveness=float(effect),
                frequency=float(freq), stability=float(stability))


def reward(action, old, new, interval, sigma, c):
    """Immediate utility for the selected issuing action (Eqs. 7–12)."""
    parts = reward_components(action, old, new, interval, sigma, c)
    total = parts['base'] + parts['effectiveness']
    total = total + parts['frequency']
    total = total + parts['stability']
    return float(total)

class QPolicy:
    """Per-user Boltzmann sampling and shared tabular Q updates."""
    def __init__(self, c, rng):
        self.c = c
        self.rng = rng
        self.q = np.zeros((5, 5, 5, 5, 2))
    def action(self, s):
        tau = float(self.c['tau'])
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError('tau must be finite and positive')
        q_values = self.q[s]
        logits = (q_values - q_values.max()) / tau
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum()
        return int(self.rng.choice(2, p=probabilities)), probabilities

    def update(self, s, a, r, s2):
        old = self.q[s + (a,)]
        learning_rate = self.c['alpha']
        discounted_value = self.c['gamma'] * self.q[s2].max()
        target = r + discounted_value
        td_error = target - old
        self.q[s + (a,)] = old + learning_rate * td_error


class DGSQTD:
    """DGSQ-TD numerical method. Each run uses a fresh Q-table, user histories and RNG streams."""

    def __init__(self, config, emax, seed):
        self.config = config
        self.emax = emax
        self.seed = seed

    def run(self, d, strategy='DGSQ-TD', dynamic=True, obfuscate=True,
            budget=None, total_slots=True, enforce_money=False,
            *, allocation=None, exact_budget=False):
        """Run DGSQ-TD and return experimental results. External allocation rows index ordinary tasks. Outstanding transitions are not bootstrapped from invented states."""
        c, emax, seed = self.config, self.emax, self.seed
        x = np.asarray(d['reports'])
        t = np.asarray(d['truth'])
        if x.ndim != 2 or min(x.shape) < 1 or t.shape != (len(x),):
            raise ValueError('Expected nonempty aligned regular truth and reports')
        if total_slots and not 1 <= c['tasks'] <= len(x):
            raise ValueError('Total-slot horizon must be positive and covered by the regular task pool')
        if budget is not None and (budget < 0 or int(budget) != budget):
            raise ValueError('GSQ budget must be a nonnegative integer')
        if strategy not in ('DGSQ-TD', 'Fixed Low', 'Fixed High', 'Random', 'None'):
            raise ValueError(f'Unknown issuing strategy: {strategy}')
        if strategy == 'DGSQ-TD' and (not np.isfinite(float(c['zeta'])) or float(c['zeta']) <= 0):
            raise ValueError('zeta must be finite and positive (Eqs. 8, 10)')
        if exact_budget:
            if strategy not in ('Fixed Low', 'Fixed High', 'Random') or total_slots or enforce_money:
                raise ValueError('Exact quota requires a comparison strategy, fixed regular tasks and no money constraint')
            if budget is None or budget > len(x) - 1:
                raise ValueError('Exact GSQ quota must fit the regular-task gaps')
        n = x.shape[1]
        gold = GoldPool(d, n)
        count = c.get('recruit_count', 10)
        if not isinstance(count, int) or count < 1:
            raise ValueError('recruit_count must be a positive integer')
        recruit_n = min(n, count)
        if allocation is None:
            if strategy != 'DGSQ-TD':
                raise ValueError('Comparison issuing protocols require external allocation')
            def select_users(task, current_reputation):
                return recruit_by_reputation(current_reputation, recruit_n)
        else:
            allocation = np.asarray(allocation)
            if allocation.dtype != np.bool_ or allocation.shape != x.shape:
                raise ValueError('External allocation must be a boolean task x user matrix')
            if not np.all(allocation.sum(axis=1) == recruit_n):
                raise ValueError('External allocation must match ordinary-task recruitment capacity')
            def select_users(task, current_reputation):
                return np.flatnonzero(allocation[task])
        rng = np.random.default_rng(np.random.SeedSequence([seed, 24]))
        policy = QPolicy(c, rng) if strategy == 'DGSQ-TD' else None
        target_rng = np.random.default_rng(np.random.SeedSequence([seed, 25]))
        schedule_rng = np.random.default_rng(np.random.SeedSequence([seed, 26]))
        r = np.asarray(reputation(
            d['initial_reports'],
            d['initial_truth'],
            emax,
            c['rmin']
        ), float).copy()
        intervals = np.zeros(n, int)
        temps = [[] for _ in range(n)]
        errs = [[] for _ in range(n)]
        weights = [[] for _ in range(n)]
        earnings = [[] for _ in range(n)]
        pending = [None] * n
        results = []
        events = []
        gsqs = []
        decisions = []
        balance = 0.
        slots = 0
        gsq_count = 0
        m = 0
        system_interval = 0
        used_gold = set()
        decided_users = set()
        blocked_slots = 0
        forced_gsq = 0
        while m < len(x) and (not total_slots or slots < c['tasks']):
            target = None
            can_consider = (m > 0 and strategy != 'None' and (budget is None or gsq_count < budget))
            # DGSQ-TD requires at least one ordinary task between GSQs.
            # A forced ordinary task is not a sampled Q-learning action.
            if (strategy == 'DGSQ-TD' or exact_budget) and system_interval == 0:
                can_consider = False
            if can_consider:
                eligible = [i for i in range(n) if i not in used_gold and weights[i] and gold.available(i)]
                if strategy == 'DGSQ-TD':
                    eligible = [i for i in eligible if intervals[i] > 0 and i not in decided_users]
                had_eligible = bool(eligible)
                if enforce_money:
                    eligible = [i for i in eligible if payment(
                        weights[i],
                        earnings[i],
                        1.,
                        c,
                        obfuscate
                    ) <= balance + 1e-12]
                if not eligible:
                    if strategy != 'DGSQ-TD' or had_eligible or not decided_users:
                        blocked_slots += 1
                elif strategy == 'Fixed Low' or strategy == 'Fixed High':
                    frequency = c['fixed_low'] if strategy == 'Fixed Low' else c['fixed_high']
                    native_issue = system_interval >= frequency
                    must_issue = exact_budget and budget - gsq_count >= len(x) - m
                    if native_issue or must_issue:
                        target = int(target_rng.choice(eligible))
                        forced_gsq += int(must_issue and not native_issue)
                elif strategy == 'Random':
                    # Conditional sampling of an exact-size uniform subset of gaps.
                    probability = (budget - gsq_count) / (len(x) - m) if exact_budget else c['random_probability']
                    if schedule_rng.random() < probability:
                        target = int(target_rng.choice(eligible))
                elif strategy == 'DGSQ-TD':
                    # Sample exactly one eligible user per publication decision.
                    i = int(target_rng.choice(eligible))
                    s, sigma = state(r[i], intervals[i], temps[i], errs[i], c)
                    decision_id = len(decisions) + 1
                    if pending[i] is not None:
                        prev = decisions[pending[i]]
                        old_q = float(policy.q[prev['state'] + (prev['action'],)])
                        max_next = float(policy.q[s].max())
                        policy.update(prev['state'], prev['action'], prev['reward'], s)
                        prev.update(next_decision_id=decision_id, next_state=s,
                                    next_regular_task=m, updated=True, q_before=old_q,
                                    bootstrap_q=max_next,
                                    q_after=float(policy.q[prev['state'] + (prev['action'],)]))
                        pending[i] = None
                    a, probabilities = policy.action(s)
                    record = dict(decision_id=decision_id, user=i, regular_task=m,
                                  publication_slot=slots + 1, state=s, interval=int(intervals[i]),
                                  action=a, reward=None, updated=False, next_decision_id=None,
                                  next_state=None, next_regular_task=None, q_before=None,
                                  bootstrap_q=None, q_after=None)
                    record.update(candidate_count=len(eligible),
                                  issue_probability=float(probabilities[1]),
                                  no_issue_probability=float(probabilities[0]),
                                  q_advantage=float(policy.q[s + (1,)] - policy.q[s + (0,)]))
                    decisions.append(record)
                    pending[i] = len(decisions) - 1
                    decided_users.add(i)
                    if a:
                        target = i
                    else:
                        record['reward'] = reward(0, r[i], r[i], intervals[i], sigma, c)
            if target is not None:
                i = target
                old = float(r[i])
                old_interval = int(intervals[i])
                old_system_interval = system_interval
                # Read the calibration answer only AFTER the publication decision.
                gsq_report, gsq_truth, gsq_row = gold.take(i)
                new = float(reputation(gsq_report, gsq_truth, emax, c['rmin']))
                pay = payment(weights[i], earnings[i], new, c, obfuscate)
                if enforce_money and pay > balance + 1e-12:
                    raise AssertionError('GSQ payment exceeded the reserved maximum')
                _, sigma = state(old, old_interval, temps[i], errs[i], c)
                if strategy == 'DGSQ-TD':
                    decisions[pending[i]]['reward'] = reward(1, old, new, old_interval, sigma, c)
                r[i] = new
                intervals[i] = 0
                temps[i].clear()
                errs[i].clear()
                balance -= pay
                gsq_count += 1
                slots += 1
                system_interval = 0
                used_gold.add(i)
                gsqs.append(dict(task=m, slot=slots, user=i, old_rep=old, new_rep=new,
                                 user_interval=old_interval, system_interval=old_system_interval,
                                 gsq_source_pool_row=gsq_row, gsq_truth=gsq_truth, gsq_report=gsq_report))
                events.append(dict(task=m, slot=slots, user=i, gsq=1, payment=pay))
                continue
            row = x[m]
            slots += 1
            m += 1
            system_interval += 1
            balance += c['eta'] * c['task_reward']
            # Stable ties use original user IDs. Preserve original aggregation order.
            selected = select_users(m - 1, r)
            theta, w = aggregate(row[selected], r[selected], c, dynamic)
            results.append(dict(task=m, slot=slots, truth=t[m - 1], estimate=theta))
            for j, i in enumerate(selected):
                i = int(i)
                intervals[i] += 1
                temps[i].append(float(reputation(row[i], theta, emax, c['rmin'])))
                errs[i].append(float(abs(row[i] - theta) / max(abs(theta), c['eps'])))
                weights[i].append(w[j])
                earnings[i].append(w[j] * c['task_reward'] * (1 - c['eta']))
                events.append(dict(task=m, slot=slots, user=i, gsq=0, payment=earnings[i][-1]))
            used_gold.clear()
            decided_users.clear()
        if exact_budget and gsq_count != budget:
            raise RuntimeError(f'Exact GSQ budget not met: {strategy}, seed={seed}, target={budget}, actual={gsq_count}')
        frame = pd.DataFrame(results)
        ev = pd.DataFrame(events)
        gs = pd.DataFrame(gsqs, columns=['task', 'slot', 'user', 'old_rep', 'new_rep', 'user_interval', 'system_interval', 'gsq_source_pool_row', 'gsq_truth', 'gsq_report'])
        ev.attrs['decisions'] = decisions
        summary = metrics(frame.truth.to_numpy(), frame.estimate.to_numpy(), c['eps'])
        updated = sum(record['updated'] for record in decisions)
        summary.update(regular_tasks=len(frame), GSQ=gsq_count, initial_GSQ=n, total_tasks=slots,
                       regular_user_reports=int((ev.gsq == 0).sum()), GSQ_user_assignments=gsq_count,
                       GSQ_proportion=gsq_count / slots, AUC=auc(ev.gsq, ev.payment), money_balance=balance,
                       q_decisions=len(decisions), q_updates=updated, q_pending=len(decisions) - updated,
                       blocked_gsq_slots=blocked_slots)
        if exact_budget:
            summary['budget_forced_GSQ'] = forced_gsq
        if strategy == 'DGSQ-TD':
            z = float(c['zeta'])
            summary.update(zeta_used=z, phi_used=1 / z, beta_used=z,
                           psi_used=(c['n2'] - c['n1']) / 2)
        return summary, frame, ev, gs, policy.q if policy is not None else None

