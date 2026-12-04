import numpy as np
import pandas as pd

from Code.Method.Baselines._common import reputation, aggregate, payment, metrics, auc, GoldPool


def issue(interval, mre, sigma, c):
    score = mre + sigma
    if score >= c['crowddqs_threshold']:
        return 1
    return int(interval >= c['fixed_low'])


def run(d, c, emax, seed, dynamic=True, obfuscate=True,
        budget=None, total_slots=True, enforce_money=False,
        *, allocation=None, exact_budget=False):
    x = np.asarray(d['reports'])
    t = np.asarray(d['truth'])
    if x.ndim != 2 or min(x.shape) < 1 or t.shape != (len(x),):
        raise ValueError('Expected nonempty aligned regular truth and reports')
    if total_slots and not 1 <= c['tasks'] <= len(x):
        raise ValueError('Total-slot horizon must be positive and covered by the regular task pool')
    if budget is not None and (budget < 0 or int(budget) != budget):
        raise ValueError('GSQ budget must be a nonnegative integer')
    if exact_budget:
        if total_slots or enforce_money or budget is None or budget > len(x) - 1:
            raise ValueError('Exact GSQ quota requires fixed regular tasks, sufficient gaps and no money constraint')
    n = x.shape[1]
    gold = GoldPool(d, n)
    count = c.get('recruit_count', 10)
    if not isinstance(count, int) or count < 1:
        raise ValueError('recruit_count must be a positive integer')
    recruit_n = min(n, count)
    if allocation is None:
        raise ValueError('Comparison issuing protocols require external allocation')
    allocation = np.asarray(allocation)
    if allocation.dtype != np.bool_ or allocation.shape != x.shape:
        raise ValueError('External allocation must be a boolean task x user matrix')
    if not np.all(allocation.sum(axis=1) == recruit_n):
        raise ValueError('External allocation must match ordinary-task recruitment capacity')
    target_rng = np.random.default_rng(np.random.SeedSequence([seed, 25]))
    r = np.asarray(reputation(d['initial_reports'], d['initial_truth'], emax, c['rmin']), float).copy()
    intervals = np.zeros(n, int)
    temps = [[] for _ in range(n)]
    errs = [[] for _ in range(n)]
    weights = [[] for _ in range(n)]
    earnings = [[] for _ in range(n)]
    results = []
    events = []
    gsqs = []
    balance = 0.
    slots = 0
    gsq_count = 0
    m = 0
    system_interval = 0
    last_was_regular = False
    blocked_slots = 0
    forced_gsq = 0
    while m < len(x) and (not total_slots or slots < c['tasks']):
        target = None
        if m > 0 and last_was_regular and (budget is None or gsq_count < budget):
            eligible = [i for i in range(n) if weights[i] and gold.available(i)]
            if enforce_money:
                eligible = [i for i in eligible if payment(weights[i], earnings[i], 1., c, obfuscate) <= balance + 1e-12]
            if not eligible:
                blocked_slots += 1
            else:
                i = int(target_rng.choice(eligible))
                sigma = float(np.std(temps[i])) if len(temps[i]) else 0.
                # Without new errors, only the interval trigger applies.
                native_issue = (issue(intervals[i], float(np.mean(errs[i])), sigma, c)
                                if errs[i] else int(intervals[i] >= c['fixed_low']))
                must_issue = exact_budget and budget - gsq_count >= len(x) - m
                if native_issue or must_issue:
                    target = i
                    forced_gsq += int(must_issue and not native_issue)
        if target is not None:
            i = target
            old = float(r[i])
            old_interval = int(intervals[i])
            old_system_interval = system_interval
            gsq_report, gsq_truth, gsq_row = gold.take(i)
            new = float(reputation(gsq_report, gsq_truth, emax, c['rmin']))
            pay = payment(weights[i], earnings[i], new, c, obfuscate)
            if enforce_money and pay > balance + 1e-12:
                raise AssertionError('GSQ payment exceeded the reserved maximum')
            r[i] = new
            intervals[i] = 0
            temps[i].clear()
            errs[i].clear()
            balance -= pay
            gsq_count += 1
            slots += 1
            system_interval = 0
            last_was_regular = False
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
        selected = np.flatnonzero(allocation[m - 1])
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
        last_was_regular = True
    if exact_budget and gsq_count != budget:
        raise RuntimeError(f'Exact GSQ budget not met: CrowdDQS, seed={seed}, target={budget}, actual={gsq_count}')
    frame = pd.DataFrame(results)
    ev = pd.DataFrame(events)
    gs = pd.DataFrame(gsqs, columns=['task', 'slot', 'user', 'old_rep', 'new_rep', 'user_interval', 'system_interval', 'gsq_source_pool_row', 'gsq_truth', 'gsq_report'])
    ev.attrs['decisions'] = []
    summary = metrics(frame.truth.to_numpy(), frame.estimate.to_numpy(), c['eps'])
    summary.update(regular_tasks=len(frame), GSQ=gsq_count, initial_GSQ=n, total_tasks=slots,
                   regular_user_reports=int((ev.gsq == 0).sum()), GSQ_user_assignments=gsq_count,
                   GSQ_proportion=gsq_count / slots, AUC=auc(ev.gsq, ev.payment), money_balance=balance,
                   q_decisions=0, q_updates=0, q_pending=0, blocked_gsq_slots=blocked_slots)
    if exact_budget:
        summary['budget_forced_GSQ'] = forced_gsq
    return summary, frame, ev, gs, None
