"""Method-independent ordinary-task allocation for externally assigned protocols."""
import numpy as np


def default_user_allocation(tasks, users, count, seed):
    """Seeded uniform allocation without replacement, independent of reports/truth."""
    if not isinstance(count, int) or count < 1:
        raise ValueError('recruit_count must be a positive integer')
    count = min(users, count)
    if count < 1:
        raise ValueError('Candidate pool must be nonempty')
    rng = np.random.default_rng(np.random.SeedSequence([seed, 27]))
    mask = np.zeros((tasks, users), dtype=bool)
    for task in range(tasks):
        mask[task, rng.choice(users, count, replace=False)] = True
    return mask
