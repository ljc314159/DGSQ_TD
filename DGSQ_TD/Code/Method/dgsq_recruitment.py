"""DGSQ-TD's native recruitment: rank only the current calibrated reputation."""
import numpy as np


def recruit_by_reputation(reputation, count):
    """Select highest reputation; stable ties and original aggregation order."""
    reputation_values = np.asarray(reputation)
    ranking = np.argsort(-reputation_values, kind='stable')
    selected_users = ranking[:count]
    return np.sort(selected_users)
