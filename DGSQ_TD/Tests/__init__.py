import numpy as np
from Code.CreateData.generate import generate as generate_data

def generate(truth, *args, **kwargs):
    pool = np.linspace(3., 27., max(100, len(truth)+1))
    return generate_data(truth, *args, gold_pool=(pool, np.arange(len(pool))+10001), **kwargs)


def run_protocol(d, c, emax, seed, strategy='DGSQ-TD', **options):
    """Run a current publication protocol with the common test allocation."""
    from dataclasses import replace
    from Code.Method.dgsq import DGSQTD
    from Code.Experiment.publication_protocols import PUBLICATION_PROTOCOLS
    from Code.Experiment.environment import default_user_allocation
    protocol = PUBLICATION_PROTOCOLS[strategy]
    overrides = {key: options.pop(key) for key in ('dynamic', 'obfuscate') if key in options}
    protocol = replace(protocol, **overrides)
    tasks, users = d['reports'].shape
    mask = default_user_allocation(tasks, users, c.get('recruit_count', 10), seed) if protocol.external_allocation else None
    return protocol.run(DGSQTD(c, emax, seed), d, mask, **options)
