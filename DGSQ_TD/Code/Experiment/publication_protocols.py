"""Experiment publication protocols."""
from dataclasses import dataclass
from Code.Method.Baselines.crowddqs import run as run_crowddqs


@dataclass(frozen=True)
class PublicationProtocol:
    strategy: str = 'DGSQ-TD'
    dynamic: bool = True
    obfuscate: bool = True
    external_allocation: bool = False

    def run(self, model, data, common_allocation, **options):
        if self.external_allocation and common_allocation is None:
            raise ValueError('External allocation required by this protocol')
        if self.strategy == 'CrowdDQS':
            return run_crowddqs(data, model.config, model.emax, model.seed, dynamic=self.dynamic, obfuscate=self.obfuscate,
                                allocation=common_allocation, **options)
        return model.run(data, strategy=self.strategy, dynamic=self.dynamic,
                         obfuscate=self.obfuscate,
                         allocation=common_allocation if self.external_allocation else None,
                         **options)


PUBLICATION_PROTOCOLS = {
    'DGSQ-TD': PublicationProtocol(),
    'Fixed Low': PublicationProtocol('Fixed Low', external_allocation=True),
    'Fixed High': PublicationProtocol('Fixed High', external_allocation=True),
    'Random': PublicationProtocol('Random', external_allocation=True),
    'None': PublicationProtocol('None', external_allocation=True),
    'CrowdDQS': PublicationProtocol('CrowdDQS', external_allocation=True),
    'No-Dynamic': PublicationProtocol(dynamic=False),
    'No-Obf': PublicationProtocol(obfuscate=False),
    'DGSQ-TD-random-recruit': PublicationProtocol(external_allocation=True),
}

