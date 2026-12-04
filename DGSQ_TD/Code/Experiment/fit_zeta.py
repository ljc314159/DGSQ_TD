"""Fit Eq. (8)'s threshold from actual pilot GSQ changes on train only.

The fixed-low pilot needs no Q-learning reward, avoiding circular fitting.
All observed changes (including zeros) are pooled with equal weight. The
initial GSQ is not an update from a previously calibrated reputation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from Code.CreateData.reference_data import load_gsq_pool, ROOT, select_partition_tasks, pool_sha256, SPLIT_SEED
from Code.CreateData.generate import generate
from Code.Experiment.environment import default_user_allocation
from Code.Method.dgsq import DGSQTD


def median_zeta(changes, rmin):
    values=np.asarray(changes,dtype=float)
    if not values.size or not np.isfinite(values).all() or (values<0).any() or (values>1-rmin+1e-12).any():
        raise ValueError('Expected nonempty, finite actual reputation changes in [0, 1-rmin]')
    z=float(np.median(values))
    if z<=0:
        raise ValueError('Observed median is zero: phi=1/zeta and beta=zeta are undefined. Do not silently floor or discard zeros; obtain a justified independent pilot or revise the model.')
    return z


def fit(config, out_dir):
    c=dict(config)
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    logs=[]; sources={}
    for name, dataset in c['datasets'].items():
        sources[name]=pool_sha256(name)
        for seed in c['seeds']:
            t, rows=select_partition_tasks(name,c['tasks'],seed,'train')
            d=generate(t,c['users'],c['rho'],seed,gold_pool=load_gsq_pool(name))
            d['source_pool_row']=rows
            mask=default_user_allocation(len(t),c['users'],c['recruit_count'],seed)
            _,_,_,gs,_=DGSQTD(c,dataset['emax'],seed).run(d,'Fixed Low',allocation=mask)
            gs=gs.copy()
            gs['dataset']=name; gs['seed']=seed
            gs['source_pool_row']=rows[gs.task.to_numpy(dtype=int)-1]
            gs['delta_E']=(gs.new_rep-gs.old_rep).abs()
            logs.append(gs)
    log=pd.concat(logs,ignore_index=True)
    z=median_zeta(log.delta_E,c['rmin'])
    path=out/'pilot_gsq_changes.csv'; log.to_csv(path,index=False)
    meta=dict(method='pooled_median_of_actual_dynamic_GSQ_reputation_changes',
              partition='train',split_seed=SPLIT_SEED,pilot='Fixed Low',
              recruitment='external_seeded_uniform',fixed_gap=c['fixed_low'],
              total_publication_slots=c['tasks'],users=c['users'],recruit_count=c['recruit_count'],
              rho=c['rho'],seeds=c['seeds'],rmin=c['rmin'],datasets=c['datasets'],
              initial_GSQ_excluded=True,not_issue_excluded=True,zero_changes_included=True,
              n=int(len(log)),zero_count=int((log.delta_E==0).sum()),
              per_dataset={name:dict(n=len(g),median=float(g.delta_E.median()),zero_count=int((g.delta_E==0).sum())) for name,g in log.groupby('dataset')},
              zeta=z,phi=1/z,beta=z,psi=(c['n2']-c['n1'])/2,
              reference_sha256=sources,pilot_log_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (out/'zeta_fit.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    c['zeta']=z
    c['tau']=c.get('tau',.5)
    (out/'fitted_config.json').write_text(json.dumps(c,indent=2,allow_nan=False)+'\n')
    return meta


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=ROOT/'configs/default.json')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(fit(json.loads(a.config.read_text()),a.out),indent=2))

if __name__=='__main__': main()
