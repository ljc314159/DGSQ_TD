"""Run ETBP-TD, CrowdDQS and PRBTD experiments. Response budgets and task counts are distinct; missing estimates are not imputed."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from Code.CreateData.reference_data import load_gsq_pool, ROOT,select_partition_tasks,pool_sha256,SPLIT_SEED,TRAIN_FRACTION,PARTITIONS
from Code.CreateData.generate import generate
from Code.Method.Baselines.etbp_td import etbp_cmab
from Code.Method.Baselines.crowddqs import run as run_crowddqs
from Code.Experiment.environment import default_user_allocation
from Code.Method.Baselines.prbtd import prbtd_quality,aggregate_accepted


def summarize(truth,y):
    t=np.asarray(truth,float); y=np.asarray(y,float); valid=np.isfinite(y)&np.isfinite(t); e=y[valid]-t[valid]
    return dict(tasks=len(t),covered=int(valid.sum()),coverage=float(valid.mean()),MAE=float(abs(e).mean()) if len(e) else None,RMSE=float(np.sqrt(np.mean(e**2))) if len(e) else None)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--method',choices=['etbp','crowddqs','prbtd'],required=True); p.add_argument('--dataset',choices=['intel','metro']); p.add_argument('--tasks',type=int,default=30); p.add_argument('--users',type=int,default=10); p.add_argument('--rho',type=float,default=.2); p.add_argument('--seed',type=int,default=17); p.add_argument('--out',required=True); p.add_argument('--config',default=str(ROOT/'configs/default.json')); p.add_argument('--coverage'); p.add_argument('--recruit',type=int); p.add_argument('--reports'); p.add_argument('--forecasts'); p.add_argument('--truth-csv'); p.add_argument('--split',choices=PARTITIONS,default='validation'); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if a.method=='prbtd':
        if a.split != 'validation': p.error('PRBTD uses separately prepared chronological validation reports, not the random reference split')
        if not a.reports or not a.forecasts: p.error('PRBTD requires --reports and --forecasts (chronological CFSTTN output)')
        reports=pd.read_csv(a.reports); forecasts=pd.read_csv(a.forecasts); reports.time=pd.to_datetime(reports.time); forecasts.time=pd.to_datetime(forecasts.time)
        quality,diag=prbtd_quality(reports,forecasts); est=aggregate_accepted(quality); quality.to_csv(out/'quality.csv',index=False); diag.to_csv(out/'diagnostics.csv',index=False)
        summary=dict(method='PRBTD-CFSTTN-adapter',tasks=len(est),covered=int(est.estimate.notna().sum()),coverage=float(est.estimate.notna().mean()),accepted_reports=int(quality.accepted.sum()),total_reports=len(quality))
        if a.truth_csv:
            t=pd.read_csv(a.truth_csv); t.time=pd.to_datetime(t.time); est=est.merge(t[['time','region','truth']],on=['time','region'],how='left',validate='one_to_one'); summary.update(summarize(est.truth,est.estimate))
    else:
        if not a.dataset: p.error('--dataset required')
        c=json.loads(Path(a.config).read_text()); t,indices=select_partition_tasks(a.dataset,a.tasks,a.seed,a.split); d=generate(t,a.users,a.rho,a.seed,gold_pool=load_gsq_pool(a.dataset)); d['source_pool_row']=indices; x=d['reports']
        if a.method=='etbp':
            A=np.load(a.coverage,allow_pickle=False) if a.coverage else np.ones_like(x,bool); y,log,r,n=etbp_cmab(x,A,dict(c,etbp_dmax=c['datasets'][a.dataset]['etbp_dmax']),a.seed,K=a.recruit); pd.DataFrame(log).to_csv(out/'recruitment.csv',index=False); pd.DataFrame({'user':range(a.users),'reputation':r,'evaluations':n}).to_csv(out/'workers.csv',index=False); summary=dict(method='ETBP-TD-CMAB-plaintext',coverage_input='external' if a.coverage else 'full',regular_reports=sum(z['reports'] for z in log),recruit_cap=a.recruit or a.users)
        else:
            c=dict(c,tasks=a.tasks,users=a.users,recruit_count=a.recruit if a.recruit is not None else c['recruit_count'])
            mask=default_user_allocation(len(t),a.users,c['recruit_count'],a.seed)
            result,frame,events,gsqs,_=run_crowddqs(d,c,c['datasets'][a.dataset]['emax'],a.seed,allocation=mask,total_slots=False)
            y=frame.estimate.to_numpy(); events.to_csv(out/'events.csv',index=False); gsqs.to_csv(out/'gsq.csv',index=False)
            summary=dict(method='CrowdDQS',GSQ=result['GSQ'],regular_reports=result['regular_user_reports'])
        est=pd.DataFrame(dict(task=np.arange(1,len(t)+1),source_pool_row=indices,truth=t,estimate=y)); summary.update(summarize(t,y)); summary.update(dataset=a.dataset,data_split=a.split,split_seed=SPLIT_SEED,train_fraction=TRAIN_FRACTION,seed=a.seed,users=a.users,rho=a.rho,reference_provenance="bundled_user_csv_unmodified",reference_sha256=pool_sha256(a.dataset))
    est.to_csv(out/'predictions.csv',index=False); (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n'); print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
