"""Run baseline experiments."""
import argparse,json,subprocess,sys
from pathlib import Path
import pandas as pd
from Code.CreateData.reference_data import ROOT
from Code.Experiment.run_prbtd_pipeline import run as prbtd_run


def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['intel','metro'],required=True); p.add_argument('--out',required=True); p.add_argument('--tasks',type=int,default=500); p.add_argument('--users',type=int,default=100); p.add_argument('--recruit-count',type=int,default=10); p.add_argument('--seeds',nargs='+',type=int); p.add_argument('--rho',type=float,default=.2); p.add_argument('--prbtd-reports'); p.add_argument('--prbtd-truth'); p.add_argument('--prbtd-lags',type=int,nargs='+',default=[5,4,3,2,1]); p.add_argument('--prbtd-epochs',type=int,default=300); p.add_argument('--prbtd-train-end',type=int); a=p.parse_args()
    out=Path(a.out).resolve(); out.mkdir(parents=True,exist_ok=True); c=json.loads((ROOT/'configs/default.json').read_text()); seeds=a.seeds or c['seeds']
    base=[sys.executable,'-m','Code.Experiment.run_experiments','--dataset',a.dataset,'--experiment','td','--tasks',str(a.tasks),'--users',str(a.users),'--recruit-count',str(a.recruit_count),'--rho',str(a.rho),'--seeds',*map(str,seeds),'--save-logs']
    subprocess.run(base+['--out',str(out/'td_random')],check=True)
    subprocess.run(base+['--etbp-cmab','--out',str(out/'etbp_native')],check=True)
    crowd=[]; prbtd=[]
    for seed in seeds:
        path=out/'crowddqs'/str(seed)
        subprocess.run([sys.executable,'-m','Code.Experiment.run_extended_baselines','--method','crowddqs','--dataset',a.dataset,'--tasks',str(a.tasks),'--users',str(a.users),'--recruit',str(a.recruit_count),'--rho',str(a.rho),'--seed',str(seed),'--out',str(path)],check=True)
        crowd.append(json.loads((path/'summary.json').read_text()))
        if a.prbtd_reports:
            prbtd.append(prbtd_run(a.prbtd_reports,out/'prbtd'/str(seed),train_end=a.prbtd_train_end,lags=a.prbtd_lags,epochs=a.prbtd_epochs,seed=seed,truth=a.prbtd_truth))
    pd.DataFrame(crowd).to_csv(out/'crowddqs_runs.csv',index=False)
    if prbtd: pd.DataFrame(prbtd).to_csv(out/'prbtd_runs.csv',index=False)
    status=dict(CRH='td_random (CRH-Online; causal adaptation)',PRTD='td_random (batch and rolling)',ETBP_TD='td_random and etbp_native',CrowdDQS='crowddqs_runs.csv (CrowdDQS)',PRBTD='prbtd_runs.csv (chronological reconstruction)' if prbtd else 'NOT RUN: missing chronological reports; bundled numeric pools lack time/region',official_code_verified=False,full_paper_reproduction=False)
    (out/'suite_status.json').write_text(json.dumps(status,indent=2)+'\n'); print(json.dumps(status,indent=2))

if __name__=='__main__': main()
