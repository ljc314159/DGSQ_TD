"""Run PRBTD numerical reconstruction on chronological report panels. No reference truth is used for training or quality evaluation."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
from Code.Method.Baselines.prbtd import prbtd_quality,aggregate_accepted


def run(reports,out,*,train_end=None,lags=(5,4,3,2,1),epochs=300,seed=17,truth=None,hidden=32,heads=4):
    from Code.Predict.cfsttn import forecast_panel
    import torch
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    reports=pd.read_csv(reports) if not isinstance(reports,pd.DataFrame) else reports.copy()
    required={'time','region','user','value'}
    if not required<=set(reports): raise ValueError('PRBTD requires time,region,user,value; scalar reference pools are not chronological reports')
    reports.time=pd.to_datetime(reports.time,errors='raise')
    if reports.duplicated(['time','user']).any(): raise ValueError('PRBTD: one report per user per time slot')
    panel=reports.groupby(['time','region']).value.mean().unstack().sort_index()
    if len(panel)<2 or len(panel.columns)<1 or panel.isna().any().any(): raise ValueError('Complete chronological panel required; no synthetic filling')
    # Positive lag offsets assume equal spacing; reject gaps instead of silently compressing time.
    if len(panel)>2 and len(set(np.diff(panel.index.asi8)))!=1: raise ValueError('Time slots must be equally spaced for lag-based prediction')
    train_end=int(.8*len(panel)) if train_end is None else train_end
    f,net,loss=forecast_panel(panel,train_end,lags=list(lags),epochs=epochs,seed=seed,hidden=hidden,heads=heads,lr_schedule=True)
    valid=reports[reports.time.isin(panel.index[train_end:])].copy()
    q,diag=prbtd_quality(valid,f); est=aggregate_accepted(q)
    f.to_csv(out/'forecasts.csv',index=False); valid.to_csv(out/'validation_reports.csv',index=False)
    q.to_csv(out/'quality.csv',index=False); diag.to_csv(out/'diagnostics.csv',index=False); pd.DataFrame({'train_mae_scaled':loss}).to_csv(out/'training.csv',index=False)
    torch.save(net.state_dict(),out/'cfsttn.pt')
    summary=dict(method='PRBTD-reconstructed-CFSTTN-accepted-mean',seed=seed,train_slots=train_end,validation_slots=len(panel)-train_end,regions=len(panel.columns),lags=list(lags),epochs=epochs,targets=len(est),covered=int(est.estimate.notna().sum()),coverage=float(est.estimate.notna().mean()),accepted_reports=int(q.accepted.sum()),total_reports=len(q))
    if truth is not None:
        t=pd.read_csv(truth); t.time=pd.to_datetime(t.time,errors='raise'); est=est.merge(t[['time','region','truth']],on=['time','region'],how='left',validate='one_to_one')
        ok=est.estimate.notna()&est.truth.notna(); e=(est.estimate-est.truth)[ok].to_numpy(); summary.update(evaluable_targets=int(ok.sum()),MAE=float(abs(e).mean()) if len(e) else None,RMSE=float(np.sqrt(np.mean(e**2))) if len(e) else None)
    est.to_csv(out/'predictions.csv',index=False); (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n'); return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--reports',required=True); p.add_argument('--truth'); p.add_argument('--out',required=True); p.add_argument('--train-end',type=int); p.add_argument('--lags',nargs='+',type=int,default=[5,4,3,2,1]); p.add_argument('--epochs',type=int,default=300); p.add_argument('--seed',type=int,default=17); a=p.parse_args(); print(json.dumps(run(a.reports,a.out,train_end=a.train_end,lags=a.lags,epochs=a.epochs,seed=a.seed,truth=a.truth),indent=2))
