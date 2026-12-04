import unittest,json
from pathlib import Path
import numpy as np
import pandas as pd
from Code.Method.Baselines.etbp_td import recruit,etbp_cmab
from Code.Method.Baselines.prbtd import prbtd_quality,aggregate_accepted

class Extended(unittest.TestCase):
    def test_recruit_coverage(self):
        a=np.array([[1,0,1],[0,1,1]],bool); r=np.array([1.,.5,.5]); ids,_=recruit(a,r,np.ones(3),r==1,1,2,np.random.default_rng(17)); self.assertEqual(len(ids),2); self.assertEqual(ids[0],0); self.assertTrue(a[:,ids].any(axis=1).all())
    def test_etbp_hidden_reports(self):
        c=json.loads((Path(__file__).resolve().parents[1]/'configs/default.json').read_text()); c['etbp_dmax']=10.; x=np.array([[10,11,12],[12,13,14]],float); a=np.array([[1,0,1],[1,0,1]],bool); init=np.array([1,0,0],bool); y,log,_,_=etbp_cmab(x,a,c,17,K=2,initial_trusted=init); x[:,1]=99999; z,*_=etbp_cmab(x,a,c,17,K=2,initial_trusted=init); np.testing.assert_equal(y,z); self.assertTrue(all('1' not in l['reported_ids'].split(';') for l in log))
    def test_etbp_configurable_updates(self):
        c=json.loads((Path(__file__).resolve().parents[1]/'configs/default.json').read_text()); c['etbp_dmax']=10.
        x=np.tile([10.,10.5,11.],(5,1)); mask=np.ones_like(x,bool); init=np.array([True,False,False])
        _,_,default_rep,_=etbp_cmab(x,mask,c,17,initial_trusted=init)
        _,_,zero_rep,_=etbp_cmab(x,mask,dict(c,etbp_beta0=0.,etbp_beta1=0.),17,initial_trusted=init)
        np.testing.assert_allclose(zero_rep,[1.,.5,.5])
        self.assertTrue(np.any(default_rep!=zero_rep))
    def test_cfsttn_causal(self):
        from Code.Predict.cfsttn import forecast_panel
        v=pd.DataFrame(np.arange(48).reshape(24,2)+10.,index=pd.date_range('2020-01-01',periods=24,freq='h')); a,_,_=forecast_panel(v,16,lookback=4,epochs=1,hidden=8,heads=2); v.iloc[16:]+=1000; b,_,_=forecast_panel(v,16,lookback=4,epochs=1,hidden=8,heads=2); np.testing.assert_allclose(a.prediction.iloc[:2],b.prediction.iloc[:2]); self.assertEqual(len(a),16)
    def test_prbtd_pipeline(self):
        from Code.Predict.cfsttn import forecast_panel
        times=pd.date_range('2020-01-01',periods=24,freq='h'); v=pd.DataFrame({'a':10+np.sin(np.arange(24)/3),'b':20+np.sin(np.arange(24)/3)},index=times); f,_,_=forecast_panel(v,16,lookback=4,epochs=1,hidden=8,heads=2); data=pd.DataFrame([(t,k,i,float(v.loc[t,k])+i*.1) for t in times[16:] for k,ids in [('a',range(3)),('b',range(3,6))] for i in ids],columns=['time','region','user','value']); q,diag=prbtd_quality(data,f,max_iter=20); est=aggregate_accepted(q); self.assertEqual(len(est),16); self.assertEqual(len(q),48); self.assertTrue(q.quality.between(0,1).all())

if __name__=='__main__': unittest.main()
