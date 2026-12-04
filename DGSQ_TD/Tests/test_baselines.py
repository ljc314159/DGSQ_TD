import unittest,json
from pathlib import Path
import numpy as np
import pandas as pd
from Code.Method.Baselines.crh import crh_batch
from Code.Method.Baselines.prtd import prtd_numeric
from Code.Method.Baselines.etbp_td import etbp_periods
from Code.Method.Baselines.prbtd import prbtd_quality,aggregate_accepted
C=json.loads((Path(__file__).resolve().parents[1]/'configs/default.json').read_text())
class Baselines(unittest.TestCase):
    def test_crh(self):
        x=np.array([[1.,1.,9.],[2.,2.,10.],[3.,3.,11.]])
        y=crh_batch(x,np.ones_like(x,bool),C).estimates; self.assertTrue(np.allclose(y,x[:,0],atol=1))
    def test_prtd(self):
        x=np.tile(np.array([1.,1.1,1.2]),(10,1)); y=prtd_numeric(x,np.ones_like(x,bool),C,17).estimates; self.assertTrue(np.isfinite(y).all()); np.testing.assert_allclose(y,prtd_numeric(x,np.ones_like(x,bool),C,17).estimates)
    def test_etbp(self):
        x=np.ones((10,3)); y=etbp_periods(x,np.ones_like(x,bool),dict(C,etbp_dmax=35),17).estimates; np.testing.assert_allclose(y,1.)
    def test_prbtd(self):
        r=pd.DataFrame({'time':[1,1,2,2],'region':[0]*4,'user':[0,1,0,1],'value':[10.,11.,10.,12.]}); f=pd.DataFrame({'time':[1,2],'region':[0,0],'prediction':[10.,10.]}); out,diag=prbtd_quality(r,f); self.assertEqual(len(out),4); self.assertEqual(len(aggregate_accepted(out)),2); self.assertTrue(out.quality.between(0,1).all())
if __name__=='__main__': unittest.main()
