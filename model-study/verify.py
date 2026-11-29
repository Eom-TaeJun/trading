"""Check delivered grids, chronology, accounting, and scenario controls offline."""
from study import ROOT,OUT,PERIODS,read,etf,industries,scenario
import numpy as np
import pandas as pd

def results(name): return pd.read_csv(OUT/(name+'.csv'))
def main():
    assert etf.index.is_unique and industries.shape[1]==49
    assert np.isfinite(industries).all().all() and np.isfinite(etf).all().all()
    f=results('exp1_weights')
    assert (f.train_end<f.date).all() and np.allclose(f[etf.columns].sum(axis=1),1)
    d=results('exp1_daily')
    assert np.allclose(d.net,(1+d.gross)*(1-d.fee)-1)
    assert (d.es95>=d.var95-1e-10).all()
    s=results('exp1_summary')
    assert len(s)==24 and len(results('exp1_matched_risk'))==48
    for row in s.itertuples():
        part=d[(d.method==row.method)&(d.period==row.period)&(d['mode']==row.mode)]
        assert np.isclose((1+part.net).prod()-1,row.net_return)
        assert (-part.gross>part.var95).sum()==row.var_hits
    r=results('exp2_scores')
    assert len(r)==25*3*5*3
    diag=results('exp2_matrix')
    assert (diag['rank']<=np.minimum(diag.n,diag.window-1)).all()
    assert np.isinf(diag.query('n>=30 and window==20').condition).all()
    m=results('exp2_samples')
    for _,g in m[m.n<49].groupby('draw'):
        a,b=g.industries.str.split('|',regex=False)
        assert len(set(a))==10 and len(set(b))==30 and set(a)<=set(b)
    assert len(results('exp3_scores'))==11*5*3 and len(results('exp3_pca'))==11*3
    copies=scenario(16,0,0,'copies')
    assert np.all(copies.iloc[:,-16:].to_numpy()==etf.SPY.to_numpy()[:,None])
    simulated=read('etf_adjusted_close')
    assert (simulated>0).all().all()
    print('PASS: source panels, portfolio accounting, time order, grids, ranks, nested draws, exact copies')

if __name__=='__main__': main()
