from pathlib import Path
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf
ROOT=Path(__file__).resolve().parent
D=ROOT/'data'; O=ROOT/'results'

def gmv(c, expected_over_aversion=None):
    """Restricted simplex QP; price inactive columns against the full KKT conditions."""
    scale=np.mean(np.diag(c))
    reward=np.zeros(len(c)) if expected_over_aversion is None else expected_over_aversion/scale
    c=c/scale
    ids=np.argsort(np.diag(c)/2-reward)[:24]
    start=np.full(len(ids),1/len(ids))
    for _ in range(80):
        sub=c[np.ix_(ids,ids)]
        r=minimize(lambda w: w@sub@w/2-w@reward[ids],start,jac=lambda w: sub@w-reward[ids],
            bounds=[(0,1)]*len(ids),constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(len(w)))],
            method='SLSQP',options=dict(ftol=1e-11,maxiter=500))
        if not r.success: raise RuntimeError(r.message)
        w=np.zeros(len(c));w[ids]=r.x
        g=c@w-reward
        if w@g-g.min()<2e-5: return w
        keep=np.flatnonzero(w>1e-7)
        ids=np.union1d(keep,np.argsort(g)[:24])
        start=w[ids]/w[ids].sum()
    raise RuntimeError('GMV did not pass KKT tolerance')

def hrp(c, method="average"):
    sd=np.sqrt(c.diagonal())
    corr=np.clip(c/np.outer(sd,sd),-1,1)
    ids=leaves_list(linkage(squareform(np.sqrt((1-corr)/2),checks=False),method=method))
    w=np.ones(len(c))
    def risk(i):
        v=1/c.diagonal()[i];v/=sum(v)
        return v@c[np.ix_(i,i)]@v
    def split(i):
        if len(i)<2:return
        a,b=np.split(i,[len(i)//2]); va,vb=risk(a),risk(b)
        w[a]*=vb/(va+vb);w[b]*=va/(va+vb)
        split(a);split(b)
    split(ids)
    return w

def main():
    p=pd.read_csv(D/'us_prices.csv.gz',index_col=0,parse_dates=True)
    dates=pd.read_csv(D/'etfs.csv',index_col=0,parse_dates=True).loc['2015':'2017-11-30'].index
    names=sorted(set(p)&set(pd.read_csv(D/'russell2015.csv').Ticker))
    p=p.reindex(index=dates,columns=np.random.default_rng(115).permutation(names))
    ret=p.pct_change(fill_method=None)
    marked=p.ffill().pct_change(fill_method=None)
    rows=[]; days=[]; pos={}; old={}
    live=dates[dates>='2016-07-01']
    for _,period in pd.Series(live,index=live).groupby(live.to_period('Q')):
        i=dates.get_loc(period.iloc[0])
        past=ret.iloc[i-253:i-1]
        ok=past.notna().all() & (past.std()>.0001) & (past.abs().max()<.8)
        for n in [100,500,1000,2000]:
            names=past.columns[ok][:n]
            assert len(names)==n
            fwd=marked.loc[period,names].to_numpy()
            for t in [20,60,252]:
                x=past[names].tail(t).to_numpy()
                c=np.cov(x,rowvar=False)
                lw=LedoitWolf().fit(x).covariance_
                for method,C in [('GMV',c),('MeanVariance',c),('LW',lw),('HRP',c)]:
                    key=(n,t,method)
                    w=hrp(C) if method=='HRP' else gmv(C,x.mean(axis=0)/5 if method=='MeanVariance' else None)
                    assert abs(w.sum()-1)<1e-6 and w.min()>-1e-7
                    target=pd.Series(w,index=names)
                    trade=target.subtract(pos.get(key,pd.Series(dtype=float)),fill_value=0).abs().sum()
                    change=target.subtract(old[key],fill_value=0).abs().sum() if key in old else np.nan
                    path=np.vstack([np.ones(n),(1+fwd).cumprod(axis=0)])*w
                    nav=path.sum(axis=1); realized=nav[1:]/nav[:-1]-1
                    net=realized.copy();net[0]=(1+net[0])*(1-.0005*trade)-1
                    forecast=np.sqrt(w@C@w*252); actual=realized.std(ddof=1)*np.sqrt(252)
                    rows.append(dict(n=n,t=t,method=method,first=period.iloc[0],train_end=past.index[-1],
                        forecast=forecast,realized=actual,error=forecast-actual,abs_error=abs(forecast-actual),
                        l1=change,turnover=trade/2,fees=.0005*trade,days=len(net),
                        max_weight=w.max(),stale_weight_max=(p.loc[period,names].isna().to_numpy()*path[1:]/nav[1:,None]).sum(axis=1).max()))
                    days.extend(zip([n]*len(net),[t]*len(net),[method]*len(net),period,net))
                    pos[key]=pd.Series(path[-1]/nav[-1],index=names);old[key]=target
    block=pd.DataFrame(rows);block.to_csv(O/'stock_blocks.csv',index=False)
    daily=pd.DataFrame(days,columns=['n','t','method','date','net'])
    daily.to_csv(O/'stock_daily.csv.gz',index=False)
    group=['n','t','method']
    summary=block.groupby(group)[['abs_error','error','l1','turnover','fees','max_weight','stale_weight_max']].mean()
    summary['vol']=daily.groupby(group).net.std()*np.sqrt(252)
    summary.to_csv(O/'stocks.csv')

if __name__=='__main__':main()
