"""Offline, chronological portfolio experiments on the included data."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list, cut_tree
from scipy.spatial.distance import squareform
from scipy.optimize import minimize, linprog
from sklearn.covariance import LedoitWolf
from scipy import sparse

ROOT=Path(__file__).resolve().parent
from periods import ASOF, DEST, periods
OUT=DEST/'results'
OUT.mkdir(exist_ok=True, parents=True)
FEE=.0005
def read(name):
    return pd.read_csv(ROOT/'data'/f'{name}.csv',index_col=0,parse_dates=True)
etf=read('etf_adjusted_close').pct_change(fill_method=None).dropna()
industries=read('ff49_returns')
gfc=read('gfc_stress_returns')
etf=etf.loc[:ASOF]
industries=industries.loc[:ASOF]
assert etf.index.intersection(industries.index).equals(industries.index[1:len(etf)+1])
PERIODS=periods(etf.index)
INDUSTRY_PERIODS=periods(industries.index)

def solve(cov):
    n=len(cov)
    if n==1: return np.ones(1)
    c=cov/np.mean(np.diag(cov))
    res=minimize(lambda w: .5*w@c@w,np.ones(n)/n,jac=lambda w:c@w,
        bounds=[(0,1)]*n,constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(n))],
        method='SLSQP',options={'ftol':1e-10,'maxiter':300})
    if not res.success: raise RuntimeError(res.message)
    return res.x

def geometry(cov):
    sd=np.sqrt(np.diag(cov))
    corr=np.clip(cov/np.outer(sd,sd),-1,1)
    dist=np.sqrt(np.maximum(0,(1-corr)/2))
    return linkage(squareform(dist,checks=False),method='average')

def allocate(x,method):
    cov=np.cov(x,rowvar=False)
    n=len(cov)
    if method=='GMV': return solve(cov)
    if method=='LW': return solve(LedoitWolf().fit(x).covariance_)
    if method=='RMT':
        sd=np.sqrt(np.diag(cov))
        vals,vec=np.linalg.eigh(cov/np.outer(sd,sd))
        noise=vals<=(1+np.sqrt(n/(len(x)-1)))**2
        vals[noise]=vals[noise].mean()
        corr=(vec*vals)@vec.T
        scale=sd/np.sqrt(np.diag(corr))
        return solve(corr*np.outer(scale,scale))
    if method=='minCVaR':
        # Rockafellar-Uryasev LP, loss in daily return units
        t=len(x)
        mat=sparse.hstack([-x,-np.ones((t,1)),-sparse.eye(t)])
        res=linprog(np.r_[np.zeros(n),1,np.ones(t)/(.05*t)],A_ub=mat,b_ub=np.zeros(t),
                    A_eq=[np.r_[np.ones(n),0,np.zeros(t)]],b_eq=[1],
                    bounds=[(0,1)]*n+[(None,None)]+[(0,None)]*t,method='highs')
        if not res.success: raise RuntimeError(res.message)
        return res.x[:n]
    tree=geometry(cov)
    if method=='NCO':
        labels=cut_tree(tree,n_clusters=max(2,int(np.sqrt(n)))).ravel()
        groups=np.unique(labels)
        inner=np.zeros((n,len(groups)))
        for g in groups:
            ids=np.flatnonzero(labels==g)
            inner[ids,g]=solve(cov[np.ix_(ids,ids)])
        return inner@solve(inner.T@cov@inner)
    assert method=='HRP'
    w=np.ones(n)
    def cluster_var(idx):
        c=cov[np.ix_(idx,idx)]
        a=1/np.diag(c)
        a/=a.sum()
        return a@c@a
    def split(idx):
        if len(idx)<2: return
        a,b=np.array_split(idx,[len(idx)//2])
        v1,v2=cluster_var(a),cluster_var(b)
        w[a]*=v2/(v1+v2)
        w[b]*=v1/(v1+v2)
        split(a)
        split(b)
    split(leaves_list(tree))
    return w

def run(frame,method,start,end,window=252,freq='M',frozen=False,custom=None,risk=False):
    dates=frame.index
    positions=np.flatnonzero((dates>=start)&(dates<=end))
    groups=dates[positions].to_period(freq)
    blocks=np.split(positions,np.flatnonzero(groups[1:]!=groups[:-1])+1)
    values=frame.to_numpy()
    prev=np.zeros(frame.shape[1])
    old=None
    rows=[]
    fits=[]
    for pos in blocks:
        t=pos[0]
        # Skip the immediately preceding close to allow execution at that close.
        anchor=positions[0] if frozen else t
        x=values[anchor-1-window:anchor-1]
        assert len(x)==window and dates[anchor-2]<dates[t-1]<dates[t]
        w=custom(x,method) if custom else allocate(x,method)
        assert np.isclose(w.sum(),1) and w.min()>-1e-8
        traded=np.abs(w-prev).sum()
        fits.append(dict(date=dates[t],train_end=dates[anchor-2],l1_change=np.nan if old is None else np.abs(w-old).sum(),traded=traded,
                         **dict(zip(frame.columns,w))))
        # Holdings drift from target between rebalances.
        path=np.vstack([np.ones(len(w)),(1+values[pos]).cumprod(axis=0)])*w
        nav=path.sum(axis=1)
        gross=nav[1:]/nav[:-1]-1
        fee=np.zeros(len(pos))
        fee[0]=FEE*traded
        daily=pd.DataFrame(dict(net=(1-fee)*(1+gross)-1,gross=gross,fee=fee),index=dates[pos])
        if risk:
            actual_weights=path[:-1]/nav[:-1,None]
            losses=-(x@actual_weights.T)
            var=np.quantile(losses,.95,axis=0)
            daily['var95']=var
            daily['es95']=np.where(losses>=var,losses,0).sum(axis=0)/(losses>=var).sum(axis=0)
            daily['train_worst']=losses.max(axis=0)
            daily['stress']=(-gfc.to_numpy()@actual_weights.T).max(axis=0)
            daily['forecast_vol']=losses.std(axis=0,ddof=1)*np.sqrt(252)
        rows.append(daily)
        prev=path[-1]/nav[-1]
        old=w.copy()
    return pd.concat(rows),pd.DataFrame(fits)

def metrics(d):
    nav=np.r_[1,(1+d.net).cumprod()]
    return dict(days=len(d),net_return=nav[-1]-1,vol=d.net.std()*np.sqrt(252),
                mdd=(nav/np.maximum.accumulate(nav)-1).min(),fee_sum=d.fee.sum(),worst_day=d.net.min())

def save(rows,name):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')

def exp1():
    scores=[]; details=[]; fits=[]
    for (period,(start,end)),method,mode in product(PERIODS.items(),['GMV','HRP','NCO','minCVaR'],['frozen','rolling']):
        tags=dict(period=period,method=method,mode=mode)
        d,f=run(etf,method,start,end,frozen=mode=='frozen',risk=True)
        loss=-d.gross
        hit=loss>d.var95
        scores.append(dict(**tags,**metrics(d),var_hits=hit.sum(),breach_rate=hit.mean(),
            mean_var=d.var95.mean(),mean_es=d.es95.mean(),tail_gap=(loss-d.es95)[hit].mean(),
            stress_hits=(loss>d.stress).sum(),max_loss=loss.max(),mean_stress=d.stress.mean(),
            forecast_vol=np.sqrt((d.forecast_vol**2).mean()),vol_gap=d.gross.std()*np.sqrt(252)-np.sqrt((d.forecast_vol**2).mean())))
        details.append(d.rename_axis('date').reset_index().assign(**tags))
        fits.append(f.assign(**tags))
    save(scores,'exp1_summary')
    save(pd.concat(details),'exp1_daily')
    save(pd.concat(fits),'exp1_weights')

def exp2():
    scores=[]; diagnostics=[]; membership=[]
    for draw in range(12):
        order=np.random.default_rng(117+draw).permutation(industries.columns)
        for n in [10,30,49]:
            if n==49 and draw: continue
            frame=industries[sorted(order[:n])]
            membership.append(dict(draw=draw,n=n,industries='|'.join(frame.columns)))
            for window in [20,60,252]:
                tags=dict(draw=draw,n=n,window=window)
                for method in ['GMV','LW','RMT','HRP','NCO']:
                    d,f=run(frame,method,*INDUSTRY_PERIODS['full'],window=window,freq='Q')
                    if method=='GMV':
                        for row in f.itertuples():
                            block=frame.loc[:row.train_end].tail(window)
                            cov=block.cov()
                            rank=np.linalg.matrix_rank(cov)
                            diagnostics.append(dict(**tags,date=row.date,rank=rank,condition=np.inf if rank<n else np.linalg.cond(cov)))
                    for period,(a,b) in INDUSTRY_PERIODS.items():
                        h=f[f.date.between(a,b)]
                        scores.append(dict(**tags,method=method,period=period,**metrics(d.loc[a:b]),
                                           mean_target_l1=h.l1_change.mean()))
    save(scores,'exp2_scores')
    save(diagnostics,'exp2_matrix')
    save(membership,'exp2_samples')

def scenario(count,te,idio,kind):
    frame=etf.copy()
    # Stable shocks by asset index across all scenarios, even as count increases.
    for j in range(count):
        rng=np.random.default_rng(7200+j)
        token=kind=='copies' or j%2==0
        if token:
            frame[f'token{j}']=etf.SPY+te*rng.normal(size=len(etf))/np.sqrt(252)
        else:
            frame[f'new{j}']=.6*etf.SPY+.3*etf.IEF+.1*etf.GLD+idio*rng.normal(size=len(etf))/np.sqrt(252)
    return frame

def basket(frame):
    names=frame.columns
    classes=np.array(['bond' if k in ['TLT','IEF'] else 'commodity' if k in ['GLD','DBC'] else 'mixed' if k.startswith('new') else 'equity' for k in names])
    # Fractional class membership avoids creating a separate bucket for mixed payoffs.
    beta=np.zeros((3,len(names)))
    for i,label in enumerate(classes):
        beta[:,i]=[.6,.3,.1] if label=='mixed' else np.eye(3)[:,['equity','bond','commodity'].index(label)]
    equal=np.ones(len(names))/len(names)
    factors=[names.get_loc(k) for k in ['SPY','IEF','GLD']]
    def weights(x,method):
        if method=='equal': return equal
        if method=='basket':
            # 1/3 capital per sleeve, with mixed claims assigned to equity sleeve by dominant exposure.
            group=np.where(classes=='mixed','equity',classes)
            return np.array([1/(3*sum(group==g)) for g in group])
        if method=='limits':
            # Constrain cumulative direct SPY-linked exposure, and estimated market beta.
            direct=np.array([1 if k=='SPY' or k.startswith('token') else .6 if k.startswith('new') else 0 for k in names])
            design=np.c_[np.ones(len(x)),x[:,factors]]
            market_beta=np.linalg.lstsq(design,x,rcond=None)[0][1]
            A=np.vstack([direct,market_beta,beta[0]])
            caps=np.array([.25,.55,.50])
            res=minimize(lambda w:.5*np.sum((w-equal)**2),equal,jac=lambda w:w-equal,
                constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(len(w))),
                             dict(type='ineq',fun=lambda w:caps-A@w,jac=lambda w:-A)],
                bounds=[(0,1)]*len(equal),method='SLSQP',options=dict(ftol=1e-11))
            if not res.success or np.max(A@res.x-caps)>1e-7: raise RuntimeError('exposure limit')
            return res.x
        return allocate(x,method)
    return weights

def exp3():
    scores=[]; diag=[]; simulated={}
    scenarios=[(0,0,0,'base'),(4,0,0,'copies'),(16,0,0,'copies')]
    scenarios+=list(product([4,16],[0,.03],[.02,.12],['mixed']))
    for count,te,idio,kind in scenarios:
        tags=dict(added=count,tracking=te,idio=idio,kind=kind)
        frame=scenario(count,te,idio,kind)
        for name in frame.columns[len(etf.columns):]:
            sigma=te if name.startswith('token') else idio
            simulated[f'{name}_annual_noise_{sigma:.2f}']=frame[name]
        for period,(a,b) in PERIODS.items():
            part=frame.loc[a:b]
            eig=np.maximum(np.linalg.eigvalsh(part.corr()),0)
            p=eig[eig>1e-12]/eig.sum()
            diag.append(dict(**tags,period=period,products=len(eig),pc1=p.max(),effective_rank=np.exp(-p@np.log(p))))
        for method in ['equal','basket','HRP','NCO','limits']:
            d,f=run(frame,method,*PERIODS['full'],custom=basket(frame))
            for period,(a,b) in PERIODS.items():
                part=d.loc[a:b]
                factors=frame.loc[a:b,['SPY','IEF','GLD']]
                design=np.c_[np.ones(len(part)),factors]
                coef=np.linalg.lstsq(design,part.gross,rcond=None)[0]
                residual=part.gross-design@coef
                scores.append(dict(**tags,method=method,period=period,**metrics(part),beta_SPY=coef[1],
                        beta_IEF=coef[2],beta_GLD=coef[3],factor_r2=1-residual.var()/part.gross.var(),
                        residual_vol=residual.std()*np.sqrt(252)))
    save(scores,'exp3_scores')
    save(diag,'exp3_pca')
    pd.DataFrame(simulated).to_csv(OUT/'simulated_returns.csv.gz',index_label='date',float_format='%.10g',compression=dict(method='gzip',mtime=0))

if __name__=='__main__':
    exp1()
    exp2()
    exp3()
