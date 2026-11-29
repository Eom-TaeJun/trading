from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent
D=ROOT/'data'; O=ROOT/'results'

def load(name):
    return pd.read_csv(D/name,index_col=0,parse_dates=True).sort_index()

def tape(name):
    return load(name+'.csv').adj

def stats(c):
    return np.array([np.sqrt(252*c[0,0]),c[0,1]/c[1,1],c[0,1]/np.sqrt(c[0,0]*c[1,1])])

def ipo():
    p=load('ipo_prices.csv.gz')
    market=load('core.csv').SPY.pct_change(fill_method=None)
    ipo_map={
        'WDAY':('2012-10-12',['CRM','ORCL']), 'HUBS':('2014-10-09',['CRM','ADBE']),
        'SHOP':('2015-05-21',['EBAY','AMZN']), 'SQ':('2015-11-19',['V','MA']),
        'TEAM':('2015-12-10',['CRM','ADBE']), 'TWLO':('2016-06-23',['CRM','ORCL']),
        'SNAP':('2017-03-02',['FB','GOOGL'])}
    rows=[]
    for sym,(start,peers) in ipo_map.items():
        # Moments of individual listed peers, not their diversified basket.
        prior=np.mean([pd.concat([p[k].pct_change(fill_method=None),market],axis=1).loc[:start].iloc[:-1].dropna().tail(252).cov().values for k in peers],axis=0)
        actual=pd.concat([p[sym].loc[start:].pct_change(fill_method=None),market],axis=1).dropna()
        for t in [5,10,20]:
            x=actual.iloc[:t];future=actual.iloc[t:t+60]
            assert len(future)==60
            c=x.cov().values
            for method,est in [('sample',c),('peer',(t*c+20*prior)/(t+20))]:
                for metric,pred,real in zip(['vol','beta','corr'],stats(est),stats(future.cov().values)):
                    rows.append(dict(ipo=sym,peers='|'.join(peers),n=t,metric=metric,method=method,
                        train_end=x.index[-1],oos_start=future.index[0],oos_end=future.index[-1],
                        prediction=pred,real=real,abs_error=abs(real-pred)))
    out=pd.DataFrame(rows);out.to_csv(O/'ipo_cases.csv',index=False)
    out.groupby(['n','metric','method']).abs_error.mean().unstack().to_csv(O/'ipo_mae.csv')

def design(names):
    # Published initial rounded base weights. Decimal contract detail in terms.csv.
    return pd.Series([.0834 if s in ['ZSEP','ZOCT','ZNOV','ZDEK'] else .0833 for s in names],index=names)

def execute(prices,w):
    shares=np.zeros(len(w));cash=1.;ledger=[];day=[]
    for i,(date,px) in enumerate(prices.iterrows()):
        px=px.to_numpy()
        before=cash+shares@px
        if i==0 or (date.quarter!=prices.index[i-1].quarter):
            nav=before
            for _ in range(6):nav=before-.0005*np.abs(w*nav-shares*px).sum()
            trades=w*nav-shares*px
            cash-=trades.sum()+.0005*np.abs(trades).sum()
            shares+=trades/px
            for k,v in zip(prices.columns,trades):ledger.append([date,k,v,abs(v)*.0005])
        day.append(cash+shares@px)
    return pd.Series(day,index=prices.index),pd.DataFrame(ledger,columns=['date','asset','trade','cost'])

def basket():
    names=list(pd.read_csv(D/'terms.csv').ticker.unique())
    assert len(names)==12
    etfs=load('core.csv')
    # Use all common consecutive trading sessions, not stale quotes.
    panel=pd.concat({s:tape(s) for s in names},axis=1).join(etfs.SPY).dropna()
    assert panel.index.equals(etfs.loc[panel.index[0]:panel.index[-1]].index)
    paths={}; rows=[]
    for label,cols,weights in [('direct',names,np.ones(12)/12),('wrapper',names,np.ones(12)/12)]+[(s,[s],np.ones(1)) for s in ['SPY']+names]:
        nav,ledger=execute(panel[cols],weights)
        if label=='wrapper':assert np.allclose(nav,paths['direct'])
        ledger=ledger[ledger.trade.abs()>1e-10]
        paths[label]=nav
        ret=nav.pct_change();spy=panel.SPY.pct_change()
        rows.append(dict(name=label,first=nav.index[0],end=nav.index[-1],sessions=len(nav)-1,
            net=nav.iloc[-1]-1,mdd=(nav/np.maximum.accumulate(np.r_[1,nav])[1:]-1).min(),vol=ret.std()*np.sqrt(252),
            up_capture=ret[spy>0].mean()/spy[spy>0].mean(),down_capture=ret[spy<0].mean()/spy[spy<0].mean(),
            underlying_cost=ledger.cost.sum(),underlying_orders=len(ledger),investor_orders=1 if label=='wrapper' else len(ledger)))
    pd.DataFrame(paths).to_csv(O/'basket_nav.csv');pd.DataFrame(rows).to_csv(O/'basket.csv',index=False)
    launch=panel.loc['2026-11-17':]
    nav,_=execute(launch[names],design(names).values)
    nav.to_csv(O/'post_launch_proxy.csv')
    # Terminal protection applies only at outcome endpoints; sensitivity under hypothetical shocks.
    terms=pd.read_csv(D/'terms.csv')
    for shock in [-.2,.04,.15]:
        terms[f'terminal_gross_at_{shock}']=np.clip(shock,0,terms.gross_cap)
    terms.to_csv(O/'buffer_contracts.csv',index=False)

def proxy():
    p=load('proxy_prices.csv').pct_change(fill_method=None).dropna()
    y=p.pop('VBR')
    train=p.index<'2025'; x=p.loc[train].values;target=y.loc[train].values
    fit=minimize(lambda w:1e4*np.mean((x@w-target)**2),np.ones(x.shape[1])/x.shape[1],
                 bounds=[(0,1)]*x.shape[1],constraints=[dict(type='eq',fun=lambda w:w.sum()-1)],tol=1e-12)
    assert fit.success
    pd.Series(fit.x,index=p.columns).to_csv(O/'proxy_weights.csv')
    test=p.loc[~train]@fit.x
    pd.DataFrame(dict(proxy=test,value=y.loc[test.index],market=p.loc[test.index,'SPY'])).to_csv(O/'proxy_oos.csv')

if __name__=='__main__':ipo();basket();proxy()
