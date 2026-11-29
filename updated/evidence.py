"""Matched forecast comparisons, paired-universe contrasts and publication figures."""
from study import ROOT,OUT,PERIODS,etf,gfc,save
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def risk_panel():
    weights=pd.read_csv(OUT/'exp1_weights.csv',parse_dates=['date','train_end'])
    daily=pd.read_csv(OUT/'exp1_daily.csv',parse_dates=['date'])
    rows=[]
    for (period,method,allocation),group in weights.groupby(['period','method','mode']):
        base=daily.query('period==@period and method==@method and mode==@allocation').set_index('date')
        for calibration in ['frozen','rolling']:
            segments=[]
            for j,(_,row) in enumerate(group.iterrows()):
                end=group.iloc[j+1].date if j+1<len(group) else base.index.max()+pd.Timedelta(days=1)
                days=base.index[(base.index>=row.date)&(base.index<end)]
                w=row[etf.columns].to_numpy(dtype=float)
                p=etf.index.get_loc(row.date if calibration=='rolling' else group.iloc[0].date)
                x=etf.iloc[p-253:p-1].to_numpy()
                r=etf.loc[days].to_numpy()
                path=np.vstack([np.ones(len(w)),np.cumprod(1+r,axis=0)])[:-1]*w
                actual=path/path.sum(axis=1)[:,None]
                loss=-(r*actual).sum(axis=1)
                assert np.allclose(loss,-base.loc[days,'gross'])
                past=-(x@actual.T)
                var=np.quantile(past,.95,axis=0)
                tail=past>=var
                es=(past*tail).sum(axis=0)/tail.sum(axis=0)
                segments.append(pd.DataFrame(dict(loss=loss,var=var,es=es,stress=(-gfc.to_numpy()@actual.T).max(axis=0))))
            s=pd.concat(segments)
            exceed=s.loss>s['var']
            rows.append(dict(period=period,method=method,allocation=allocation,calibration=calibration,days=len(s),
                 hits=exceed.sum(),var_rate=exceed.mean(),mean_var=s['var'].mean(),tail_real=s.loss[exceed].mean(),
                 tail_pred_es=s.es[exceed].mean(),tail_gap=(s.loss-s.es)[exceed].mean(),
                 mean_stress=s.stress.mean(),stress_hits=(s.loss>s.stress).sum(),
                 quantile_loss=np.mean((.95-(s.loss<s['var']).astype(float))*(s.loss-s['var']))))
    save(rows,'exp1_matched_risk')

def paired():
    d=pd.read_csv(OUT/'exp2_scores.csv')
    rows=[]
    for (method,period,window),g in d.groupby(['method','period','window']):
        full=g[g.n==49].iloc[0]
        for draw,h in g[g.n<49].groupby('draw'):
            small,mid=h.sort_values('n').itertuples(index=False)
            for a,b in [(small,mid),(mid,full)]:
                rows.append(dict(method=method,period=period,window=window,draw=draw,step=f'{a.n}-{b.n}',
                                 delta_vol=b.vol-a.vol,delta_mdd=b.mdd-a.mdd,delta_fee=b.fee_sum-a.fee_sum))
    save(rows,'exp2_paired')

def figures():
    figdir=OUT.parent/'figures'
    figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'figure.dpi':150})
    d=pd.read_csv(OUT/'exp1_daily.csv',parse_dates=['date']).query('method=="GMV" and mode=="frozen"')
    fig,axs=plt.subplots(2,1,figsize=(9,6),layout='constrained')
    for ax,period in zip(axs,['covid','hikes']):
        s=d[d.period==period]
        ax.plot(s.date,-100*s.gross,color='#263647',lw=.9,label='Realized daily loss')
        ax.plot(s.date,100*s.var95,color='#bf4f23',label='Historical VaR 95%')
        ax.plot(s.date,100*s.stress,color='#12736c',label='2008 stress loss')
        ax.set(ylabel='Loss (%)',title=period.upper())
    axs[0].legend(ncol=3,fontsize=8)
    fig.savefig(figdir/'shock-risk.png');plt.close(fig)
    r=pd.read_csv(OUT/'exp2_scores.csv').query('period=="full"')
    fig,axs=plt.subplots(1,3,figsize=(11,3.8),sharey=True,layout='constrained')
    for ax,window in zip(axs,[20,60,252]):
        for method,g in r[r.window==window].groupby('method'):
            q=g.groupby('n').vol
            ax.plot([10,30,49],q.mean()*100,marker='o',label=method)
        ax.set(xticks=[10,30,49],xlabel='Industries',title=f'{window}-day estimate')
    axs[0].set_ylabel('Mean out-of-sample vol (% p.a.)')
    axs[-1].legend(fontsize=7)
    fig.savefig(figdir/'industry-vol.png');plt.close(fig)
    r=pd.read_csv(OUT/'exp3_scores.csv').query('period=="full" and kind!="mixed"')
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for method,g in r.groupby('method'):
        for ax,col,scale in zip(axs,['vol','beta_SPY'],[100,1]):
            ax.plot(g.added+8,g[col]*scale,marker='o',label=method)
            ax.set(xlabel='Products incl. exact SPY copies',xticks=[8,12,24])
    axs[0].set_ylabel('Portfolio vol (% p.a.)');axs[1].set_ylabel('Realized SPY factor beta')
    axs[1].legend(fontsize=8)
    fig.savefig(figdir/'token-exposure.png');plt.close(fig)

if __name__=='__main__':
    risk_panel()
    paired()
    figures()
