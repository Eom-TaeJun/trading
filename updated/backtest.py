"""Offline signal backtests and a synthetic option hedging replay."""
from pathlib import Path
from math import erf, exp, log, sqrt
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
from periods import DEST, ASOF, periods
OUT = DEST/'desk_results'
FEE = 0.0005


def load(name):
    df = pd.read_csv(BASE/'data'/name, index_col='date', parse_dates=True)
    assert df.index.is_unique and df.index.is_monotonic_increasing and np.isfinite(df).all().all()
    return df.loc[:ASOF]


def signals(frame, strategy):
    if strategy == 'momentum':
        # At signal close s, omit latest 21 daily returns from trailing 252.
        score = np.expm1(np.log1p(frame).rolling(231).sum().shift(21))
        return score, score.rank(axis=1, ascending=False, method='first').le(10)/10
    if strategy == 'trend':
        index = (1+frame).cumprod()
        score = index/index.rolling(200).mean()-1
        return score, score.gt(0)/len(frame.columns)
    equal = pd.DataFrame(1/len(frame.columns), index=frame.index, columns=frame.columns)
    return equal*0, equal


def backtest(frame, strategy):
    scores, targets = signals(frame, strategy)
    cash = 1.
    held = np.zeros(frame.shape[1])  # dollar values, initial account = 1
    prev_month = None
    daily, orders = [], []
    for t in np.flatnonzero(frame.index.year >= 2019):
        date = frame.index[t]
        before = cash+held.sum()
        fee = traded = 0.
        if prev_month != date.month:
            w = targets.iloc[t-2].to_numpy()
            assert scores.iloc[t-2].notna().all() and w.sum()<=1+1e-12
            # Target weights are fractions of NAV after both sides' fees.
            after = before
            for _ in range(10):
                after = before-FEE*np.abs(w*after-held).sum()
            order = w*after-held
            traded = np.abs(order).sum()
            fee = FEE*traded
            cash -= order.sum()+fee
            held += order
            assert np.isclose(cash+held.sum(),before-fee) and cash>=-1e-12
            for asset, score, target, value in zip(frame.columns,scores.iloc[t-2],w,order):
                orders.append(dict(strategy=strategy, signal_date=frame.index[t-2],
                    fill_date=frame.index[t-1], first_return=date, asset=asset, score=score,
                    target_weight=target, signed_trade=value, fee=FEE*abs(value)))
        held *= 1+frame.iloc[t].to_numpy()
        nav = cash+held.sum()
        daily.append(dict(strategy=strategy,date=date,nav=nav,net=nav/before-1,
                          fee=fee,turnover=traded/before,cash_weight=cash/nav))
        prev_month = date.month
    return pd.DataFrame(daily),pd.DataFrame(orders)


def summarize(path):
    records = []
    for strategy, frame in path.groupby('strategy'):
        for period,(a,b) in periods(pd.DatetimeIndex(frame.date)).items():
            d = frame.set_index('date').loc[a:b]
            nav = np.r_[1,(1+d.net).cumprod()]
            assert np.allclose(nav[1:]/nav[1],d.nav/d.nav.iloc[0])
            records.append(dict(strategy=strategy,period=period,days=len(d),net_return=nav[-1]-1,
                cagr=nav[-1]**(252/len(d))-1,vol=d.net.std()*sqrt(252),
                sharpe_zero_rf=d.net.mean()/d.net.std()*sqrt(252),
                mdd=(nav/np.maximum.accumulate(nav)-1).min(),turnover=d.turnover.sum()))
    return pd.DataFrame(records)


def call(spot,strike,tau,sigma):
    d1=(log(spot/strike)+sigma**2*tau/2)/(sigma*sqrt(tau))
    d2=d1-sigma*sqrt(tau)
    cdf=lambda x: (1+erf(x/sqrt(2)))/2
    return spot*cdf(d1)-strike*cdf(d2),cdf(d1)


def hedge_replay(prices):
    rows, ledger=[],[]
    live=prices.loc['2019':]
    for key,month in live.groupby(live.index.to_period('M')):
        if key == live.index[-1].to_period('M'):
            continue  # avoid settling a partial contract at the data cutoff
        # One nonoverlapping contract per month on normalized total-return proxy.
        spot=(100*month/month.iloc[0]).to_numpy()
        days=len(spot)-1
        sigma=prices.pct_change().loc[:month.index[0]].iloc[:-1].tail(60).std()*sqrt(252)
        premium,delta=call(100,100,days/252,sigma)
        payoff=max(spot[-1]-100,0)
        for rule in ['naked','daily_delta','weekly_delta']:
            cash=premium
            shares=fees=0.
            for j,s in enumerate(spot):
                target=shares
                if j==days or rule=='naked':
                    target=0.
                elif j==0:
                    target=delta
                elif rule=='daily_delta' or j%5==0:
                    # One-close delay: prior spot observed, remaining term at execution known.
                    _,target=call(spot[j-1],100,(days-j)/252,sigma)
                order=target-shares
                fee=abs(order)*s*FEE
                cash-=order*s+fee
                fees+=fee
                shares=target
                ledger.append(dict(start=month.index[0],date=month.index[j],rule=rule,spot=s,
                    order=order,shares=shares,fee=fee,cash_before_settlement=cash))
            pnl=cash-payoff
            if rule=='naked':
                assert np.isclose(pnl,premium-payoff)
            rows.append(dict(start=month.index[0],expiry=month.index[-1],rule=rule,sigma=sigma,
                premium=premium,payoff=payoff,fees=fees,pnl_per_100=pnl))
    return pd.DataFrame(rows),pd.DataFrame(ledger)


def main():
    OUT.mkdir(exist_ok=True)
    prices=load('etf_adjusted_close.csv')
    ff=load('ff49_returns.csv')
    etf=prices.pct_change().dropna()
    paths,orders=[],[]
    for frame,name in [(ff,'momentum'),(ff,'industry_equal'),(etf,'trend'),(etf,'etf_equal')]:
        d,o=backtest(frame,name)
        paths.append(d); orders.append(o)
    daily=pd.concat(paths)
    blotter=pd.concat(orders)
    stats=summarize(daily)
    assert (blotter.signal_date<blotter.fill_date).all() and (blotter.fill_date<blotter.first_return).all()
    costs=blotter.groupby(['strategy','first_return']).fee.sum()
    booked=daily.set_index(['strategy','date']).fee.reindex(costs.index)
    assert np.allclose(costs,booked)
    options,hedges=hedge_replay(prices.SPY)
    risk=options.groupby('rule').pnl_per_100.agg(['count','mean','std','min','max']).reset_index()
    for name,df in [('daily',daily),('orders',blotter),('summary',stats),
                    ('option_contracts',options),('hedge_trades',hedges),('hedge_summary',risk)]:
        df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True,layout='constrained')
    for ax,names in zip(axes,[['momentum','industry_equal'],['trend','etf_equal']]):
        for name in names:
            d=daily[daily.strategy==name]
            ax.plot(d.date,d.nav,label=name)
        ax.legend(); ax.set_ylabel('Net wealth (initial = 1)')
        ax.grid(alpha=.25)
    fig.savefig(OUT/'wealth.png',dpi=160)
    plt.close(fig)
    print(stats.query('period=="full"').round(3).to_string(index=False))
    print(risk.round(3).to_string(index=False))

if __name__=='__main__':
    main()
