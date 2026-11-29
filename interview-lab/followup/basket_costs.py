"""Descriptive post-launch changes and quoted cost benchmarks, with no assumed fee."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/'data'
symbols = 'ZJAN ZFEB ZMAR ZAPR ZMAY ZJUN ZJUL ZAUG ZSEP ZOCT ZNOV ZDEK'.split()
# Eight months at 8.33%, four at 8.34%, from Ondo's launch notice.
w = pd.Series([.0833]*8+[.0834]*4,index=symbols)
assert np.isclose(w.sum(),1)
quotes = pd.read_csv(HERE/'issuer_spreads.csv').set_index('ticker').loc[symbols]
quotes['target_weight'] = w
quotes['weighted_full_bp'] = quotes.median_30d_full_spread_pct*100*w
assert quotes.index.is_unique and quotes.notna().all().all()
quotes.to_csv(HERE/'spread_contributions.csv')
# Published constituent rates, retrieved 2026-11-29, from docs.ondo.finance/ondo-stocks/fees-and-taxes.
mint_bp, redeem_bp = 0., 5.
full_spread_bp = quotes.weighted_full_bp.sum()
pd.Series({
    'weighted_full_spread_benchmark_bp': full_spread_bp,
    'midpoint_to_quote_benchmark_bp': full_spread_bp/2,
    'published_constituent_mint_bp': mint_bp,
    'published_constituent_redeem_bp': redeem_bp,
    'round_trip_headroom_before_other_token_costs_bp': full_spread_bp-mint_bp-redeem_bp,
    'realized_net_saving_bp': np.nan,
}, name='value').to_csv(HERE/'cost_benchmarks.csv')
prices = pd.concat({s:pd.read_csv(DATA/f'{s}.csv',index_col='date').adj for s in symbols},axis=1).sort_index().loc['2026-11-17':].dropna()
assert prices.index[0]=='2026-11-17'
holdings = prices.div(prices.iloc[0])*w
basket = holdings.sum(axis=1)
weights = holdings.div(basket,axis=0)
drift = weights.subtract(w,axis=1)
drift.to_csv(HERE/'weight_drift.csv')
token = pd.read_csv(HERE/'token_usd.csv',index_col='date')
series = pd.concat([basket.rename('underlying_relative'),(token.close/token.close.iloc[0]).rename('token_relative'),token.reported_volume_usd],axis=1)
series.to_csv(HERE/'launch_comparison.csv')
print('full spread bp',quotes.weighted_full_bp.sum(),'gross change',basket.iloc[-1]-1,'token return',series.token_relative.loc[basket.index[-1]]-1,'one way drift',drift.iloc[-1].abs().sum()/2)
fig, ax = plt.subplots(figsize=(8,4))
ax.bar(quotes.index,quotes.median_30d_full_spread_pct*100,color='#247670')
ax.axhline(quotes.weighted_full_bp.sum(),color='#aa4422',label='Target-weighted mean')
ax.set(ylabel='Basis points',title='Issuer-reported 30-day median bid–ask spreads')
ax.legend()
fig.text(.11,.01,'Fund snapshot dates differ: Oct 26 – Nov 27, 2026. Full quoted spreads, not executions.',fontsize=8)
fig.tight_layout(rect=(0,.05,1,1));fig.savefig(HERE/'spreads.png',dpi=150);plt.close(fig)

seeds=[115,116,117]
def load_summary(seed):
    path=HERE if seed==115 else HERE/f'seed_{seed}'
    return pd.read_csv(path/'cluster_summary.csv').assign(seed=seed)
s=pd.concat([load_summary(seed) for seed in seeds])
wins=s.reset_index(drop=True)
wins=wins.loc[wins.groupby(['seed','n','t']).mae.idxmin()]
wins.to_csv(HERE/'lowest_mae.csv',index=False)
print(wins.groupby(['t','method']).size())
fig, axes=plt.subplots(1,3,figsize=(10,3.7),sharey=True)
for ax,t in zip(axes,[20,60,252]):
    for method,grp in s.query('t==@t').groupby('method'):
        avg=grp.groupby('n').mae.mean()*100
        ax.plot(avg.index,avg,marker='.',label=method)
    ax.set(title=f'{t} prior trading days',xlabel='Stocks')
axes[0].set_ylabel('Mean volatility error (pp)')
axes[-1].legend(fontsize=8)
fig.suptitle('Out-of-sample annualized volatility error · 3 nested samples')
fig.tight_layout();fig.savefig(HERE/'linkage.png',dpi=150)
