"""Change linkage only. Gross marked returns, no assumed transaction cost."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from equity import D, O, hrp, np, pd

def run(seed=115):
    p = pd.read_csv(D/'us_prices.csv.gz', index_col=0, parse_dates=True)
    dates = pd.read_csv(D/'etfs.csv', index_col=0, parse_dates=True).loc['2015':'2017-11-30'].index
    universe = sorted(set(p) & set(pd.read_csv(D/'russell2015.csv').Ticker))
    p = p.reindex(index=dates, columns=np.random.default_rng(seed).permutation(universe))
    ret = p.pct_change(fill_method=None)
    marked = p.ffill().pct_change(fill_method=None)
    positions, targets, blocks, daily = {}, {}, [], []
    live = dates[dates >= '2016-07-01']
    for _, period in pd.Series(live,index=live).groupby(live.to_period('Q')):
        i = dates.get_loc(period.iloc[0])
        past = ret.iloc[i-253:i-1]
        eligible = past.notna().all() & (past.std() > .0001) & (past.abs().max() < .8)
        for n in [100,500,1000,2000]:
            names = past.columns[eligible][:n]
            forward = marked.loc[period,names]
            growth = (1+forward.to_numpy()).cumprod(axis=0)
            stale = p.loc[period,names].isna().to_numpy()
            for t in [20,60,252]:
                cov = past[names].tail(t).cov().to_numpy()
                for method in ['average','single','complete','ward']:
                    key = n,t,method
                    w = hrp(cov,method)
                    assert np.isclose(w.sum(),1) and w.min()>=0 and len(w)==n
                    target = pd.Series(w,index=names)
                    holdings = growth*w
                    nav = holdings.sum(axis=1)
                    r = nav / np.r_[1,nav[:-1]]-1
                    trade = target.subtract(positions.get(key,pd.Series(dtype=float)),fill_value=0).abs().sum()/2
                    change = target.subtract(targets[key],fill_value=0).abs().sum() if key in targets else np.nan
                    forecast = np.sqrt(252*(w@cov@w))
                    actual = r.std(ddof=1)*np.sqrt(252)
                    blocks.append((n,t,method,past.tail(t).index[0],past.index[-1],period.iloc[0],period.iloc[-1],forecast,actual,abs(forecast-actual),trade,change,((holdings*stale).sum(axis=1)/nav).max()))
                    daily.extend(zip([n]*len(r),[t]*len(r),[method]*len(r),period,r))
                    positions[key] = pd.Series(holdings[-1]/nav[-1],index=names)
                    targets[key] = target
    b = pd.DataFrame(blocks,columns='n t method train_start train_end first last forecast actual mae turnover l1 max_stale'.split())
    d = pd.DataFrame(daily,columns=['n','t','method','date','gross'])
    g = ['n','t','method']
    s = b.groupby(g)[['mae','turnover','l1']].mean()
    s['gross_vol'] = d.groupby(g).gross.std()*np.sqrt(252)
    s['peak_stale'] = b.groupby(g).max_stale.max()
    base = pd.read_csv(O/'stock_blocks.csv').query("method=='HRP'")
    if seed == 115:
        assert np.allclose(b.query("method=='average'").mae,base.abs_error,atol=1e-6)
    assert len(b)==288 and (b.train_end<b['first']).all()
    dest = HERE if seed == 115 else HERE/f'seed_{seed}'
    dest.mkdir(exist_ok=True)
    b.to_csv(dest/'cluster_blocks.csv',index=False)
    d.to_csv(dest/'cluster_daily.csv.gz',index=False)
    s.to_csv(dest/'cluster_summary.csv')
if __name__=='__main__':
    for seed in [115,116,117]:
        run(seed)
