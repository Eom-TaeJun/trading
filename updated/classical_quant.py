"""Lecture companion. Run offline with python classical_quant.py [all|portfolio|factors|pricing]."""
import argparse
from study import ROOT, PERIODS, allocate, etf, metrics, run, solve
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import norm

from periods import DEST
OUTPUT = DEST / 'classical_results'
RF = .02  # assumed constant annual effective rate for comparability
DAILY_RF = np.expm1(np.log1p(RF) / 252)


def write(name, rows):
    OUTPUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT / (name + '.csv'), index=False, float_format='%.10g')


def optimal_target(mu, cov, target):
    """Minimum variance at or above target annual arithmetic return."""
    n = len(mu)
    scaled = cov / cov.diagonal().mean()
    result = minimize(lambda w: .5*w@scaled@w, np.ones(n)/n,
                      jac=lambda w: scaled@w, bounds=[(0, 1)]*n,
                      constraints=[dict(type='eq', fun=lambda w: w.sum()-1, jac=lambda w: np.ones(n)),
                                   dict(type='ineq', fun=lambda w: w@mu-target, jac=lambda w: mu)],
                      method='SLSQP', options={'ftol': 1e-11, 'maxiter': 400})
    if not result.success or result.x@mu < target-1e-7:
        raise ValueError(f'Frontier solve failed at {target}: {result.message}')
    return result.x


def weights(x, method):
    n = x.shape[1]
    if method == 'equal':
        return np.ones(n)/n
    cov = np.cov(x, rowvar=False)
    if method == 'ERC':
        c = cov / cov.diagonal().mean()
        result = minimize(lambda y: .5*y@c@y-np.log(y).sum(), np.ones(n),
                          jac=lambda y: c@y-1/y, bounds=[(1e-9, None)]*n,
                          method='L-BFGS-B', options={'ftol': 1e-14, 'gtol': 1e-9})
        if not result.success:
            raise ValueError(result.message)
        w = result.x/result.x.sum()
        assert np.allclose(w*(cov@w)/(w@cov@w), 1/n, atol=1e-5)
        return w
    if method == 'Markowitz':
        mu = x.mean(axis=0)*252
        low = solve(cov)@mu
        return optimal_target(mu, cov, (low+max(mu))/2)
    return allocate(x, method)


def portfolio():
    summaries, paths, holdings = [], [], []
    for method in ['equal', 'GMV', 'Markowitz', 'ERC', 'HRP', 'NCO', 'RMT']:
        days, fits = run(etf, method, *PERIODS['full'], custom=weights, risk=True)
        for label, (start, end) in PERIODS.items():
            d = days.loc[start:end]
            summaries.append(dict(method=method, period=label, **metrics(d),
                sharpe=(d.net.mean()-DAILY_RF)/d.net.std()*np.sqrt(252),
                var_hits=int((-d.gross>d.var95).sum()), avg_forecast_es=d.es95.mean()))
        paths.append(days.rename_axis('date').reset_index().assign(method=method))
        holdings.append(fits.assign(method=method))
    write('performance', summaries)
    write('daily', pd.concat(paths))
    write('weights', pd.concat(holdings))
    # Illustrative in-sample frontier, using exactly the first live calibration.
    x = etf.loc[:holdings[0].iloc[0].train_end].tail(252)
    mu, cov = x.mean().to_numpy()*252, x.cov().to_numpy()*252
    points = []
    for target in np.linspace(solve(cov)@mu, mu.max(), 11):
        w = optimal_target(mu, cov, target)
        points.append(dict(train_end=x.index[-1], target=target, expected=w@mu,
                           vol=np.sqrt(w@cov@w), **dict(zip(x.columns, w))))
    assert np.min(np.diff([p['vol'] for p in points])) >= -1e-6
    write('frontier', points)


def factors():
    regressions, spectra, edges = [], [], []
    for period, (start, end) in PERIODS.items():
        r = etf.loc[start:end]
        for proxies in [['SPY'], ['SPY', 'IEF', 'GLD']]:
            design = np.column_stack([np.ones(len(r)), r[proxies]-DAILY_RF])
            for asset in r.columns.difference(proxies):
                y = r[asset].to_numpy()-DAILY_RF
                coef = np.linalg.lstsq(design, y, rcond=None)[0]
                residual = y-design@coef
                regressions.append(dict(period=period, model='+'.join(proxies), asset=asset,
                    alpha_ann=coef[0]*252, r2=1-residual.var()/y.var(),
                    residual_vol=residual.std(ddof=1)*np.sqrt(252),
                    capm_implied_ann=(DAILY_RF+coef[1]*design[:,1].mean())*252 if len(proxies)==1 else np.nan,
                    **dict(zip(proxies, coef[1:]))))
        corr = r.corr().to_numpy()
        eig, vec = np.linalg.eigh(corr)
        for j in reversed(range(len(eig))):
            spectra.append(dict(period=period, pc=len(eig)-j, share=eig[j]/eig.sum(),
                                **dict(zip(r.columns, vec[:, j]))))
        residual_corr = corr-eig[-1]*np.outer(vec[:, -1], vec[:, -1])
        sd = np.sqrt(np.diag(residual_corr))
        for label, c in [('observed', corr), ('detoned', residual_corr/np.outer(sd, sd))]:
            dist = np.sqrt(np.maximum(0, (1-c)/2))
            mst = minimum_spanning_tree(dist).tocoo()
            assert len(mst.data)==len(c)-1
            for i, j in zip(mst.row, mst.col):
                edges.append(dict(period=period, network=label, asset=r.columns[i],
                                  neighbor=r.columns[j], correlation=c[i,j], distance=dist[i,j]))
    write('factor_regressions', regressions)
    write('pca', spectra)
    write('correlation_network', edges)


def bond(yield_rate, cash, years):
    pv = cash/(1+yield_rate)**years
    price = pv.sum()
    duration = years@pv/(price*(1+yield_rate))
    convexity = ((years*(years+1))@pv)/(price*(1+yield_rate)**2)
    return price, duration, convexity


def european_option(spot, strike, rate, sigma, years):
    d1 = (np.log(spot/strike)+(rate+sigma**2/2)*years)/(sigma*np.sqrt(years))
    d2 = d1-sigma*np.sqrt(years)
    discounted = strike*np.exp(-rate*years)
    call = spot*norm.cdf(d1)-discounted*norm.cdf(d2)
    put = discounted*norm.cdf(-d2)-spot*norm.cdf(-d1)
    assert np.isclose(call-put, spot-discounted)
    return dict(call=call, put=put, call_delta=norm.cdf(d1),
                gamma=norm.pdf(d1)/(spot*sigma*np.sqrt(years)),
                vega_per_vol_point=spot*norm.pdf(d1)*np.sqrt(years)/100)


def pricing():
    years = np.arange(1, 6)
    coupons = np.full(5, 4.)
    coupons[-1] += 100
    base, duration, convexity = bond(.04, coupons, years)
    assert np.isclose(base, 100)
    shocks = []
    for bp in [-200, -100, 0, 100, 200]:
        dy = bp/10000
        price = bond(.04+dy, coupons, years)[0]
        shocks.append(dict(shock_bp=bp, base_price=base, price=price, modified_duration=duration,
                           convexity=convexity, exact_return=price/base-1,
                           duration_return=-duration*dy, second_order=-duration*dy+.5*convexity*dy**2))
    write('bond_scenario', shocks)
    options = []
    for spot in [90, 100, 110]:
        for sigma in [.15, .25, .40]:
            options.append(dict(spot=spot, strike=100, rate=.04, sigma=sigma, years=.5,
                                **european_option(spot, 100, .04, sigma, .5)))
    write('option_scenario', options)
    # Finite-life lease example, USD, no terminal value.
    projects = []
    for utilization in [.45, .65, .85]:
        for rate in [.06, .10, .14]:
            prices = 2.0*.9**np.arange(5)
            cash = 8760*utilization*(prices-.45)-1500
            pv = cash/(1+rate)**years
            projects.append(dict(utilization=utilization, discount=rate, pv_cash=pv.sum(),
                                 npv=pv.sum()-20000, **dict(zip([f'cash_y{t}' for t in years], cash))))
    write('lease_dcf_scenario', projects)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('module', nargs='?', choices=['all','portfolio','factors','pricing'], default='all')
    module = parser.parse_args().module
    for name, func in [('portfolio', portfolio), ('factors', factors), ('pricing', pricing)]:
        if module in ('all', name):
            func()
            print(f'{name}: {OUTPUT}')
