"""Rebuild the two observed inputs from pinned public snapshots."""
from pathlib import Path
import tempfile
import urllib.request
import pandas as pd
import pyreadr

ROOT = Path(__file__).resolve().parent
ETF = "https://raw.githubusercontent.com/manisahni/marketdata/05fee83dc091e75cd27d03bd813432298246c4a9/daily_adjclose.csv"
FF = "https://raw.githubusercontent.com/bautheac/FFresearch/588a8622a0a41a9e0e8fba02bd7b4b76af0c61a1/data/portfolios_industries.rda"
INDUSTRIES = """Agric Food Soda Beer Smoke Toys Fun Books Hshld Clths Hlth MedEq Drugs Chems Rubbr Txtls BldMt Cnstr Steel FabPr Mach ElcEq Autos Aero Ships Guns Gold Mines Coal Oil Util Telcm PerSv BusSv Hardw Softw Chips LabEq Paper Boxes Trans Whlsl Rtail Meals Banks Insur RlEst Fin Other""".split()
SYMBOLS = "SPY IEF TLT GLD DBC XLE XLK XLF".split()

def prepare():
    prices = pd.read_csv(ETF, index_col=0)
    assert round(prices.loc['2020-03-16','^VIX'],2) == 82.69
    assert round(prices.loc['2020-03-23','SPY']/prices.loc['2020-02-19','SPY']-1,3) == -.337
    stress = prices[SYMBOLS].pct_change(fill_method=None).loc['2008-09-15':'2008-12-31']
    assert stress.notna().all().all()
    stress.to_csv(ROOT/'data'/'gfc_stress_returns.csv',index_label='date',float_format='%.10f')
    prices = prices.loc['2017-12-01':'2023-12-31',SYMBOLS]
    with tempfile.NamedTemporaryFile(suffix='.rda') as f:
        urllib.request.urlretrieve(FF, f.name)
        table = pyreadr.read_r(f.name)['portfolios_industries']
    rows = table.query("frequency=='day' and weights=='value' and dividend=='Y' and field=='return' and region=='US'")
    returns = rows[rows.period.between('20171201','20231231')].pivot(index='period', columns='portfolio',values='value')[INDUSTRIES]
    returns.index = pd.to_datetime(returns.index)
    assert len(INDUSTRIES)==49 and not returns.isin([-99.99,-999]).any().any()
    for name,df in [('etf_adjusted_close',prices),('ff49_returns',returns/100)]:
        assert df.index.is_unique and df.index.is_monotonic_increasing and df.notna().all().all()
        df.to_csv(ROOT/'data'/f'{name}.csv',index_label='date',float_format='%.8f')

if __name__=='__main__':
    prepare()
