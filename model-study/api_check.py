"""Optional independent event-date check via registered FRED and price check via Alpha Vantage."""
import json
import os
from urllib.parse import urlencode
from urllib.request import urlopen
import pandas as pd
from pathlib import Path

def check(host,params,name,decode):
    # Never propagate URLs, provider messages, payloads, credentials or exceptions.
    try:
        with urlopen(host+'?'+urlencode(params),timeout=12) as response:
            data=json.load(response)
        print(name,'verified' if decode(data) else 'no usable observations')
    except Exception:
        print(name,'unavailable')

if __name__=='__main__':
    if os.getenv('FRED_API_KEY'):
        check('https://api.stlouisfed.org/fred/series/observations',
              dict(api_key=os.environ['FRED_API_KEY'],series_id='DFF',file_type='json',
                   observation_start='2022-03-16',observation_end='2022-03-17'),
              'FRED DFF March 2022',lambda d:float(d['observations'][1]['value'])>float(d['observations'][0]['value']))
    if os.getenv('ALPHA_VANTAGE_API_KEY'):
        prices=pd.read_csv(Path(__file__).resolve().parent/'data/etf_adjusted_close.csv',index_col=0)
        ref=prices.loc['2020-03-16','SPY']/prices.loc['2020-03-13','SPY']-1
        def agrees(data):
            x=data['Time Series (Daily)']
            ret=float(x['2020-03-16']['5. adjusted close'])/float(x['2020-03-13']['5. adjusted close'])-1
            return abs(ret-ref)<.0005
        check('https://www.alphavantage.co/query',dict(apikey=os.environ['ALPHA_VANTAGE_API_KEY'],
              function='TIME_SERIES_DAILY_ADJUSTED',symbol='SPY',outputsize='full'),'Alpha Vantage SPY March 2020',agrees)
