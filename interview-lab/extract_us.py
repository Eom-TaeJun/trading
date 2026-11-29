"""Extract real US-listed securities in the historical Russell membership and IPO controls."""
import sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
members=set(pd.read_csv(ROOT/'data/russell2015.csv').Ticker.dropna())
extra=set('SHOP EBAY AMZN TWLO CRM NOW HUBS ADBE TEAM INTU WDAY ORCL SQ V MA PYPL FB GOOG GOOGL YHOO SNAP GOOGL'.split())
panel={}
with zipfile.ZipFile(sys.argv[1]) as z:
    for path in z.namelist():
        if '/google_finance/' not in path or not path.endswith('_30Y.csv'): continue
        venue,symbol,_=Path(path).name.split('_',2)
        if symbol not in members|extra:continue
        d=pd.read_csv(z.open(path),usecols=[0,4],index_col=0)
        d.index=pd.to_datetime(d.index.astype(str).str[:10],errors='coerce')
        s=d.iloc[:,0].loc['2011':'2017'].dropna()
        if len(s) and s.index.is_unique:panel[symbol]=s
df=pd.DataFrame(panel).sort_index()
df=df.loc[df.index.dayofweek<5]
df.loc['2015':'2017'].to_csv(ROOT/'data/us_prices.csv.gz',index_label='date')
df[df.columns.intersection(sorted(extra))].dropna(how='all').to_csv(ROOT/'data/ipo_prices.csv.gz',index_label='date')
print(df.shape,df.index[-1],sorted(extra-set(df)))
