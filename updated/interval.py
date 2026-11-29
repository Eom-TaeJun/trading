"""Inspect continuously held accounts over any inclusive date range."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def interval(run, start, end, common=False):
    if start>end: raise ValueError('Start must precede end.')
    datasets = [pd.read_csv(run/'desk_results/daily.csv', parse_dates=['date']),
                pd.read_csv(run/'classical_results/daily.csv', parse_dates=['date']).rename(columns={'method':'strategy'})]
    frames = [(name,g.set_index('date').sort_index()) for d in datasets for name,g in d.groupby('strategy')]
    cutoff=min(d.index.max() for _,d in frames) if common else end
    records=[]
    for name,d in frames:
        part=d.loc[start:min(end,cutoff)]
        if part.empty: continue
        nav=np.r_[1,(1+part.net).cumprod()]
        records.append(dict(strategy=name,start=part.index[0].date(),end=part.index[-1].date(),
            source_end=d.index[-1].date(),sessions=len(part),net_pct=100*(nav[-1]-1),
            mdd_pct=100*(nav/np.maximum.accumulate(nav)-1).min(),worst_day_pct=100*part.net.min()))
    if not records: raise ValueError('No observations in requested range.')
    return pd.DataFrame(records)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',type=pd.Timestamp,required=True)
    p.add_argument('--end',type=pd.Timestamp,required=True)
    p.add_argument('--common',action='store_true',help='Cut all series at the earliest available endpoint.')
    p.add_argument('--run',type=Path,default=Path(__file__).resolve().parent/'runs/20261128_20')
    p.add_argument('--csv',type=Path)
    a=p.parse_args()
    result=interval(a.run,a.start,a.end,a.common)
    if a.csv: result.to_csv(a.csv,index=False)
    print(result.round(3).to_string(index=False))
