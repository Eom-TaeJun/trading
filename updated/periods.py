"""Calendar rules shared by every analysis; observation cutoff is inclusive."""
from pathlib import Path
import os
import pandas as pd

ROOT = Path(__file__).resolve().parent
ASOF = pd.Timestamp(os.environ.get('STUDY_ASOF', '2026-11-28'))
DEST = Path(os.environ.get('STUDY_DEST', ROOT))
WINDOW = int(os.environ.get('STUDY_WINDOW', '20'))
if WINDOW < 5:
    raise ValueError('Use at least five sessions for multivariate event diagnostics.')

def periods(index):
    live = index[(index >= '2019-01-01') & (index <= ASOF)]
    if len(live)<5:
        raise ValueError('At least five evaluation sessions are required.')
    def span(dates):
        return tuple(d.strftime('%Y-%m-%d') for d in (dates[0],dates[-1]))
    result = {'full':span(live)}
    for key,a,b in [('original','2019','2023-12-31'),('extension','2024','2100'),
                    ('covid','2020-01-31','2020-03-31'),('hikes','2022-03-17','2022-12-30')]:
        d=live[(live>=a)&(live<=b)]
        if len(d)>=5: result[key]=span(d)
    events = pd.read_csv(ROOT/'events.csv')
    custom=os.environ.get('STUDY_EVENT')
    if custom:
        events.loc[len(events),['key','date']]=['custom',custom]
    for row in events.itertuples():
        anchor=pd.Timestamp(row.date)
        if anchor>live[-1]: continue
        i=live.searchsorted(anchor)
        if i>=WINDOW: result[row.key+'_before']=span(live[i-WINDOW:i])
        if i+WINDOW<=len(live): result[row.key+'_after']=span(live[i:i+WINDOW])
    return result
