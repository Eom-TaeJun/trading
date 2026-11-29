import argparse
import os
from pathlib import Path
import pandas as pd

parser=argparse.ArgumentParser(description='Run offline through an inclusive cutoff and compare event windows.')
parser.add_argument('--as-of',type=pd.Timestamp,default=pd.Timestamp('2026-11-28'))
parser.add_argument('--event',type=pd.Timestamp)
parser.add_argument('--sessions',type=int,default=20)
args=parser.parse_args()
if args.as_of < pd.Timestamp('2019-02-01'):
    parser.error('--as-of must be 2019-02-01 or later for completed option contracts.')
if args.event is not None and args.event > args.as_of:
    parser.error('--event falls after --as-of.')
root=Path(__file__).resolve().parent
tag=args.as_of.strftime('%Y%m%d')+'_'+str(args.sessions)
if args.event: tag+='_'+args.event.strftime('%Y%m%d')
dest=root/'runs'/tag
dest.mkdir(parents=True,exist_ok=True)
os.environ.update(STUDY_DEST=str(dest),STUDY_ASOF=str(args.as_of.date()),STUDY_WINDOW=str(args.sessions))
if args.event: os.environ['STUDY_EVENT']=str(args.event.date())
else: os.environ.pop('STUDY_EVENT',None)
import study
import classical_quant
import backtest
import evidence
from periods import periods
for func in [study.exp1, study.exp2, study.exp3, evidence.risk_panel, evidence.paired, evidence.figures,
             classical_quant.portfolio, classical_quant.factors, classical_quant.pricing, backtest.main]:
    func()
windows=[]
for name,index in [('ETF',study.etf.index),('FF49',study.industries.index)]:
    for label,(a,b) in periods(index).items():
        windows.append(dict(source=name,period=label,start=a,end=b,days=sum((index>=a)&(index<=b))))
pd.DataFrame(windows).to_csv(dest/'windows.csv',index=False)
d=study.etf.loc['2019':]
assets=[]
for label,(a,b) in periods(d.index).items():
    assets.append(dict(period=label,**((1+d.loc[a:b]).prod()-1).to_dict()))
pd.DataFrame(assets).to_csv(dest/'assets.csv',index=False)
d.loc[d.SPY<=-.03].to_csv(dest/'spy_down_3pct.csv',index_label='date')
contracts=pd.read_csv(dest/'desk_results/option_contracts.csv')
hedges=[]
for label,(a,b) in periods(d.index).items():
    selected=contracts[contracts.start.ge(a)&contracts.expiry.le(b)]
    for rule in ['naked','weekly_delta','daily_delta']:
        v=selected.loc[selected.rule.eq(rule),'pnl_per_100']
        hedges.append(dict(period=label,rule=rule,contracts=len(v),mean=v.mean(),std=v.std(),worst=v.min()))
pd.DataFrame(hedges).to_csv(dest/'option_windows.csv',index=False)
print(dest)
