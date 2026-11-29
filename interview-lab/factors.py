from products import load,O,D
import pandas as pd
import numpy as np

def main():
    core=load('core.csv'); wide=load('etfs.csv')
    r=core.pct_change(fill_method=None)
    f=pd.DataFrame(index=r.index); snapshots=[]
    def record(name,s,kind,channel):
        s=s.dropna(); old=s.iloc[-22];now=s.iloc[-1]
        change=now-old if kind=='level' else (now/old-1)*100
        snapshots.append([name,s.index[-1],now,s.index[-22],old,change,kind,channel])
        f[name]=s.diff() if kind=='level' else s.pct_change(fill_method=None)
    record('US market',core.SPY,'price','미국 주식의 공통 시장 노출')
    val=load('proxy_prices.csv')
    record('Small value',val.VBR/val.SPY,'ratio','소형 가치주 상대성과로 스타일 순환 관측')
    record('Growth',core.QQQ/core.SPY,'ratio','장기 성장 기대와 할인율 민감도')
    record('Energy',core.XLE/core.SPY,'ratio','유가 충격의 생산기업 손익 전이')
    record('VIX',core['^VIX'],'level','옵션 내재 변동성과 위험회피')
    for k,name,note in [('DGS2','US 2Y','정책금리 경로 기대'),('DGS10','US 10Y','장기 할인율과 채권 평가'),('DFII10','Real 10Y','실질 할인율과 성장주 평가'),('BAMLH0A0HYM2','HY OAS','위험기업의 신용조달 프리미엄'),('SOFR','SOFR','담보부 단기 조달비용'),('DEXKOUS','USDKRW','원화 환산손익 및 외화부채')]:
        record(name,load(k+'.csv').iloc[:,0], 'price' if k=='DEXKOUS' else 'level',note)
    record('Curve',load('DGS10.csv').iloc[:,0]-load('DGS2.csv').iloc[:,0],'level','장단기 금리 차와 대출 마진')
    record('Dollar',core.UUP,'price','달러 유동성 및 수입원가')
    record('Korea',wide.EWY,'price','미국 상장 한국주식 ETF의 달러 기준 위험')
    pd.DataFrame(snapshots,columns=['factor','date','level','prior_date','prior_level','change21','kind','channel']).to_csv(O/'market_states.csv',index=False)
    # OOS exposure estimation. No contemporaneous inputs trade the assets.
    vol=load('spy_ohlcv.csv').volume
    f['Volume']=np.log(vol).diff()
    base=['US market','Volume']
    econ=base+['US 10Y','Real 10Y','Curve','Dollar','VIX','Energy']
    f['Equity']=r.XLK;f['Bond']=r.IEF;f['Portfolio']=.6*r.XLK+.4*r.IEF
    panel=f[econ+['Equity','Bond','Portfolio']].dropna().loc['2020':]
    scores=[];attr=[]; block=[]
    for date in panel.loc['2022':].groupby(pd.Grouper(freq='MS')).head(1).index:
        hist=panel.loc[:date].iloc[:-1].tail(252)
        test=panel[panel.index.to_period('M')==date.to_period('M')]
        if len(hist)<252 or len(test)<5: continue
        for target in ['Equity','Bond','Portfolio']:
            for model,cols in [('price_volume',base),('economic',econ)]:
                x=hist[cols]; y=hist[target]
                coef=np.linalg.lstsq(np.c_[np.ones(len(x)),x],y,rcond=None)[0]
                b=coef[1:]
                residual=y-coef[0]-x@b
                variance=b@x.tail(63).cov()@b+residual.tail(63).var()
                forecast=np.sqrt(252*variance)
                realized=test[target].std()*np.sqrt(252)
                eps=test[target]-coef[0]-test[cols]@b
                scores.extend(zip(test.index,[target]*len(test),[model]*len(test),test[target],eps))
                block.append([date,target,model,forecast,realized,abs(forecast-realized)])
                # Euler covariance terms sum to modeled risk; return contributions sum to actual arithmetic P&L.
                for k,n,rc in zip(cols,b,b*(x.tail(63).cov()@b)):
                    attr.append([date,target,model,k,n,rc/variance,n*test[k].sum()])
                attr.append([date,target,model,'residual',np.nan,residual.tail(63).var()/variance,eps.sum()])
                attr.append([date,target,model,'intercept',coef[0],0,coef[0]*len(test)])
    days=pd.DataFrame(scores,columns=['date','asset','model','actual','residual'])
    blocks=pd.DataFrame(block,columns=['date','asset','model','forecast','observed','mae'])
    breakdown=pd.DataFrame(attr,columns=['month','asset','model','factor','beta','risk_share','return_contribution'])
    assert np.allclose(breakdown.groupby(['month','asset','model']).risk_share.sum(),1)
    days.to_csv(O/'factor_daily.csv.gz',index=False);breakdown.to_csv(O/'factor_contributions.csv',index=False);blocks.to_csv(O/'risk_forecasts.csv',index=False)
    rows=[]
    for (asset,model),g in days.groupby(['asset','model']):
        bb=blocks[(blocks.asset==asset)&(blocks.model==model)]
        rows.append([asset,model,len(g),1-(g.residual**2).sum()/((g.actual-g.actual.mean())**2).sum(),bb.mae.mean()])
    pd.DataFrame(rows,columns=['asset','model','days','oos_explained','vol_mae']).to_csv(O/'factor_models.csv',index=False)
if __name__=='__main__':main()
