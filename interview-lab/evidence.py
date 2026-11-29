from products import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
FIG=ROOT/'figures'
def plot(df,title,unit,file,kind='line'):
    ax=df.plot(kind=kind,figsize=(8,4),title=title,rot=0)
    ax.set_ylabel(unit);ax.grid(alpha=.2,axis='y')
    ax.figure.tight_layout();ax.figure.savefig(FIG/file,dpi=160);plt.close(ax.figure)

def main():
    quotes=pd.read_csv(D/'yield_quotes.csv')
    quotes['difference_to_bill_bp']=(quotes.annual_pct-quotes.loc[quotes.asset=='13-week bill','annual_pct'].iloc[0])*100
    quotes.to_csv(O/'yields.csv',index=False)
    bill=pd.read_csv(D/'bill_auction.csv',parse_dates=['issue','maturity'])
    bill['days']=(bill.maturity-bill.issue).dt.days
    bill['price_per_100']=100-bill.discount_pct*bill.days/360
    bill['hold_to_maturity']=100/bill.price_per_100-1
    bill.to_csv(O/'matured_bill.csv',index=False)
    # Realized October returns from published closes of the accumulating token and distribution-adjusted ETF.
    s=tape('SGOV')
    month=pd.DataFrame([['USDY',1.1477,1.1511,'month-end market price, Coinlib'],['SGOV',s.loc['2026-09-30'],s.loc['2026-10-30'],'adj close, US trading days']],columns=['asset','sep_close','oct_close','basis'])
    month['oct_return']=month.oct_close/month.sep_close-1;month.to_csv(O/'cash_returns.csv',index=False)
    # Inception status and a short matched contemporary tape.
    spy=tape('SPY')
    listing=[]
    for name,start in [('ANT','2026-11-19'),('SPCX','2026-06-12')]:
        v=tape(name); y=pd.concat([v,spy],axis=1).dropna().pct_change().dropna()
        listing.append([name,start,v.index[0],v.index[-1],len(v),len(y),*stats(y.cov().values)])
    pd.DataFrame(listing,columns=['ticker','listed','first_in_tape','last','closes','matched_returns','vol','beta','corr']).to_csv(O/'recent_ipos.csv',index=False)
    priors=[]
    for k in ['AMZN','GOOGL']:
        peer=pd.concat([tape(k),spy],axis=1).dropna().pct_change().dropna().loc[:'2026-11-18'].tail(30)
        assert len(peer)==30
        priors.append(peer.cov().values)
    ant=pd.concat([tape('ANT'),spy],axis=1).dropna().pct_change().dropna()
    cov=ant.cov().values
    blended=(len(ant)*cov+20*np.mean(priors,axis=0))/(len(ant)+20)
    pd.DataFrame([stats(cov),stats(blended)],columns=['vol','beta','corr'],index=['raw','cloud_prior']).to_csv(O/'anthropic_now.csv')
    stocks=pd.read_csv(O/'stocks.csv')
    plot(stocks.query('t==60').pivot(index='n',columns='method',values='abs_error')*100,'Risk estimation error | 60 sessions','Mean absolute error (annual vol pp)','1-hrp.png','bar')
    ipo=pd.read_csv(O/'ipo_cases.csv')
    plot(ipo[ipo.metric=='beta'].groupby(['n','method']).abs_error.mean().unstack(),'IPO market beta | next 60 sessions','Mean absolute error','2-ipo.png','bar')
    plot(month.set_index('asset')[['oct_return']]*100,'October 2026 | observed holding-period returns','Return (%)','3-cash.png','bar')
    nav=pd.read_csv(O/'basket_nav.csv',index_col=0,parse_dates=True)
    plot(nav[['direct','ZJAN','SPY']],'ETF reconstruction | September-November 2026','Wealth per initial dollar','4-basket.png')
    model=pd.read_csv(O/'factor_models.csv')
    plot(model.pivot(index='asset',columns='model',values='oos_explained')*100,'Walk-forward attribution | same-day shocks','Out-of-sample explained variance (%)','5-factors.png','bar')
if __name__=='__main__':main()
