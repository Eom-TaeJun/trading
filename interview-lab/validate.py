"""Reconcile the published results to the data and compare implementations."""
from products import *
from equity import gmv
s=pd.read_csv(O/'stock_blocks.csv')
assert set(s.n)=={100,500,1000,2000} and set(s.t)=={20,60,252}
assert (s.train_end<s['first']).all() and len(s)==4*3*4*6
assert (s.turnover.between(0,1.00001)).all()
for c in [np.diag([1.,2.,4.]),np.array([[1,.2],[.2,.5]])]:
    expected=np.linalg.solve(c,np.ones(len(c)));expected/=sum(expected)
    assert np.allclose(gmv(c),expected,atol=1e-5)
ipo=pd.read_csv(O/'ipo_cases.csv')
assert (ipo.train_end<ipo.oos_start).all() and ipo.ipo.nunique()==7
b=pd.read_csv(O/'basket.csv').set_index('name')
assert np.allclose(b.loc['direct',['net','underlying_cost']].astype(float),b.loc['wrapper',['net','underlying_cost']].astype(float))
assert np.isclose(design(pd.read_csv(D/'terms.csv').ticker.unique()).sum(),1)
a=pd.read_csv(O/'factor_contributions.csv');y=pd.read_csv(O/'factor_daily.csv.gz')
y['month']=pd.to_datetime(y.date).dt.to_period('M')
a['month']=pd.to_datetime(a.month).dt.to_period('M')
keys=['month','asset','model']
assert np.allclose(a.groupby(keys).return_contribution.sum(),y.groupby(keys).actual.sum())
assert np.allclose(a.groupby(keys).risk_share.sum(),1)
print('Verified equity grid, dates, optimizers, IPO windows, wrapper ledger and factor reconciliations.')
