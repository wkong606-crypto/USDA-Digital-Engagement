from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
PAGES={'Homepage':'Homepage','Radio Page':'Radio','Press Release Page':'Press releases','Product of USA Page':'Product of USA','Grants and Loans Page':'Loans and grants','Veterans':'Veterans'}
FEATURES=['page','device','region','returning_share','month','weekday']
CAT=['page','device','region','month','weekday']
ACTIONS={'Homepage':'Test a task-based navigation assistant and prominent service shortcuts.','Radio':'Test searchable transcripts, topic filters and accessible audio navigation.','Press releases':'Test topic/date search and source-linked summaries.','Product of USA':'Test plain-language label FAQs and source-linked guidance.','Loans and grants':'Pilot a guided program finder with eligibility questions and official application links.','Veterans':'Test mobile-first resource navigation and human-support handoff.'}

def load_workbook(path):
    parts=[]; audit=[]
    for sheet,page in PAGES.items():
        raw=pd.read_excel(path,sheet_name=sheet,header=None)
        for j in range(5,raw.shape[1]-9,10):
            device=str(raw.iloc[6,j]);
            if device not in ['desktop','mobile','tablet','smart tv']: continue
            x=raw.iloc[9:,[0,1,2,3,4]+list(range(j,j+10))].copy()
            x.columns=['title','month0','day','country','path','active','users','returning','sessions','engaged','views','duration','bounce','events','exits']
            for c in x.columns[5:]: x[c]=pd.to_numeric(x[c],errors='coerce')
            x=x[x.sessions.gt(0)].copy(); x['device']=device; x['page']=page
            m=pd.to_numeric(x.month0,errors='coerce'); d=pd.to_numeric(x.day,errors='coerce')
            # September 8 is ambiguous at the two endpoints; assign to 2025 consistently.
            year=np.where((m>9)|((m==9)&(d>=8)),2025,2026)
            x['date']=pd.to_datetime(dict(year=year,month=m,day=d),errors='coerce')
            valid=x.date.notna() & x.engaged.between(0,x.sessions) & x.country.notna()
            audit.append({'page':page,'device':device,'invalid_cells':int((~valid).sum())})
            x=x[valid].copy(); x['access_denied']=x.title.astype(str).str.contains('Access denied',case=False).astype(int)
            x['weighted_views']=x.views*x.sessions; x['weighted_duration']=x.duration*x.sessions
            parts.append(x)
    df=pd.concat(parts,ignore_index=True)
    keys=['page','date','country','device']; sums=['sessions','engaged','users','returning','events','exits','weighted_views','weighted_duration','access_denied']
    df=df.groupby(keys,as_index=False)[sums].sum()
    df['views']=df.weighted_views/df.sessions; df['duration']=df.weighted_duration/df.sessions
    df['returning_share']=(df.returning/df.users.replace(0,np.nan)).fillna(0).clip(0,1)
    df['sessions_per_user']=(df.sessions/df.users.replace(0,np.nan)).fillna(1)
    df['region']=np.where(df.country.eq('United States'),'US','Non-US'); df['month']=df.date.dt.month.astype(str); df['weekday']=df.date.dt.day_name(); df['rate']=df.engaged/df.sessions
    return df,pd.DataFrame(audit)

def screen(df,level='Balanced'):
    d=df.copy(); cutoff=pd.Timestamp('2026-06-01'); train=d[d.date<cutoff]
    base=train.groupby(['page','country','device']).sessions.median(); fallback=train.groupby(['page','device']).sessions.median()
    baseline=pd.Series([base.get((p,c,v),fallback.get((p,v),1)) for p,c,v in zip(d.page,d.country,d.device)],index=d.index).clip(lower=1)
    d['surge']=d.sessions/baseline
    z=pd.DataFrame({'volume':np.log1p(d.sessions),'surge':np.log1p(d.surge),'returning':d.returning_share,'sessions_per_user':d.sessions_per_user.clip(0,10),'views':d.views.clip(0,10),'desktop':d.device.eq('desktop').astype(int)})
    iso=IsolationForest(n_estimators=100,contamination=.03,random_state=42,n_jobs=-1).fit(z[d.date<cutoff]); d['anomaly']=iso.predict(z)==-1
    threshold={'Conservative':20,'Balanced':10,'Broad':5}[level]
    d['signals']=(d.surge>=threshold).astype(int)+(d.returning_share<=.02).astype(int)+(d.sessions_per_user.between(.85,1.15)).astype(int)+(d.views<1).astype(int)+d.device.eq('desktop').astype(int)
    d['flagged']=(d.sessions>=100)&(d.surge>=threshold)&(d.returning_share<=.02)&(d.signals>=4)&(d.anomaly | (d.surge>=threshold*3))
    return d

def summary(d,keys):
    g=d.groupby(keys,observed=True).agg(sessions=('sessions','sum'),engaged=('engaged','sum'),exits=('exits','sum'),events=('events','sum'),cells=('sessions','size')).reset_index(); g['engagement']=g.engaged/g.sessions; g['exits_per_session']=g.exits/g.sessions; g['events_per_session']=g.events/g.sessions; return g

def fit_models(d):
    # Keep original midterm model scope; loans/grants included as descriptive evidence.
    m=d[(~d.flagged)&d.page.isin(['Homepage','Radio','Press releases'])&d.sessions.ge(20)].copy()
    tr=m[m.date<'2026-06-01']; te=m[m.date>='2026-06-01'].copy()
    def prep(): return ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT),('num',StandardScaler(),['returning_share'])])
    # Binomial counts represented by two weighted outcomes per cell, not invented individual sessions.
    X=pd.concat([tr[FEATURES],tr[FEATURES]],ignore_index=True); y=np.r_[np.ones(len(tr)),np.zeros(len(tr))]; w=np.r_[tr.engaged,tr.sessions-tr.engaged]; w=w/w.mean()
    lr=make_pipeline(prep(),LogisticRegression(max_iter=1000)); lr.fit(X,y,logisticregression__sample_weight=w)
    gb=make_pipeline(prep(),HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,random_state=42)); gb.fit(tr[FEATURES],tr.rate,histgradientboostingregressor__sample_weight=tr.sessions/tr.sessions.mean())
    def predict(model,X): return model.predict_proba(X)[:,1] if model is lr else np.clip(model.predict(X),0,1)
    def mae(p): return np.average(abs(te.rate-p),weights=te.sessions)
    pred=predict(lr,te[FEATURES]); te['predicted']=pred; baseline=tr.engaged.sum()/tr.sessions.sum()
    metrics=pd.DataFrame([{'model':'Training mean baseline','weighted_MAE':mae(baseline)},{'model':'Weighted logistic','weighted_MAE':mae(pred)},{'model':'Gradient boosting','weighted_MAE':mae(predict(gb,te[FEATURES]))}]);
    rng=np.random.default_rng(42); rows=[]
    for f in FEATURES:
        row={'factor':f}
        for name,model in [('logistic',lr),('boosting',gb)]:
            base=mae(predict(model,te[FEATURES])); vals=[]
            for _ in range(5):
                x=te[FEATURES].copy(); x[f]=rng.permutation(x[f].values); vals.append(mae(predict(model,x))-base)
            row[name]=np.mean(vals)
        rows.append(row)
    imp=pd.DataFrame(rows).sort_values('logistic',ascending=False)
    return te,metrics,imp,len(tr),len(te)

def profiles(d):
    x=d[~d.flagged].copy(); x['returning_band']=np.where(x.returning_share<.10,'Low returning (<10%)','Higher returning (10%+)'); g=summary(x,['page','device','region','returning_band']); g=g[g.sessions>=100].copy(); g['nonengaged']=g.sessions-g.engaged; g['recommendation']=g.page.map(ACTIONS); return g.sort_values('nonengaged',ascending=False)

if __name__=='__main__':
    import sys
    df,a=load_workbook(sys.argv[1]); d=screen(df); te,metrics,imp,ntrain,ntest=fit_models(d)
    out=Path(__file__).parent; df.to_csv(out/'cleaned_cells.csv',index=False); a.to_csv(out/'quality_audit.csv',index=False); d.to_csv(out/'screened_cells.csv',index=False); metrics.to_csv(out/'validation.csv',index=False); imp.to_csv(out/'drivers.csv',index=False); profiles(d).to_csv(out/'profiles.csv',index=False)
    print(summary(d,['page']).to_string(index=False)); print('flagged',d.groupby('page').apply(lambda x:x.loc[x.flagged,'sessions'].sum()/x.sessions.sum()).to_dict()); print(metrics,imp,ntrain,ntest,sep='\n')
