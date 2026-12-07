"""Sales Forecasting Dashboard: local Streamlit application."""
import io
import html
from datetime import timedelta
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title='Sales Forecasting Dashboard', page_icon='📈', layout='wide')
st.title('📈 Sales Forecasting Dashboard')
st.caption('Explore historical sales, evaluate forecasting models, and plan future demand. Forecasts are estimates, not guarantees.')

@st.cache_data
def sample_data():
    rng=np.random.default_rng(42)
    dates=pd.date_range('2024-01-01', periods=730, freq='D')
    products=['Watches','Leather Goods','Accessories','Electronics']
    regions=['North','South','East','West']
    rows=[]
    for i,d in enumerate(dates):
        for p in products:
            seasonal=1+0.16*np.sin(2*np.pi*d.dayofyear/365)+0.09*(d.weekday() in [5,6])
            sales=max(0, (180+0.12*i+products.index(p)*65)*seasonal+rng.normal(0,32))
            rows.append({'date':d,'sales':round(sales,2),'product':p,'region':regions[(i+products.index(p))%4], 'orders':int(max(1,round(sales/55)))})
    return pd.DataFrame(rows)

def read_upload(file):
    if file.name.lower().endswith('.csv'):
        return pd.read_csv(file)
    return pd.read_excel(file)

def daily_series(df,date_col,value_col):
    temp=df[[date_col,value_col]].copy()
    temp[date_col]=pd.to_datetime(temp[date_col],errors='coerce')
    temp[value_col]=pd.to_numeric(temp[value_col],errors='coerce')
    temp=temp.dropna()
    if temp.empty: raise ValueError('No valid dated numeric sales rows found.')
    daily=temp.groupby(temp[date_col].dt.normalize())[value_col].sum().sort_index()
    return daily.asfreq('D',fill_value=0).astype(float)

def features(dates, history):
    dates=pd.DatetimeIndex(dates)
    hist=np.asarray(history,dtype=float)
    return np.column_stack([
        dates.dayofweek.to_numpy(),dates.month.to_numpy(),dates.dayofyear.to_numpy(),
        np.sin(2*np.pi*dates.dayofyear.to_numpy()/365.25),
        np.cos(2*np.pi*dates.dayofyear.to_numpy()/365.25),
        np.sin(2*np.pi*dates.dayofweek.to_numpy()/7),
        np.cos(2*np.pi*dates.dayofweek.to_numpy()/7),
        np.arange(len(dates)),
        np.array([hist[max(0,i-1)] if i else hist[0] for i in range(len(hist))]),
        np.array([np.mean(hist[max(0,i-7):i]) if i else hist[0] for i in range(len(hist))]),
        np.array([hist[max(0,i-7)] for i in range(len(hist))]),
    ])

def train_predict(train, horizon, method):
    if len(train)<15: raise ValueError('At least 15 daily observations are required for forecasting.')
    values=train.to_numpy(dtype=float)
    dates=list(train.index)
    if method=='Seasonal naive':
        predictions=[max(0,float(values[-7+i%7])) for i in range(horizon)]
        return np.asarray(predictions)
    model=RandomForestRegressor(n_estimators=100,max_depth=12,min_samples_leaf=2,random_state=42,n_jobs=-1)
    model.fit(features(train.index,values),values)
    history=list(values)
    predictions=[]
    for step in range(horizon):
        next_date=dates[-1]+timedelta(days=1)
        next_feature=features(pd.DatetimeIndex(dates+[next_date]),np.asarray(history+[history[-1]]))[-1:]
        value=max(0,float(model.predict(next_feature)[0]))
        predictions.append(value)
        dates.append(next_date)
        history.append(value)
    return np.asarray(predictions)

def metrics(actual,predicted):
    mae=mean_absolute_error(actual,predicted)
    rmse=np.sqrt(mean_squared_error(actual,predicted))
    denom=np.sum(np.abs(actual))
    wape=100*np.sum(np.abs(np.asarray(actual)-np.asarray(predicted)))/denom if denom>0 else np.nan
    return {'MAE':mae,'RMSE':rmse,'WAPE %':wape}

with st.sidebar:
    st.header('Dataset')
    uploaded=st.file_uploader('Upload CSV or Excel',type=['csv','xlsx'])
    st.caption('Sample data is synthetic and for demonstration only.')
    st.header('Forecast settings')
    horizon=st.selectbox('Forecast horizon (days)',[7,14,30,60,90],index=2)
    method=st.selectbox('Forecasting model',['Random forest','Seasonal naive'])
    aggregation=st.selectbox('Chart granularity',['Daily','Weekly','Monthly'])
    st.caption('Runs locally. Uploaded data is processed in this session.')

try:
    df=read_upload(uploaded) if uploaded else sample_data()
except Exception as exc:
    st.error(f'Could not read dataset: {exc}')
    st.stop()

columns=list(df.columns)
date_default=next((i for i,c in enumerate(columns) if 'date' in c.lower()),0)
value_default=next((i for i,c in enumerate(columns) if any(x in c.lower() for x in ['sales','revenue','amount'])),min(1,len(columns)-1))
with st.expander('Map dataset columns and filter records',expanded=uploaded is not None):
    a,b=st.columns(2)
    date_col=a.selectbox('Date column',columns,index=date_default)
    sales_col=b.selectbox('Sales / revenue column',columns,index=value_default)
    category_cols=['(None)']+[c for c in columns if c not in (date_col,sales_col)]
    group_col=st.selectbox('Optional group filter',category_cols)
    if group_col!='(None)':
        choices=sorted(df[group_col].dropna().astype(str).unique().tolist())
        selected=st.multiselect('Include groups',choices,default=choices)
        df=df[df[group_col].astype(str).isin(selected)]

try:
    series=daily_series(df,date_col,sales_col)
except Exception as exc:
    st.error(str(exc)); st.stop()

if len(series)<15:
    st.warning('Upload at least 15 days of observations to enable forecasting.')
    st.stop()

revenue=float(series.sum())
previous=series.iloc[-60:-30]
latest=series.iloc[-30:]
growth=(latest.sum()/previous.sum()-1)*100 if len(previous)>0 and previous.sum()!=0 else None
c1,c2,c3,c4=st.columns(4)
c1.metric('Total revenue',f'{revenue:,.2f}')
c2.metric('Average daily revenue',f'{series.mean():,.2f}')
c3.metric('Latest 30 days',f'{latest.sum():,.2f}',f'{growth:+.1f}%' if growth is not None else None)
c4.metric('Observed days',f'{len(series):,}')

# Chronological holdout evaluation; forecast model never trains on holdout values.
holdout=max(7,min(30,len(series)//5))
training=series.iloc[:-holdout]
testing=series.iloc[-holdout:]
with st.spinner('Evaluating models and generating forecast...'):
    scores={}
    for candidate in ['Seasonal naive','Random forest']:
        prediction=train_predict(training,holdout,candidate)
        scores[candidate]=metrics(testing.values,prediction)
    forecast=train_predict(series,horizon,method)
future_dates=pd.date_range(series.index[-1]+pd.Timedelta(days=1),periods=horizon,freq='D')
forecast_df=pd.DataFrame({'date':future_dates,'forecast_sales':np.round(forecast,2)})

overview,analysis,models,export=st.tabs(['📈 Forecast','📊 Sales analytics','🧪 Model evaluation','📥 Export'])
with overview:
    st.subheader('Historical and forecast sales')
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=series.index,y=series.values,name='Actual',mode='lines',line=dict(color='#2563eb')))
    fig.add_trace(go.Scatter(x=[series.index[-1]]+list(future_dates),y=[series.iloc[-1]]+list(forecast),name='Forecast',mode='lines',line=dict(color='#9333ea',dash='dash')))
    fig.add_vline(x=series.index[-1].timestamp()*1000,line_dash='dot',line_color='gray')
    fig.update_layout(xaxis_title='Date',yaxis_title='Sales',hovermode='x unified',height=420)
    st.plotly_chart(fig,use_container_width=True)
    f1,f2,f3=st.columns(3)
    f1.metric('Forecast total',f'{forecast.sum():,.2f}')
    f2.metric('Forecast daily average',f'{forecast.mean():,.2f}')
    f3.metric('Model',method)
    st.caption('The forecast is a point estimate. No statistical confidence interval is claimed.')
    st.dataframe(forecast_df,use_container_width=True,hide_index=True)
with analysis:
    st.subheader('Sales trends and seasonality')
    freq={'Daily':'D','Weekly':'W','Monthly':'MS'}[aggregation]
    plot_series=series.resample(freq).sum()
    st.plotly_chart(px.line(x=plot_series.index,y=plot_series.values,labels={'x':'Date','y':'Revenue'},title=f'{aggregation} revenue'),use_container_width=True)
    weekday=series.groupby(series.index.day_name()).mean().reindex(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])
    st.plotly_chart(px.bar(x=weekday.index,y=weekday.values,labels={'x':'Weekday','y':'Average daily sales'},title='Weekday seasonality'),use_container_width=True)
    if group_col!='(None)':
        tmp=df.copy();tmp[sales_col]=pd.to_numeric(tmp[sales_col],errors='coerce')
        group=tmp.groupby(group_col)[sales_col].sum().nlargest(20).sort_values()
        st.plotly_chart(px.bar(x=group.values,y=group.index,orientation='h',labels={'x':'Revenue','y':group_col},title='Revenue by group'),use_container_width=True)
    st.subheader('Source data preview')
    st.dataframe(df.head(100),use_container_width=True,hide_index=True)
with models:
    st.subheader('Chronological holdout comparison')
    st.caption(f'The final {holdout} days were held out. Models trained only on earlier observations; metrics are historical backtest estimates.')
    score_frame=pd.DataFrame(scores).T.round(2)
    st.dataframe(score_frame,use_container_width=True)
    st.info('Lower MAE, RMSE, and WAPE indicate better performance. WAPE is undefined when actual sales total zero.')
    st.caption('Recursive forecasts may degrade over long horizons. Random forest predictions can struggle with unseen trends or abrupt demand changes.')
with export:
    st.subheader('Download results')
    st.download_button('Download forecast CSV',forecast_df.to_csv(index=False).encode(),file_name='sales_forecast.csv',mime='text/csv')
    history=pd.DataFrame({'date':series.index,'actual_sales':series.values})
    st.download_button('Download daily sales CSV',history.to_csv(index=False).encode(),file_name='daily_sales.csv',mime='text/csv')
    st.download_button('Download model metrics CSV',score_frame.to_csv().encode(),file_name='model_metrics.csv',mime='text/csv')
    report=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Sales Forecast Report</title><style>body{{font:16px Arial;max-width:1000px;margin:40px auto;color:#152238}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:9px;text-align:left}}th{{background:#edf2ff}}h1{{color:#243b85}}</style></head><body><h1>Sales Forecast Report</h1><p>Model: {html.escape(method)} | Forecast days: {horizon} | Historical observations: {len(series)}</p><p>Total historical revenue: {revenue:,.2f} | Forecast total: {forecast.sum():,.2f}</p><h2>Holdout metrics</h2>{score_frame.to_html(classes='metrics')}<h2>Daily forecast</h2>{forecast_df.to_html(index=False)}<p>Point estimates only. Not financial advice.</p></body></html>'''
    st.download_button('Download HTML report',report.encode('utf-8'),file_name='sales_forecast_report.html',mime='text/html')
