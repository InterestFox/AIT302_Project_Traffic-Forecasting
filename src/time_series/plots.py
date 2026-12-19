"""Time-series, forecast, and residual plots."""
from __future__ import annotations
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf,plot_pacf

BLUE='#2266aa';ORANGE='#da7733';INK='#253448';GRAY='#8b96a5'
LOCAL=ZoneInfo('America/Los_Angeles')
plt.rcParams.update({'figure.dpi':120,'savefig.dpi':180,'font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
                     'axes.grid':True,'grid.alpha':.18})


def save(fig,path):
    fig.tight_layout();fig.savefig(path,bbox_inches='tight',facecolor='white');plt.close(fig)


def diagnostic_figures(raw,filled,tests,figdir):
    tr=filled[filled.split.eq('train')];y=tr.flow_15min.reset_index(drop=True)
    fig,ax=plt.subplots(2,1,figsize=(12,7),gridspec_kw={'height_ratios':[1.5,1]})
    # Whole study may be shown for context; inference diagnostics below train only.
    ax[0].plot(raw.time_utc,raw.flow_15min,lw=.45,color=INK)
    for split,color in [('val',ORANGE),('test',BLUE)]:
        d=raw[raw.split.eq(split)]
        ax[0].axvspan(d.time_utc.min(),d.time_utc.max(),color=color,alpha=.10,label=split)
    ax[0].set(title='Station 1047 | observed 15-minute flow and chronological splits',ylabel='Vehicles / 15 min')
    ax[0].xaxis.set_major_formatter(mdates.DateFormatter('%b %d',tz=LOCAL));ax[0].legend(loc='upper right')
    d=raw[raw.split.eq('train')].copy();local=d.time_utc.dt.tz_convert(LOCAL)
    d['slot']=local.dt.hour*4+local.dt.minute//15
    for off,color,label in [(0,BLUE,'Weekday'),(1,ORANGE,'Weekend / holiday')]:
        q=d[d.is_offday.eq(off)].groupby('slot').flow_15min.quantile([.25,.5,.75]).unstack()
        ax[1].plot(q.index/4,q[.5],color=color,label=label)
        ax[1].fill_between(q.index/4,q[.25],q[.75],color=color,alpha=.12)
    ax[1].set(title='Training-period daily profile | median and interquartile range',xlabel='Local hour (Portland)',ylabel='Vehicles / 15 min',xticks=range(0,25,3))
    ax[1].legend();save(fig,figdir/'01_flow_trend_and_train_profile.png')
    fig,axes=plt.subplots(3,2,figsize=(12,10))
    for i,(name,x) in enumerate([('Level',y),('First difference',y.diff().dropna()),('Daily difference (lag 96)',y.diff(96).dropna())]):
        plot_acf(x,lags=200,ax=axes[i,0],zero=False,markersize=2,color=BLUE,vlines_kwargs={'colors':BLUE})
        plot_pacf(x,lags=48,ax=axes[i,1],zero=False,method='ywm',markersize=2,color=ORANGE,vlines_kwargs={'colors':ORANGE})
        axes[i,0].set(title=f'{name}: ACF',xlabel='Lag (15-minute steps)')
        axes[i,1].set(title=f'{name}: PACF',xlabel='Lag (15-minute steps)')
    fig.suptitle('Training flow: ACF and PACF (gap-filled series)',y=1.015)
    save(fig,figdir/'02_acf_pacf_train.png')
    fig,axes=plt.subplots(3,1,figsize=(12,7))
    for ax,(name,x) in zip(axes,[('level',y),('difference_1',y.diff()),('difference_96',y.diff(96))]):
        ax.plot(x.index,x,lw=.5,color=BLUE)
        row=tests[tests.series.eq(name)&tests.test.eq('ADF')&tests.regression.eq('c')].iloc[0]
        ax.set(title=f'{name} | ADF statistic={row.statistic:.3f}, p={row.p_value:.3g}, lags={int(row.lags)}',ylabel='Vehicles')
    axes[-1].set_xlabel('Training 15-minute index')
    save(fig,figdir/'03_adf_train.png')


def result_figures(raw,filled,detail,comparison,innovations,figdir):
    root=Path(figdir).parent
    search=pd.read_csv(root/'parameter_search_validation.csv')
    chosen=json.loads((root/'selected_models.json').read_text())['models']
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for ax,family in zip(axes,['AR','ARIMA']):
        t=search[search.family.eq(family)&search.status.eq('ok')].sort_values('validation_RMSE').head(10).iloc[::-1]
        labels=[f'({int(p)},{int(d)},{int(q)})' for p,d,q in zip(t.p,t.d,t.q)]
        color=[ORANGE if x==chosen[family]['candidate'] else BLUE for x in t.candidate]
        ax.barh(labels,t.validation_RMSE,color=color)
        ax.set(title=f'{family}: best validation candidates',xlabel='RMSE | same 715 validation origins',ylabel='(p, d, q)')
        for i,v in enumerate(t.validation_RMSE):ax.text(v,i,f' {v:.2f}',va='center',fontsize=8)
        ax.set_xlim(0,t.validation_RMSE.max()*1.15)
    save(fig,figdir/'04_parameter_selection_validation.png')
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharey=True)
    # Fixed calendar choices, not selected by error: a weekday and a weekend day.
    for ax,day in zip(axes,['2011-11-08','2011-11-12']):
        local=pd.to_datetime(detail.origin_time_utc,utc=True).dt.tz_convert(LOCAL)
        d=detail[detail.split.eq('test')&local.dt.strftime('%Y-%m-%d').eq(day)]
        ax.plot(d.forecast_time_utc,d.actual_flow_next15,color=INK,lw=1.8,label='Actual')
        for name,color in [('AR',BLUE),('ARIMA',ORANGE)]:
            ax.plot(d.forecast_time_utc,d[name+'_prediction'],color=color,lw=1.1,label=name)
        ax.fill_between(d.forecast_time_utc,d.ARIMA_lower95,d.ARIMA_upper95,color=ORANGE,alpha=.10,label='ARIMA Gaussian 95% interval')
        ax.set(title=f'15-minute traffic flow forecasts | {day}',ylabel='Vehicles / 15 min')
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M',tz=LOCAL))
    axes[0].legend(ncol=4,fontsize=8);axes[-1].set_xlabel('Target interval end (Portland local time)')
    save(fig,figdir/'05_AR_vs_ARIMA_forecasts.png')
    t=comparison[comparison.split.eq('test')&comparison.subset.eq('eval_common')].set_index('model')
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    for ax,col in zip(axes,['MAE','RMSE']):
        z=t.sort_values(col,ascending=False)
        ax.barh(z.index,z[col],color=[ORANGE if m=='ARIMA' else BLUE if m=='AR' else GRAY for m in z.index])
        for i,v in enumerate(z[col]):ax.text(v,i,f' {v:.2f}',va='center',fontsize=8)
        ax.set(title=col,xlabel='Vehicles / 15 min',xlim=(0,z[col].max()*1.2))
    fig.suptitle('Test set comparison (745 common origins)',y=1.02)
    save(fig,figdir/'06_common_test_comparison.png')
    fig,axes=plt.subplots(2,3,figsize=(13,7.5))
    for row,(family,color) in enumerate([('AR',BLUE),('ARIMA',ORANGE)]):
        x=innovations[innovations.model.eq(family)&innovations.split.eq('test')].copy()
        resid=x.residual.dropna();groups=x.standardized_innovation.isna().cumsum()
        sizes=x.standardized_innovation.notna().groupby(groups).sum()
        run=x.loc[(groups==sizes.idxmax())&x.standardized_innovation.notna(),'standardized_innovation']
        axes[row,0].hist(resid,bins=40,color=color,alpha=.8)
        axes[row,0].set(title=f'{family}: observed test residuals',xlabel='Actual - forecast (vehicles)',ylabel='Count')
        stats.probplot(resid,dist='norm',plot=axes[row,1]);axes[row,1].set_title(f'{family}: test residual Q-Q')
        plot_acf(run,lags=min(96,len(run)//2-1),zero=False,ax=axes[row,2],markersize=2,color=color)
        axes[row,2].set(title=f'{family}: innovation ACF | contiguous n={len(run)}',xlabel='Lag (15-minute steps)')
    save(fig,figdir/'07_residual_diagnostics_test.png')
