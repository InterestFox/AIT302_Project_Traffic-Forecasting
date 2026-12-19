"""Supplementary Fisher LDA analyses. Run after the baseline.
Reads frozen baseline CSVs; fits reduced models on training only.
Validation only; never overwrites baseline artifacts.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, balanced_accuracy_score, matthews_corrcoef,
    average_precision_score, roc_auc_score)
from .data_preprocessing import load_data, split_data, FEATURES, TARGET, SPEED_THRESHOLD
from .fisher_lda import build_model, predict_model
from .plot_style import apply_style, BLUE, ROSE, GOLD, SKY, GREY

from config import PROJECT_DIR as ROOT, CLASSIFICATION, SHARED_5MIN_FILE
RESULTS = CLASSIFICATION
OUT = RESULTS / 'supplementary'
FIG = CLASSIFICATION / 'figures' / 'supplementary'
GROUPS = {
    'LDA-1': ['speed_t0'],
    'LDA-2': ['speed_t0', 'speed_last15'],
    'LDA-3': ['speed_t0', 'speed_last15', 'flow_t0', 'flow_lag1', 'flow_lag2',
              'flow_prev15', 'flow_last60_avg15', 'occ_t0', 'occ_last15'],
}
GROUPS['LDA-4'] = GROUPS['LDA-3'] + ['up_flow_last15', 'up_speed_t0', 'up_occ_t0',
    'down_flow_last15', 'down_speed_t0', 'down_occ_t0']
GROUPS['LDA-5'] = list(FEATURES)
NAMES = ['Current speed', 'Speed history', 'Local traffic', 'Local + spatial', 'All features']

def snapshot():
    paths = [SHARED_5MIN_FILE]
    paths += [p for p in RESULTS.iterdir() if p.is_file()]
    paths += [p for p in (CLASSIFICATION/'figures').iterdir() if p.is_file()]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def save(fig, name):
    fig.set_size_inches(8, 6)
    fig.savefig(FIG / name, dpi=300, bbox_inches=None, facecolor='white')
    plt.close(fig)

def coefficient_analysis():
    df = pd.read_csv(RESULTS / 'lda_coefficients.csv')
    df['Type'] = df.Feature.str.split('__').str[0]
    df['Label'] = df.Feature.str.split('__', n=1).str[1]
    df['Interpretation unit'] = df.Type.map({'numeric':'One training standard deviation',
        'categorical':'Indicator 0 to 1, relative to omitted category', 'binary':'Indicator 0 to 1'})
    df.to_csv(OUT/'coefficient_analysis.csv', index=False)
    # Separate numeric and indicator terms because their scales differ.
    fig, axes = plt.subplots(1, 2, gridspec_kw={'width_ratios':[1.4,1]})
    for ax, subset, title in [(axes[0], df[df.Type=='numeric'], 'Standardised predictors'),
                              (axes[1], df[df.Type!='numeric'], 'Indicator predictors')]:
        subset = subset.sort_values('Coefficient')
        ax.barh(subset.Label, subset.Coefficient, color=[BLUE if x<0 else ROSE for x in subset.Coefficient])
        ax.axvline(0, color='0.4', lw=.8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Decision coefficient')
        ax.tick_params(axis='y', labelsize=8)
        ax.grid(axis='y', visible=False); ax.grid(axis='x', alpha=.5)
    fig.suptitle('Fisher LDA decision coefficients', fontsize=14)
    fig.subplots_adjust(left=.23, right=.97, bottom=.12, top=.87, wspace=.65)
    save(fig,'lda_coefficient_analysis.png')

def subset_model(features):
    model = build_model()
    prep = model.named_steps['preprocessing']
    # Preserve all original transformer settings; restrict columns only.
    prep.transformers = [(name, transformer, [c for c in cols if c in features])
                         for name, transformer, cols in prep.transformers
                         if any(c in features for c in cols)]
    return model

def ablation():
    train,val,_ = split_data(load_data())
    y = val[TARGET].to_numpy()
    current = (val.speed_t0.to_numpy() < SPEED_THRESHOLD).astype(int)
    frozen = pd.read_csv(RESULTS/'validation_predictions.csv')
    frozen['time_utc'] = pd.to_datetime(frozen.time_utc, utc=True)
    matched = val[['station_id','time_utc',TARGET]].merge(frozen,on=['station_id','time_utc'],how='left',validate='one_to_one')
    assert len(frozen)==len(val) and matched.prob_congested.notna().all()
    np.testing.assert_array_equal(y, matched.actual_congested)
    assert set(GROUPS['LDA-4']).issubset(GROUPS['LDA-5'])
    rows=[]; transitions=[]; predictions=[]
    for name,features in GROUPS.items():
        model = subset_model(features)
        model.fit(train[features], train[TARGET])
        pred,prob = predict_model(model,val[features])
        if name=='LDA-5':
            # Check full-model reproduction; report frozen baseline, not a replacement.
            np.testing.assert_array_equal(pred,matched.predicted_congested)
            np.testing.assert_allclose(prob,matched.prob_congested,atol=1e-7,rtol=1e-5)
            pred=matched.predicted_congested.to_numpy(); prob=matched.prob_congested.to_numpy()
        rows.append(dict(Model=name,Features=len(features),N=len(y),Accuracy=accuracy_score(y,pred),
            Precision=precision_score(y,pred,zero_division=0),Recall=recall_score(y,pred),
            F1=f1_score(y,pred),Balanced_accuracy=balanced_accuracy_score(y,pred),
            MCC=matthews_corrcoef(y,pred),AP=average_precision_score(y,prob),ROC_AUC=roc_auc_score(y,prob)))
        for a,b,label in [(0,0,'Stable non-congestion'),(0,1,'New congestion'),(1,0,'Recovery'),(1,1,'Persistent congestion')]:
            mask=(current==a)&(y==b); n=int(mask.sum()); correct=int((pred[mask]==y[mask]).sum())
            transitions.append(dict(Model=name,Group=label,N=n,Correct=correct,Rate=correct/n if n else np.nan))
        predictions.append(pd.DataFrame(dict(Model=name,time_utc=val.time_utc.to_numpy(),actual=y,current=current,predicted=pred,probability=prob)))
    metrics=pd.DataFrame(rows)
    trans=pd.DataFrame(transitions)
    metrics.to_csv(OUT/'feature_group_ablation_validation.csv',index=False)
    trans.to_csv(OUT/'feature_group_transitions_validation.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(OUT/'feature_group_predictions_validation.csv',index=False)
    pd.DataFrame([(k,c) for k,cols in GROUPS.items() for c in cols],columns=['Model','Feature']).to_csv(OUT/'feature_group_membership.csv',index=False)
    metrics[['Model','F1','MCC','AP','Recall']].assign(**{f'Delta_{m}':metrics[m].diff() for m in ['F1','MCC','AP','Recall']}).to_csv(OUT/'feature_group_incremental_changes.csv',index=False)
    fig,ax=plt.subplots(); x=np.arange(len(metrics)); w=.18
    for i,(m,c) in enumerate(zip(['F1','MCC','AP','Recall'],[BLUE,ROSE,SKY,GOLD])):
        ax.bar(x+(i-1.5)*w,metrics[m],w,label=m,color=c)
    ax.set_xticks(x, [f'LDA-{i+1}\n{n}' for i,n in enumerate([1,2,9,15,20])]); ax.set_xlabel('Model / original feature count'); ax.set_ylabel('Score'); ax.set_ylim(0,1.08); ax.legend(ncol=4,loc='upper center'); ax.set_title('Feature-group analysis | Validation')
    fig.subplots_adjust(left=.12,right=.97,bottom=.16,top=.90); save(fig,'feature_group_ablation_validation.png')
    fig,ax=plt.subplots(); x=np.arange(5); w=.35
    for i,(g,c) in enumerate([('New congestion',ROSE),('Recovery',BLUE)]):
        sub=trans[trans.Group==g]; rates=sub.Rate.to_numpy()*100
        bars=ax.bar(x+(i-.5)*w,rates,w,color=c,label=g)
        ax.bar_label(bars,labels=[f'{a}/{b}' for a,b in zip(sub.Correct,sub.N)],fontsize=9,padding=3)
    ax.set_xticks(x,list(GROUPS)); ax.set_ylim(0,115); ax.set_ylabel('Within-group correct classification (%)'); ax.legend(loc='upper center',ncol=2); ax.set_title('Changing traffic states | Validation')
    fig.subplots_adjust(left=.13,right=.97,bottom=.12,top=.90); save(fig,'feature_group_transitions_validation.png')
    print(metrics.to_string(index=False)); print(trans.to_string(index=False))

def main():
    before=snapshot(); OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
    apply_style(); plt.rcParams['savefig.bbox']=None
    coefficient_analysis(); ablation()
    assert before==snapshot(), 'Original files changed!'
    print(f'Original files unchanged: {len(before)}. Outputs: {OUT} and {FIG}')

if __name__=='__main__': main()
