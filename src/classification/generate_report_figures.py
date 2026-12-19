"""Build six report-ready PNG panels from frozen Member C outputs.
Run from project root: python -m src.classification.generate_report_figures
No fitting, model loading, or modification of source CSVs/figures.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix

BLUE, ROSE, GOLD, GREY, SKY = '#4477AA', '#CC6677', '#DDCC77', '#BBBBBB', '#88CCEE'
SPLITS = ['train', 'val', 'test']
NAMES = ['Training', 'Validation', 'Test']
METRICS = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'Balanced Accuracy', 'Average Precision', 'MCC']
SHORT = ['Acc.', 'Prec.', 'Recall', 'F1', 'BA', 'AP', 'MCC']


def main(root):
    results, figures = root / 'results' / 'classification', root / 'results' / 'classification' / 'figures'
    out = figures / 'report'
    out.mkdir(parents=True, exist_ok=True)
    source_paths = sorted(p for p in results.iterdir() if p.is_file()) + sorted(figures.glob('*.png')) + [root/'data'/'processed'/'shared_dataset_5min.csv']
    def hashes():
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    before = hashes()
    def read(name, **kwargs):
        return pd.read_csv(results / (name + '.csv'), **kwargs)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':8.5,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white','axes.axisbelow':True})
    def panels(n):
        return plt.subplots(1, n, figsize=(12, 3.9), layout='constrained')
    def title(ax, letter, text):
        ax.set_title(f'({letter}) {text}', loc='left', fontweight='bold', pad=9)
    def grid(ax, axis='y'):
        ax.grid(axis=axis, alpha=.22)
    def save(fig, name):
        fig.savefig(out / (name+'.png'), dpi=300, bbox_inches=None)
        plt.close(fig)
    data = pd.read_csv(root/'data'/'processed'/'shared_dataset_5min.csv', usecols=['split','model_row','target_speed_next15'])
    speed = data.loc[(data.split=='train') & (data.model_row==1),'target_speed_next15']
    counts = read('class_distribution').set_index('split').loc[SPLITS]
    assert len(speed)==counts.loc['train','Total'] and speed.notna().all()
    x=np.arange(3)
    fig, a=panels(3)
    title(a[0],'a','Future speed (training)')
    a[0].hist(speed,bins=40,color=BLUE,edgecolor='white',linewidth=.3)
    a[0].axvspan(55,65,color='green',alpha=.10)
    a[0].axvline(45,color=ROSE,ls='--',label='Threshold: 45 mph')
    a[0].axvline(speed.median(),color='#9A762D',ls=':',label=f'Median: {speed.median():.2f}')
    a[0].set(xlabel='Speed (mph)',ylabel='Frequency'); a[0].legend(loc='upper left'); grid(a[0])
    title(a[1],'b','Class frequencies')
    for offset,col,c in [(-.18,'Non-Congested',BLUE),(.18,'Congested',ROSE)]:
        bars=a[1].bar(x+offset,counts[col],.35,color=c,label=col); a[1].bar_label(bars,fontsize=8,padding=2)
    a[1].set(xticks=x,xticklabels=NAMES,ylabel='Observations',ylim=(0,9000)); a[1].legend(loc='upper right'); grid(a[1])
    title(a[2],'c','Class proportions')
    a[2].bar(x,counts['Non-Congested (%)'],color=BLUE,label='Non-congested')
    a[2].bar(x,counts['Congested (%)'],bottom=counts['Non-Congested (%)'],color=ROSE,label='Congested')
    for i,p in enumerate(counts['Congested (%)']):
        a[2].text(i,102,f'{p:.2f}%',ha='center',fontsize=9); a[2].text(i,48,f'{100-p:.2f}%',ha='center',color='white',fontsize=9)
    a[2].set(xticks=x,xticklabels=NAMES,ylabel='Proportion (%)',ylim=(0,112)); grid(a[2]); save(fig,'report_data_distribution')
    # Identical scales for validation and test metric panels.
    fig,a=panels(2)
    for ax,split,letter in zip(a,['validation','test'],'ab'):
        r=read(split+'_metrics').iloc[0]; title(ax,letter,split.title())
        bars=ax.bar(SHORT,r[METRICS].astype(float),color=BLUE); ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
        ax.set(ylabel='Score',ylim=(0,1.12)); grid(ax)
    save(fig,'report_classification_metrics')
    fig,a=panels(2)
    predictions={}
    for ax,split,letter in zip(a,['validation','test'],'ab'):
        p=read(split+'_predictions'); predictions[split]=p
        cm=read(split+'_confusion_matrix',index_col=0).to_numpy(dtype=int)
        assert np.array_equal(cm,confusion_matrix(p.actual_congested,p.predicted_congested,labels=[0,1]))
        norm=cm/cm.sum(axis=1,keepdims=True)
        im=ax.imshow(norm,vmin=0,vmax=1,cmap='Blues',aspect='auto'); title(ax,letter,split.title())
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f'{norm[i,j]:.2%}\n({cm[i,j]:,})',ha='center',va='center',color='white' if norm[i,j]>.55 else '#222222',fontsize=12)
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Non-congested','Congested'],yticklabels=['Non-congested','Congested'],xlabel='Predicted class',ylabel='Actual class')
    fig.colorbar(im,ax=list(a),shrink=.85,label='Within-class proportion'); save(fig,'report_confusion_matrices')
    # LD1 values are not exported as CSV. Preserve the original fitted projections exactly.
    fig,a=panels(2)
    for ax,split,letter in zip(a,['validation','test'],'ab'):
        ax.imshow(plt.imread(figures/(split+'_lda_projection.png'))); ax.axis('off'); title(ax,letter,split.title())
    save(fig,'report_lda_projections')
    fig,a=panels(3)
    b=read('baseline_comparison'); keys=['Precision','Recall','F1-score','Balanced Accuracy','MCC']; xx=np.arange(len(keys))
    title(a[0],'a','Classification metrics')
    for i,(label,c) in enumerate(zip(['Majority','Persistence','Fisher LDA'],[GREY,GOLD,BLUE])):
        a[0].bar(xx+(i-1)*.25,b.iloc[i][keys].astype(float),.24,label=label,color=c)
    a[0].set(xticks=xx,xticklabels=['Prec.','Recall','F1','BA','MCC'],ylim=(0,1.12),ylabel='Score'); a[0].legend(loc='upper center',ncol=2); grid(a[0])
    title(a[1],'b','Average precision')
    ap=read('average_precision_comparison')['Average Precision'].to_numpy()
    bars=a[1].barh(['Prevalence','Persistence','Current speed','Fisher LDA'],ap,color=[GREY,GOLD,SKY,BLUE]); a[1].bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
    a[1].set(xlim=(0,1.13),xlabel='Average precision'); a[1].invert_yaxis(); grid(a[1],'x')
    title(a[2],'c','Precision–recall curves')
    p=predictions['test']; t=read('test_transition_predictions')
    joined=p.merge(t[['time_utc','station_id','speed_t0','future_congested']],on=['time_utc','station_id'],validate='one_to_one')
    assert len(joined)==len(p) and np.array_equal(joined.actual_congested,joined.future_congested)
    ap_check={}
    for name,score,c,expected in [('Fisher LDA',joined.prob_congested,BLUE,ap[3]),('Current speed',-joined.speed_t0,ROSE,ap[2])]:
        precision,recall,_=precision_recall_curve(joined.actual_congested,score)
        actual=average_precision_score(joined.actual_congested,score); ap_check[name]={'stored':float(expected),'recomputed':float(actual)}
        if abs(actual-expected)>0.0005: raise ValueError(f'AP mismatch for {name}: {actual} vs {expected}')
        a[2].step(recall,precision,where='post',color=c,label=f'{name} ({expected:.3f})')
    a[2].axhline(ap[0],color=GREY,ls='--',label='Prevalence'); a[2].set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1.04)); a[2].legend(loc='lower left'); grid(a[2]); save(fig,'report_baseline_comparison')
    fig,a=panels(2)
    title(a[0],'a','Traffic state transitions')
    order=['Non-Congested -> Non-Congested','Non-Congested -> Congested','Congested -> Non-Congested','Congested -> Congested']
    t=read('congestion_transition_summary').set_index('transition_type').loc[order]
    rates=t['Recall / Accuracy Within Group']*100
    bars=a[0].barh(['Stable non-congested','New congestion','Recovery','Persistent congestion'],rates,color=[BLUE,ROSE,ROSE,BLUE]); a[0].invert_yaxis()
    a[0].bar_label(bars,labels=[f'{v:.1f}% ({c}/{n})' for v,c,n in zip(rates,t.Correct,t.Samples)],padding=3,fontsize=9); a[0].set(xlim=(0,135),xlabel='Correct classification (%)',xticks=[0,25,50,75,100]); grid(a[0],'x')
    title(a[1],'b','Congestion by sample retention')
    bias=read('selection_bias_summary')
    for offset,key,c in [(-.18,'Retained (model_row=1)',BLUE),(.18,'Excluded (model_row=0)',ROSE)]:
        values=bias[bias.Retained==key].set_index('split').loc[SPLITS,'Congested (%)']; bars=a[1].bar(x+offset,values,.35,color=c,label=key.split(' (')[0]); a[1].bar_label(bars,fmt='%.2f%%',padding=3,fontsize=9)
    a[1].set(xticks=x,xticklabels=NAMES,ylabel='Congested (%)',ylim=(0,24)); a[1].legend(); grid(a[1]); save(fig,'report_error_analysis')
    assert before==hashes(), 'Source files changed unexpectedly'
    audit={'source_files_unchanged':True,'source_file_count':len(before),'ap_check':ap_check,'projection_source':'Original LD1 PNGs, not recomputed','output_canvas_pixels':[3600,1170]}
    (out/'report_figure_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2)); print('Saved six figures to',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    main(parser.parse_args().root.resolve())
