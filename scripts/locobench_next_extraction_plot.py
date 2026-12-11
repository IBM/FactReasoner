"""Render the checked X1 summaries without recomputing graphs or calling models."""
from pathlib import Path
import json
import numpy as np


def render(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    result=json.loads((folder/'analysis.json').read_text())
    models=[('graph_gpt6','GPT-6','#b9d5e8'),('graph_gptoss','gpt-oss','#f2c9b4'),('graph_llama','Llama 3.3','#c5dfbf')]
    cats=[('exact','Exact recovery'),('missed','Missed'),('wrong_coupling','Wrong coupling'),('wrong_direction','Wrong direction'),('ambiguous','Ambiguous')]
    fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    for ax,stratum in zip(axs,['edited','background']):
        for j,(arm,name,color) in enumerate(models):
            s=result['summaries'][f'historical_full_release/{arm}/ALL/{stratum}'];vals=[s[cat+'_family_balanced'] for cat,_ in cats]
            ys=np.arange(len(cats))+(j-1)*.23;x=np.array([v['value'] for v in vals]);lo=np.array([v['lo'] for v in vals]);hi=np.array([v['hi'] for v in vals])
            ax.barh(ys,x,.21,color=color,edgecolor='#777777',linewidth=.4,label=name)
            ax.errorbar(x,ys,xerr=np.array([np.maximum(0,x-lo),np.maximum(0,hi-x)]),fmt='none',color='#333333',linewidth=1,capsize=2)
        ax.set(title=stratum.capitalize()+' positive pairs',yticks=range(len(cats)),yticklabels=[label for _,label in cats],xlabel='Positive pairs (%; family balanced)',xlim=(-1,103))
        ax.invert_yaxis();ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.legend(loc='lower right',fontsize=8)
    fig.savefig(folder/'extraction_errors.pdf');fig.savefig(folder/'extraction_errors.png',dpi=170);plt.close(fig)

if __name__=='__main__':render(Path(__file__).resolve().parents[1]/'results/locobench_arr_next_package_20261210/extraction')
