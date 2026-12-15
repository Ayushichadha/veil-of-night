"""Rebuild Figure G1 from matched, one-step grid transfers."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df=pd.read_csv('sweep.csv')
df['endpoint']=(df.wrap_clean_tv+df.clip_clean_tv)/2
df['gate']=(df.wrap_clean_gate+df.clip_clean_gate)/2
ink,teal,orange='#142c42','#00786f','#bd502c'
plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.left':False,
    'axes.spines.top':False,'axes.spines.bottom':False,'text.color':ink,
    'ytick.color':ink,'xtick.color':ink,'axes.labelcolor':ink,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(7,2.55))
for ax,metric,title,color in zip(axes,['gate','endpoint'],
        ['First-step routing error','Twelve-step endpoint error'],[orange,teal]):
    table=df.pivot(index='k',columns='seed',values=metric)
    assert table.shape==(10,24)
    ax.plot(table.index,table.to_numpy(),c='#9cacbb',lw=.65,alpha=.55)
    ax.plot(table.index,table.mean(axis=1),color=color,lw=1.85,marker='o',markersize=4)
    ax.set_xticks(np.arange(1,11))
    ax.set_yscale('log')
    t=np.array([.01,.02,.04,.08,.16,.32,.64])
    t=t[(t>table.min().min()*.75)&(t<table.max().max()*1.3)]
    ax.set_yticks(t,labels=[f'{v:.2f}' for v in t])
    ax.set_xlabel('Active sources in training')
    ax.set_title(title,color=ink,fontsize=10,weight='bold',pad=7)
    ax.set_axisbelow(True)
    ax.minorticks_off()
    ax.tick_params(length=0,pad=4)
    ax.grid(axis='y',lw=.5,color='#d6dee3')
fig.tight_layout(w_pad=1.4,pad=.5)
fig.savefig(Path('../../paper')/'sweep.pdf')
