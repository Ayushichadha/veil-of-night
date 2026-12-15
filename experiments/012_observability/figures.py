from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np

mpl.rcParams.update({'font.size':9, 'axes.spines.right':False,
                     'axes.spines.top':False, 'axes.spines.left':False,
                     'axes.edgecolor':'#c6ccd3', 'text.color':'#142c42',
                     'ytick.color':'#41596b','xtick.color':'#41596b',
                     'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlecolor':'#142c42'})
out=Path('../../paper')
out.mkdir(exist_ok=True)
teal,ink,red='#00786F','#273C5B','#BE562A'
f=pd.read_csv('followup.csv').query("step==1200 and model=='direct' and h==.55")
fig,axes=plt.subplots(1,3,figsize=(7.0,2.24))
for ax,col,title in zip(axes,['regular','gate','transfer'],['Observed endpoint','Hidden routing','16-step transfer']):
    a=[f[(f.depth==d)&(f.policy==p)].sort_values('seed')[col].values
       for d,p in [(1,'regular'),(1,'edit'),(2,'regular')]]
    ax.set_title(title,fontsize=10,pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e2e8ee')
    for vals in zip(*a):
        ax.plot(range(3),vals,c='#c5d1d8',lw=.6,zorder=1)
    for i,(v,c) in enumerate(zip(a,[red,teal,ink])):
        ax.scatter([i]*len(v),v,s=9,color=c,alpha=.6,linewidth=0)
        ax.plot([i-.15,i+.15],[np.mean(v)]*2,c=c,lw=2.5)
        ax.text(i,v.max()+.014,f'{np.mean(v):.3f}',ha='center',fontsize=8,color=c)
    ax.set(ylim=(0,.53),yticks=[0,.2,.4],xticks=[0,1,2],xticklabels=['One','Edit','Two'],xlim=(-.42,2.42))
    ax.tick_params(length=0,pad=4)
axes[0].set_ylabel('Total variation')
fig.tight_layout(pad=.45)
fig.savefig(out/'transfer.pdf')
plt.close(fig)
