"""Rebuild the fixed-map and transfer figure from study 013."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({'font.size':9, 'axes.spines.right':False,'axes.spines.left':False,
    'axes.spines.top':False,'axes.spines.bottom':False,'axes.edgecolor':'#c6ccd3',
    'text.color':'#142c42','ytick.color':'#41596b','xtick.color':'#41596b',
    'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlecolor':'#142c42'})
teal,ink,red,grey='#00786F','#273C5B','#BE562A','#bdcbd3'
df=pd.read_csv('fixed.csv')
fig,axs=plt.subplots(1,2,figsize=(7.15,2.35),gridspec_kw={'width_ratios':[1,1.7]})
ax=axs[0]
for row in [0,1]:
    for i in range(6):
        j=(i+1)%6 if row==0 else (i//3)*3+(i+1)%3
        def coords(k):
            if row==0:
                return np.array([.97*np.cos(k*np.pi/3),.47*np.sin(k*np.pi/3)+1.05])
            return np.array([.48*np.cos(k*2*np.pi/3+np.pi/2)+.67*(-1 if k<3 else 1),
                             .46*np.sin(k*2*np.pi/3+np.pi/2)-.55])
        pt=coords(i)
        ax.plot(*np.stack([pt,coords(j)]).T,c=grey,lw=1.7,zorder=0)
        ax.scatter(*pt,s=182,color=teal if row else (red if i%2==0 else ink),zorder=2)
        ax.text(*pt,('+' if i%2==0 else '−') if row==0 else str(i+1),
                va='center',ha='center',color='white',fontsize=9,fontweight='bold')
ax.text(0,1.77,'Even cycle',ha='center',weight='bold')
ax.text(0,.14,'Triangles',ha='center',weight='bold')
ax.set(xlim=(-1.4,1.4),ylim=(-1.1,2.06))
ax.axis('off')
ax=axs[1]
for j,(name,lab) in enumerate(zip(['bach','phones','seattle','sf'],['Bach','CMUdict','Seattle','San Francisco'])):
    sub=df[df.dataset==name].groupby('arm')[['brier1','brier4']].mean()
    d=(sub.loc['depth']-sub.loc['cycle'])*1000
    ax.plot(d,[3-j,3-j],lw=1.6,color=grey,zorder=1)
    for k,c in enumerate([red,teal]):
        ax.scatter(d.iloc[k],3-j,c=c,s=37,zorder=2,marker='o' if k==0 else 's',
                   label=['Next event','Four ahead'][k] if j==0 else None)
ax.axvline(0,lw=.9,color=ink,ls=':')
ax.set(yticks=range(4),yticklabels=['San Francisco','Seattle','CMUdict','Bach'],
       xticks=[-15,-10,-5,0,5,10,15,20],xlim=(-19,21),ylim=(-.5,3.6))
ax.tick_params(length=0,pad=3)
ax.set_xlabel('Change in Brier score × 1,000   (lower is better)',fontsize=8)
ax.legend(loc='lower center',bbox_to_anchor=(.5,.98),ncol=2,frameon=False,fontsize=8,
          handletextpad=.15,columnspacing=.9,borderpad=0)
fig.tight_layout(pad=.55)
out=Path('../../paper')
out.mkdir(exist_ok=True)
fig.savefig(out/'generalization.pdf')
