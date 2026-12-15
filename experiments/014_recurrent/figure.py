"""Regenerate the paired seed comparison from the two independent program tests."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import pandas as pd
import numpy as np

ink='#162E42'
teal='#00766F'
orange='#B35225'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.titlecolor':ink,
                     'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink})
fig,axs=plt.subplots(1,2,figsize=(9,3.5))
a=pd.read_csv('aligned.csv').query('graph=="repeat" and d==3 and path=="native"')
w=a.pivot(index='seed',columns='arm',values='mse')
b=pd.read_csv('state.csv')
t=b[(b.train==b.test)&(b.d==12)].groupby(['seed','test']).mse.mean().unstack()
for ax,data,cols,names,title,lo,hi,ticks in [
    (axs[0],w,['raw','balanced'],['Ordinary loss','Corrected loss'],
     '3 steps   /   20 nodes',.008,.8,[.01,.02,.05,.1,.2,.5]),
    (axs[1],t,['vector','scalar'],['Vector state','Scalar feedback'],
     '12 steps   /   24 nodes',.02,22,[.03,.1,.3,1,3,10])]:
    ax.set_yscale('log')
    ax.set_ylim(lo,hi)
    ax.set_xlim(-.4,1.4)
    y=data[cols].to_numpy()
    ax.plot([0,1],y.T,color='#A7B6C0',lw=.8,alpha=.7)
    ax.plot([0,1],y.mean(0),color=ink,lw=1.8,zorder=3)
    for i,c in enumerate([orange,teal]):
        ax.scatter(np.full(len(y),i),y[:,i],s=12,color=c,alpha=.5,zorder=2)
        ax.scatter(i,y[:,i].mean(),marker='D',s=74,color=c,edgecolor='white',zorder=4)
        ax.annotate(f'{y[:,i].mean():.3f}',(i,y[:,i].mean()),ha='right' if i==0 else 'left',
                    xytext=(-10 if i==0 else 10,-3.5),textcoords='offset points',color=c,weight='bold')
    ax.set_xticks([0,1],names)
    ax.set_yticks(ticks,[f'{v:g}' for v in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DCE3E8',lw=.65)
    ax.set_title(title,loc='left',weight='bold',pad=12,fontsize=12)
    ax.tick_params(length=0,pad=6)
    for side in ax.spines.values():
        side.set_visible(False)
axs[0].set_ylabel('Mean squared error   (log scale)',labelpad=10)
fig.tight_layout(pad=1,w_pad=3)
fig.savefig('paired.png',dpi=180)
