from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
s=read(ROOT/'results/summary.csv'); b=read(ROOT/'results/table_B.csv')
reported=sorted([r for r in read(ROOT/'data/qin_table1_reported.csv') if r['model']=='SGRU'],key=lambda r:int(r['lead']))
reported_gru=sorted([r for r in read(ROOT/'data/qin_table1_reported.csv') if r['model']=='GRU'],key=lambda r:int(r['lead']))
def rows(model,metric):return sorted([r for r in s if r['model']==model and r['metric']==metric],key=lambda r:int(r['lead']))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
fig,axes=plt.subplots(2,2,figsize=(10,7.5),layout='constrained')
fig.get_layout_engine().set(wspace=0.075, hspace=0.075)
ax=axes[0,0]
ax.axvspan(.5,6.5,color='tab:red',alpha=.12,zorder=0)
ax.axvline(0,color='.4',lw=1,zorder=1)
# Separate label gutter and row baselines keep labels clear of all stems.
tracks=[('Qin et al. SI\ncentered',np.arange(-6,7),np.ones(13)/13,1.55,'tab:red','o'),
        ('Causal\ntrailing',np.arange(-12,1),np.ones(13)/13,.35,'tab:blue','s')]
assert all(len(x)==13 and np.allclose(w,1/13) for _,x,w,*_ in tracks)
for label,x,weights,base,color,marker in tracks:
 heights=weights*7.8
 ax.vlines(x,base,base+heights,color=color,lw=1.4,zorder=2)
 ax.plot(x,base+heights,marker,ms=4.5,color=color,zorder=3)
 ax.text(-18.15,base+.34,label,ha='left',va='center',fontsize=9,zorder=4)
ax.text(3.5,2.47,'Future',ha='center',fontsize=9)
ax.set(xlim=(-18.5,7),ylim=(-.08,2.7),yticks=[],xticks=[-12,-6,0,6],xlabel='Observation offset from forecast origin (months)')
ax.set_xticklabels(['−12','−6','0','+6'])
ax.text(-7,.02,'Each point has weight 1/13',ha='center',va='bottom',fontsize=8)
styles=[('SGRU-centered','SI-centered SGRU','tab:blue','o'),('SGRU-causal','Causal trailing SGRU','tab:orange','s'),('GRU','Plain GRU, same dates','tab:green','^')]
for ax,metric in [(axes[0,1],'R'),(axes[1,0],'RMSE')]:
 for model,label,color,marker in styles:
  r=rows(model,metric);x=np.array([int(v['lead']) for v in r]);y=np.array([float(v['mean']) for v in r]);sd=np.array([float(v['std']) for v in r])
  ax.plot(x,y,marker=marker,color=color,label=label,lw=1.5,ms=5)
  ax.fill_between(x,y-sd,y+sd,color=color,alpha=.15,linewidth=0)
 ax.plot(range(1,7),[float(r[metric]) for r in reported_gru],'v--',color='tab:purple',ms=4,lw=1.2,label='Qin et al., GRU')
 ax.set(xlabel='Lead (months)',xticks=range(1,7),ylabel='Pearson R' if metric=='R' else 'RMSE (PDO-index units)')
 if metric=='R':
  ax.plot(range(1,7),[float(r['R']) for r in reported],'D--',color='.25',ms=4.5,lw=1.3,label='Qin et al., SGRU')
  ax.set_ylim(.2,1.06)
  ax.legend(frameon=False,fontsize=8,loc='lower left')
 else:
  ax.set_ylim(.42,1.33)
  ax.legend(frameon=False,fontsize=7.8,loc='upper left',bbox_to_anchor=(.01,.92))
ax=axes[1,1];r=sorted([r for r in b if r['metric']=='R'],key=lambda r:int(r['lead']));v=np.array([float(i['delta_mean']) for i in r]);lo=np.array([float(i['time_ci_low']) for i in r]);hi=np.array([float(i['time_ci_high']) for i in r])
ax.errorbar(range(1,7),v,yerr=[v-lo,hi-v],fmt='o-',color='tab:blue',capsize=4,lw=1.4,ms=5)
ax.axhline(0,color='.4',ls='--',lw=.8)
ax.set(xlabel='Lead (months)',ylabel=r'$R_{\mathrm{centered}}-R_{\mathrm{causal}}$',xticks=range(1,7),ylim=(-.04,.78))
ax.text(.15,.975,'95% time-block intervals',transform=ax.transAxes,va='top',fontsize=9)
for ax, panel in zip(axes.flat, ['(a)', '(b)', '(c)', '(d)']):
 ax.text(.02,.98,panel,transform=ax.transAxes,ha='left',va='top',fontsize=11,fontweight='bold',zorder=10)
for ext in ['png','pdf']:
 fig.savefig(OUT/f'figure1.{ext}',dpi=450)
plt.close(fig)

