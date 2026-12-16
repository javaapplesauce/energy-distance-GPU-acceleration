"""Plot observed exploratory summaries; no fabricated error bars or final speed claims."""
import json
from pathlib import Path
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]
folder=root/'results/fused/exploratory'
synthetic=json.loads((folder/'synthetic_summary.json').read_text())
public=json.loads((folder/'public_base_balanced_summary.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={'width_ratios':[1.3,1]})
colors=['#5470c6','#2ca58d']
x=np.arange(3)
for i,(base,fused,label) in enumerate([('torch_reduce','fused_reduce_128','Distance + means'),('torch_cross','fused_cross_128','Full cross term')]):
 values=[c['micro_cuda_ms'][base]/c['micro_cuda_ms'][fused] for c in synthetic['cases']]
 bars=axes[0].bar(x+(i-.5)*.34,values,.32,label=label,color=colors[i])
 axes[0].bar_label(bars,labels=[f'{v:.2f}x' for v in values],padding=3,fontsize=9)
axes[0].axhline(1,color='#777777',linestyle='--',lw=1)
axes[0].set_xticks(x,['Singleton\nB8 C64 L16 M1','Short\nB8 C64 L32 M64','128-token clouds\nB16 C128 L128 M128'])
axes[0].set_ylim(0,4.5);axes[0].set_ylabel('PyTorch time / fused time (higher is faster)')
axes[0].set_title('Synthetic: fusion helps larger matrices',loc='left',fontsize=12)
axes[0].legend(frameon=False,fontsize=9,loc='upper left')
small=next(s for s in public['subsets'] if s['name']=='small')
for i,backend in enumerate(['torch','numba']):
 vals=np.array(small['raw_s'][backend])*1000
 median=statistics.median(vals)
 axes[1].bar(i,median,width=.6,color=colors[i],alpha=.85)
 axes[1].scatter(i+np.linspace(-.13,.13,len(vals)),vals,c='#222222',s=20,zorder=3)
 axes[1].text(i,median+22,f'{median:.1f} ms',ha='center',fontsize=10)
axes[1].set_xticks([0,1],['PyTorch','Fused (128 threads)'])
axes[1].set_ylabel('Scoring + top-k wall time (ms; lower is faster)')
axes[1].set_ylim(0,1050)
axes[1].set_title('Public DistilBERT: 50 queries x 1,000 docs',loc='left',fontsize=12)
axes[1].text(.5,1000,'1.05x median speedup; NDCG@10 unchanged',ha='center',fontsize=9)
for ax in axes:
 ax.spines[['top','right']].set_visible(False)
 ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('EXPLORATORY T4 RESULTS — trained-model / report50k validation pending',fontsize=12,fontweight='bold',y=1.02)
fig.text(.01,-.02,'FP32 / CUDA 12.8 / torch 2.10; fused: 128 threads; synthetic: 20 warmups, 100 repeats. Public retrieval: 3 warmups, 6 repeats/backend, alternating AB/BA.\nEncoding excluded. Dimension 768; token limit 128; retrieval batch 128, 4 GB budget, k=1000. Raw retrieval points shown.',fontsize=8)
fig.tight_layout()
fig.savefig(folder/'fused_exploratory_results.png',dpi=180,bbox_inches='tight')
fig.savefig(folder/'fused_exploratory_results.pdf',bbox_inches='tight')
print(folder/'fused_exploratory_results.png')
