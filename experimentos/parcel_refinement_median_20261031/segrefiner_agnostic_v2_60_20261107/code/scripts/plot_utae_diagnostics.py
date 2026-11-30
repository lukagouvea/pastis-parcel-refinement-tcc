"""Render the saved transfer diagnostics without recomputing predictions."""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib.pyplot as plt

root=Path(sys.argv[1]);d=json.loads((root/'summary.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(16,5.8),gridspec_kw={'width_ratios':[1.05,1.15,1.25]})
colors=['#697b8c','#1b8a6b','#dc963c'];x=np.arange(2);width=.24
for j,(name,label,color) in enumerate(zip(['utae','segrefiner','erosion1'],['U-TAE','SegRefiner','Erosão 1 px'],colors)):
    values=[100*d['point_metrics'][name]['iou'],100*d['original_semantic_target_no_artificial_margin'][name]['iou']]
    bars=axes[0].bar(x+(j-1)*width,values,width,color=color,label=label)
    axes[0].bar_label(bars,labels=[f'{v:.2f}' for v in values],padding=3,fontsize=8)
axes[0].set_xticks(x,['Parcelas\ncom margens','Agricultura\nsem margens']);axes[0].set_ylim(0,100)
axes[0].set_ylabel('IoU (%)');axes[0].set_title('O objetivo muda a conclusão',fontsize=12)
axes[0].legend(frameon=False,loc='upper center',fontsize=7,ncol=3,columnspacing=.7,handlelength=1.2)
values=[100*d['point_metrics']['utae']['ap50'],100*d['class_aware_diagnostic']['ap50'],100*d['point_metrics']['segrefiner']['ap50'],100*d['point_metrics']['erosion1']['ap50']]
bars=axes[1].bar(range(4),values,color=[colors[0],'#9163ad',colors[1],colors[2]])
axes[1].bar_label(bars,labels=[f'{v:.2f}' for v in values],padding=4,fontsize=9)
axes[1].set_xticks(range(4),['U-TAE\nbinária','U-TAE\npor classe*','SegRefiner','Erosão\n1 px'],fontsize=8)
axes[1].set_ylim(0,20);axes[1].set_ylabel('AP50 com confiança U-TAE (%)');axes[1].set_title('Agrupar regiões afeta o AP',fontsize=12)
keys=['iou','boundary_iou','precision','recall','ap50','ar50'];display=['IoU','Boundary IoU','Precisão','Recall','AP50','AR50']
point=np.array([100*(d['point_metrics']['segrefiner'][k]-d['point_metrics']['utae'][k]) for k in keys])
ci=np.array([d['uncertainty']['spatial_20000m']['delta_vs_utae']['segrefiner'][k]['ci95_pp'] for k in keys]);y=np.arange(len(keys))
axes[2].errorbar(point,y,xerr=np.stack((point-ci[:,0],ci[:,1]-point)),fmt='o',color=colors[1],capsize=4)
axes[2].axvline(0,color='#888',lw=1,ls='--');axes[2].set_yticks(y,display);axes[2].invert_yaxis()
axes[2].set_xlabel('SegRefiner − U-TAE (p.p.)');axes[2].set_title('Ganho e IC95% por blocos de 20 km',fontsize=12)
for ax in axes:
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y' if ax is not axes[2] else 'x',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('Diagnósticos da transferência U-TAE → SegRefiner — fold 5, 496 patches',fontsize=15,y=.98)
fig.text(.5,.02,'* Componentes conectados de cada classe preservados como regiões; não são instâncias verdadeiras garantidas.\nControles exploratórios fixos; sem novo treino, ajuste de limiar ou seleção de pesos no teste.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.1,1,.94]);fig.savefig(root/'diagnosticos.png',dpi=170);fig.savefig(root/'diagnosticos.pdf');plt.close(fig)
