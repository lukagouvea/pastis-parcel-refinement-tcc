"""Automatic SAMRefiner tables, five-fold examples and posthoc extremes."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch,Rectangle
from parcel_hrnet.engine import digest,save_json
from parcel_mixed.campaign import read,verify_seal,seal_outputs
from .campaign import PRODUCERS,METRICS,sample,selected

NAVY='#173247';MUTED='#526474'
LABELS=dict(iou='IoU',boundary_iou='Boundary IoU',precision='Precisão',recall='Recall',ap='AP50',ar='AR50')


def number(x,signed=False):return (f'{x:+.3f}' if signed else f'{x:.3f}').replace('.',',')


def generate(root):
    root=Path(root);verify_seal(root,root);summary=read(root/'summary.json')
    sys.path.insert(0,str(root/'code/artifact_templates'))
    import panel_style as panel
    import table_style as table
    out=root/'visuals';out.mkdir(exist_ok=True);(out/'extremos').mkdir(exist_ok=True)
    proofs=read(root/'cache_provenance.json');config=read(root/'config.json');splits=read(root/'splits.json')
    all_records={p:[] for p in PRODUCERS};lookup={};sources={}
    for split in range(1,6):
        for row in splits[str(split)]['test']:lookup[row['patch_id']]=(split,row)
        for p in PRODUCERS:
            run=root/f'test/split_{split}/{p}';seal=read(run/'completion.json')
            path=run/'evaluation/per_patch.json'
            if digest(path)!=seal['files']['evaluation/per_patch.json']:raise ValueError('Patch metrics changed')
            sources[str(path)]=digest(path)
            all_records[p]+=[dict(split=split,**r) for r in read(path)]
    def record(pid):
        split,row=lookup[pid];s=sample(root,row,'hrnet');target=s['encoded_target'];masks={};scores={}
        for p in PRODUCERS:
            run=root/f'test/split_{split}/{p}';seal=read(run/'completion.json')['files'];cache=Path(config['producers'][p])
            before=f'coarse/official_out_of_fold/masks/{pid}.npy';after=f'evaluation/masks/{pid}.npy'
            for stage,path,expected in [('before',cache/before,proofs[p][before]),('after',run/after,seal[after])]:
                if digest(path)!=expected:raise ValueError('Panel export changed')
                sources[str(path)]=expected;masks[p+'_'+stage]=np.load(path,allow_pickle=False).astype(bool)
            raw=next(r for r in all_records[p] if r['patch_id']==pid)
            for stage,side in [('before','coarse'),('after','refined')]:
                mask=masks[p+'_'+stage];valid=target!=19;truth=target==1
                value=int((mask&truth&valid).sum())/max(int(((mask|truth)&valid).sum()),1)
                if not np.isclose(value,raw[side]['iou'],atol=1e-12,rtol=0):raise ValueError('Panel IoU mismatch')
                scores[p+'_'+stage]=value
        changed=np.zeros(target.shape,bool)
        for p in PRODUCERS:changed|=(masks[p+'_before']!=masks[p+'_after'])&(target!=19)
        return dict(id=pid,fold=row['fold'],split=split,rgb=s['image'].numpy().transpose(1,2,0),target=target,
            masks=masks,scores=scores,roi=panel.choose_roi(changed),params=selected(root,split))
    chosen=[record(r['id']) for r in read(root/'comparison_patches.json')]
    chosen.sort(key=lambda r:r['fold'])
    extremes=[];excluded=set()
    for p in PRODUCERS:
        items=all_records[p];key=lambda r:r['refined']['iou']-r['coarse']['iou']
        best=min(items,key=lambda r:(-key(r),r['patch_id']));worst=min(items,key=lambda r:(key(r),r['patch_id']))
        excluded|={best['patch_id'],worst['patch_id']}
        extremes.append((p,best,worst))
    random_pid=int(np.random.default_rng(20261113).choice(sorted(set(lookup)-excluded)))
    diagnostic=[]
    for p,best,worst in extremes:
        for label,pid in [('Maior ganho',best['patch_id']),('Maior queda',worst['patch_id']),('Aleatório',random_pid)]:
            diagnostic.append(dict(producer=p,category=label,record=record(pid)))
    def save(fig,name,bundles):
        path=out/name;path.parent.mkdir(exist_ok=True)
        fig.savefig(str(path)+'.png',dpi=200,facecolor='white');fig.savefig(str(path)+'.pdf',facecolor='white')
        fig.savefig(str(path)+'_preview.png',dpi=85,facecolor='white')
        for pdf in bundles:pdf.savefig(fig,facecolor='white')
        plt.close(fig)
    def legend(fig,zoom):
        patches=[Patch(facecolor=panel.COLORS[k],label=t) for k,t in [('tp','Parcela correta'),('fp','Falso positivo'),('fn','Falso negativo'),('void','Área ignorada')]]
        if not zoom:patches.append(Patch(facecolor='none',edgecolor=panel.COLORS['roi'],label='Região ampliada'))
        fig.legend(handles=patches,loc='lower center',bbox_to_anchor=(.54,.043),ncol=len(patches),frameon=False,fontsize=10)
    def panels(records,bundles,zoom=False,diagnostic_mode=False):
        n=len(records);cols=4 if diagnostic_mode else 6
        fig,axes=plt.subplots(n,cols,figsize=(15 if diagnostic_mode else 20,22 if diagnostic_mode else 16),squeeze=False)
        fig.subplots_adjust(left=.16 if diagnostic_mode else .08,right=.99,top=.89,bottom=.08,wspace=.12,hspace=.28)
        title='SAMRefiner · melhor, pior e aleatório' if diagnostic_mode else 'SAMRefiner · validação cruzada'
        fig.text(.54,.975,title,ha='center',va='top',fontsize=22,weight='bold',color=NAVY)
        fig.text(.54,.947,'RGB da mediana temporal | Configuração selecionada na validação de cada split | HRNet e U-Net2D',ha='center',fontsize=11,color=MUTED)
        subtitle='Regiões ampliadas; IoU anotada corresponde ao patch inteiro.' if zoom else ('Extremos de ΔIoU por segmentador entre os 2.433 patches; mesmo exemplo aleatório.' if diagnostic_mode else 'Mesmos cinco exemplos do relatório Cascade; um patch de cada fold de teste.')
        fig.text(.54,.924,subtitle,ha='center',fontsize=10.5,color=MUTED)
        titles=['Imagem RGB','Referência','Antes','Depois · SAMRefiner'] if diagnostic_mode else ['Imagem RGB','Referência','HRNet · antes','HRNet · depois','U-Net2D · antes','U-Net2D · depois']
        for ax,title in zip(axes[0],titles):ax.set_title(title,fontsize=11,color=NAVY,pad=8)
        for i,item in enumerate(records):
            r=item['record'] if diagnostic_mode else item;target=r['target'];keys=([item['producer']+'_before',item['producer']+'_after'] if diagnostic_mode else list(panel.ORDER))
            images=[r['rgb'],panel.error_image(target==1,target)]+[panel.error_image(r['masks'][k],target) for k in keys]
            roi=r['roi']
            if diagnostic_mode:roi=panel.choose_roi((r['masks'][keys[0]]!=r['masks'][keys[1]])&(target!=19))
            x,y,w,h=roi
            for col,(ax,im) in enumerate(zip(axes[i],images)):
                ax.imshow(im[y:y+h,x:x+w] if zoom else im,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
                for spine in ax.spines.values():spine.set_color('#dae2e8');spine.set_linewidth(.7)
                if not zoom:ax.add_patch(Rectangle((x-.5,y-.5),w,h,fill=False,ec=panel.COLORS['roi'],lw=.9))
                if col>=2:ax.text(.5,-.035,'IoU '+number(100*r['scores'][keys[col-2]])+'%',transform=ax.transAxes,ha='center',va='top',fontsize=9,color=NAVY)
            pos=axes[i,0].get_position();params=r['params']
            text=(('HRNet' if item['producer']=='hrnet' else 'U-Net2D')+'\n'+item['category']+'\n') if diagnostic_mode else ''
            text+=f'Fold {r["fold"]}\nPatch {r["id"]}\nSAM-{params["backbone"][-1].upper()} · {params["iterations"]} it.'
            fig.text(.012,(pos.y0+pos.y1)/2,text,va='center',fontsize=10.5,weight='bold',color=NAVY)
        legend(fig,zoom)
        fig.text(.54,.026,'Verde: TP; laranja: FP; rosa: FN. Margem como fundo; void ignorado. Zoom de 48 × 48 nos pixels mais alterados.',ha='center',fontsize=9,color=MUTED)
        fig.text(.54,.012,'Seleção dos extremos após o teste é diagnóstica e não representa o desempenho médio.' if diagnostic_mode else 'Seleção dos patches originalmente feita por GT, sem consultar os resultados. Coarses OOF existentes reutilizadas.',ha='center',fontsize=9,color=MUTED)
        name=('extremos/painel_extremos' if diagnostic_mode else 'painel')+('_ampliado' if zoom else '_completo')
        save(fig,name,bundles)
    def table_page(bundles):
        rows=[]
        for key in METRICS:
            row=[LABELS[key]]
            for p in PRODUCERS:
                for side in ['coarse','refined','paired_gains']:
                    v=summary['aggregate'][p][side][key];row.append(number(100*v['mean'],side=='paired_gains')+' ± '+number(100*v['std']))
            rows.append(row)
        fig=plt.figure(figsize=(21,11),facecolor='white')
        fig.text(.5,.96,'SAMRefiner · antes e depois na validação cruzada',ha='center',fontsize=23,weight='bold',color=NAVY)
        fig.text(.5,.916,'Cinco folds · 2.433 patches · média ± desvio padrão amostral | RGB | Gridsearch em validação',ha='center',fontsize=12,color=MUTED)
        for center,title in [(.38,'Coarse da HRNet'),(.76,'Coarse da U-Net2D')]:fig.text(center,.86,title,ha='center',fontsize=14,weight='bold',color=NAVY)
        table.style_table(fig.add_axes([.045,.50,.91,.32]),rows,['Métrica','Antes (%)','Depois (%)','Δ (p.p.)','Antes (%)','Depois (%)','Δ (p.p.)'],[.16]+[.14]*6)
        fig.text(.045,.466,'DP entre os cinco folds (n=5). Δ: diferenças pareadas por fold, calculadas antes do arredondamento. AP50 usa confiança própria.',fontsize=10.5,color=MUTED)
        param_rows=[]
        for split in range(1,6):
            p=selected(root,split);param_rows.append([str(split),str(fold_spec_local(split)),p['backbone'],str(p['strength']),str(p['gamma']),str(p['iterations'])])
        fig.text(.045,.405,'Parâmetros escolhidos na validação · comuns aos dois segmentadores',fontsize=16,weight='bold',color=NAVY)
        table.style_table(fig.add_axes([.045,.12,.91,.25]),param_rows,['Split','Fold de teste','Backbone','Strength','Gamma','Iterações'],[.12,.16,.20,.18,.17,.17])
        fig.text(.5,.07,'36 combinações por split: SAM-B/H × strength 8/30/60 × gamma 1/4 × iterações 1/3/5. Validação: 24 patches por split.',ha='center',fontsize=10.5,color=MUTED)
        fig.text(.5,.038,'OOF existente reutilizado; permanecem dependências indiretas dos folds de teste. Não é avaliação externa independente.',ha='center',fontsize=10,color=MUTED)
        save(fig,'tabela_metricas',bundles)
    def fold_spec_local(split):
        from parcel_cascade.folds import fold_spec
        return fold_spec(split)['test'][0]
    with PdfPages(out/'paineis_e_metricas.pdf') as full,PdfPages(out/'extremos/melhor_pior_aleatorio.pdf') as extra:
        table_page([full]);panels(chosen,[full]);panels(chosen,[full],zoom=True)
        panels(diagnostic,[full,extra],diagnostic_mode=True);panels(diagnostic,[full,extra],zoom=True,diagnostic_mode=True)
    save_json(out/'provenance.json',dict(comparison_patches=[r['id'] for r in chosen],random_extreme_panel=random_pid,
        extremes=[dict(producer=r['producer'],category=r['category'],patch_id=r['record']['id']) for r in diagnostic],
        input_sha256=sources,source_sha256=digest(root/'source_provenance.json'),selection_sha256=digest(root/'selection.json')))
    (out/'README.md').write_text('# SAMRefiner: tabelas e painéis\n\n[Relatório completo](paineis_e_metricas.pdf) · [Tabela](tabela_metricas.png) · [Painel](painel_completo.png) · [Ampliações](painel_ampliado.png) · [Extremos](extremos/melhor_pior_aleatorio.pdf)\n\nMédia ± DP amostral dos cinco folds, diferenças pareadas. Mesmos exemplos aleatórios por fold do relatório Cascade. Extremos por ΔIoU próprios do SAMRefiner, separados por produtor; sorteio compartilhado de um exemplo não extremo, seed20261113.\n')
    seal_outputs(out,root,extras=['provenance.json','README.md'],folders=['extremos'])
    # Add all top-level visual outputs without including the completion itself.
    proof=read(out/'completion.json');proof['files'].update({p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='completion.json'})
    save_json(out/'completion.json',proof)
    print('VISUALS COMPLETE',str(out),flush=True)
