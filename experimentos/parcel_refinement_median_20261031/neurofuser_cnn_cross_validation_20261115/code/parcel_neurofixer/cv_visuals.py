"""Verified before/after CV tables and panels, matching previous parcel reports."""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch,Rectangle
import numpy as np

from parcel_hrnet.engine import digest,save_json
from parcel_cascade.preservation import transition_counts
from .campaign import read,METRICS
from .cross_validation import verify_case,aggregate_metrics

NAVY='#173247';MUTED='#526474'
LABELS=dict(iou='IoU',boundary_iou='Boundary IoU',precision='Precision',recall='Recall',ap='AP50',ar='AR50')


def number(value,signed=False):return (f'{value:+.3f}' if signed else f'{value:.3f}').replace('.',',')


def styled_table(ax,rows,headers,widths,size=10):
    ax.axis('off');t=ax.table(cellText=rows,colLabels=headers,colWidths=widths,cellLoc='center',loc='center')
    t.auto_set_font_size(False);t.set_fontsize(size);t.scale(1,2)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor('#d8dee7')
        if r==0:cell.set_facecolor('#18344c');cell.set_text_props(color='white',weight='bold')
        else:cell.set_facecolor('#f0f5f8' if r%2 else 'white')


def save(fig,out,name):
    fig.savefig(out/(name+'.png'),dpi=200,facecolor='white')
    fig.savefig(out/(name+'_preview.png'),dpi=80,facecolor='white');plt.close(fig)


def tables(summary,out):
    values=summary['aggregate'];rows=[]
    for key in METRICS:
        rows.append([LABELS[key]]+[number(100*values[s][key]['mean'],s=='paired_gains')+' ± '+number(100*values[s][key]['std']) for s in ['coarse','refined','paired_gains']])
    fig=plt.figure(figsize=(14,5.4));fig.text(.5,.96,'NeuroFuser CNN · antes e depois do CascadePSP',ha='center',va='top',fontsize=20,weight='bold',color=NAVY)
    fig.text(.5,.88,f'Validação cruzada · cinco folds de teste · {summary["patches"]:,} patches'.replace(',','.'),ha='center',fontsize=12,color=MUTED)
    styled_table(fig.add_axes([.04,.21,.92,.59]),rows,['Métrica','Antes (%)','Depois (%)','Δ (p.p.)'],[.25,.25,.25,.25],12)
    fig.text(.5,.13,'Média não ponderada ± DP amostral entre cinco folds (n = 5; ddof = 1).',ha='center',fontsize=10,color=MUTED)
    fig.text(.5,.08,'Δ: média ± DP das diferenças pareadas por fold, antes do arredondamento.',ha='center',fontsize=10,color=MUTED)
    fig.text(.5,.035,'Cascade específico de cada split · Pré-treino sintético + 80/20 e BCE + Edge',ha='center',fontsize=10,color=MUTED)
    save(fig,out,'tabela_medias')
    rows=[]
    for split,row in sorted(summary['folds'].items(),key=lambda item:item[1]['result']['test_fold']):
        result=row['result']
        for side,title in [('coarse','Antes'),('refined','Depois')]:
            rows.append([f'{result["test_fold"]}',title]+[number(100*result['metrics'][side][k]) for k in METRICS])
    fig=plt.figure(figsize=(15,7));fig.text(.5,.96,'NeuroFuser CNN · resultados por fold de teste',ha='center',va='top',fontsize=20,weight='bold',color=NAVY)
    styled_table(fig.add_axes([.035,.14,.93,.70]),rows,['Fold','Etapa']+[LABELS[k] for k in METRICS],[.06,.12]+[.1366667]*6,11)
    fig.text(.5,.075,'Valores em % · Cada fold usa seu próprio segmentador e o Cascade correspondente.',ha='center',fontsize=11,color=MUTED)
    fig.text(.5,.035,'Resultados do split com teste no fold 5 reutilizados integralmente.',ha='center',fontsize=10,color=MUTED)
    save(fig,out,'tabela_folds')


def panel(records,out,style,name,zoom=False,extremes=False):
    n=len(records);fig,axes=plt.subplots(n,4,figsize=(14.5,3.05*n+2.2),squeeze=False)
    fig.subplots_adjust(left=.115,right=.99,top=.86,bottom=.085,wspace=.09,hspace=.28)
    fig.text(.55,.982,'NeuroFuser CNN + CascadePSP · validação cruzada',ha='center',va='top',fontsize=19,weight='bold',color=NAVY)
    subtitle='Melhor, pior e um exemplo aleatório' if extremes else 'Um exemplo sorteado de cada fold de teste'
    if zoom:subtitle+=' · regiões ampliadas'
    fig.text(.55,.940,subtitle,ha='center',fontsize=12,color=MUTED)
    fig.text(.55,.913,'10 bandas · Mesmo protocolo da CNN inicial · Cascade: pré-treino + 80/20 e BCE + Edge',ha='center',fontsize=10,color=MUTED)
    for ax,title in zip(axes[0],['Imagem RGB','Referência','Antes · CNN','Depois · CascadePSP']):ax.set_title(title,fontsize=11,color=NAVY,pad=8)
    for i,r in enumerate(records):
        images=[r['rgb'],style.error_image(r['target']==1,r['target']),style.error_image(r['before'],r['target']),style.error_image(r['after'],r['target'])]
        x,y,w,h=r['roi']
        for col,(ax,image) in enumerate(zip(axes[i],images)):
            ax.imshow(image[y:y+h,x:x+w] if zoom else image,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_color('#dae2e8');spine.set_linewidth(.7)
            if not zoom:ax.add_patch(Rectangle((x-.5,y-.5),w,h,fill=False,ec=style.COLORS['roi'],lw=.9))
            if col>=2:
                text='IoU '+number(100*r['metrics']['coarse' if col==2 else 'refined']['iou'])+'%'
                if col==3:text+=' | Δ '+number(100*r['delta_iou'],True)+' p.p.'
                ax.text(.5,-.035,text,transform=ax.transAxes,ha='center',va='top',fontsize=9,color='#304b60',clip_on=False)
        pos=axes[i,0].get_position();text=f'Fold {r["fold"]}\nPatch {r["id"]}\nCNN: época {r["epoch"]}'
        if extremes:text=r['role']+'\n'+text
        fig.text(.012,(pos.y0+pos.y1)/2,text,ha='left',va='center',fontsize=10,weight='bold',color=NAVY)
    legend=[Patch(facecolor=style.COLORS[k],label=v) for k,v in [('tp','Parcela correta'),('fp','Falso positivo'),('fn','Falso negativo'),('void','Área ignorada')]]
    if not zoom:legend.append(Patch(facecolor='none',edgecolor=style.COLORS['roi'],label='Região ampliada'))
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.55,.043),ncol=len(legend),frameon=False,fontsize=9.5,columnspacing=1.2)
    note='Melhor/pior selecionados após o teste por ΔIoU; exemplo aleatório fixado antes dos treinos.' if extremes else 'Mesmos exemplos do relatório anterior de CV; seleção apenas pela referência, sem métricas ou predições.'
    fig.text(.55,.027,note,ha='center',fontsize=9,color=MUTED)
    fig.text(.55,.011,'IoU do patch inteiro, também no zoom de 48×48 · Margem como fundo; void ignorado · Um Cascade por split',ha='center',fontsize=9,color=MUTED)
    save(fig,out,name)


def generate(root):
    root=Path(root);out=root/'visuals';out.mkdir(exist_ok=True);summary=read(root/'summary.json');selection=read(root/'selection.json')
    cases={s:verify_case(Path(row['root']),int(s)) for s,row in summary['folds'].items()}
    if any(cases[s]!=summary['folds'][s]['result'] for s in cases):raise ValueError('CV result changed')
    if aggregate_metrics(cases)!=summary['aggregate']:raise ValueError('Fold averages changed')
    stylepath=root/'code/artifact_templates/panel_style.py'
    spec=importlib.util.spec_from_file_location('neuro_cv_panel_style',stylepath);style=importlib.util.module_from_spec(spec);spec.loader.exec_module(style)
    rows={r['patch_id']:r for r in read(root/'inputs/manifest.json')['rows']};patches={};inputs={};eligible=[]
    for split,row in summary['folds'].items():
        child=Path(row['root'])
        training=read(child/f'training/fold_{split}/summary.json')
        for metric in read(child/'refinement/evaluation/per_patch.json'):
            pid=metric['patch_id'];target_path=root/f'inputs/targets/{pid}.npy'
            if digest(target_path)!=rows[pid]['target_sha256']:raise ValueError('Target changed')
            target=np.load(target_path,allow_pickle=False);valid=target!=19;coverage=float((target[valid]==1).mean()) if valid.any() else 0.
            patches[pid]=dict(child=child,split=int(split),fold=rows[pid]['fold'],epoch=training['best_epoch'],metric=metric,coverage=coverage)
            if valid.mean()>=.8 and .05<=coverage<=.95:eligible.append(pid)
    if len(patches)!=len(rows) or not eligible:raise ValueError('Complete patch metrics and eligible examples required')
    def load(pid):
        v=patches[pid];child=v['child'];row=rows[pid];metric=v['metric'];arrays={}
        for name,key in [('images','image_sha256'),('targets','target_sha256')]:
            path=root/f'inputs/{name}/{pid}.npy';inputs[str(path)]=digest(path)
            if inputs[str(path)]!=row[key]:raise ValueError('Input image/target changed')
            arrays[name]=np.load(path,allow_pickle=False)
        meta=read(root/f'coarse/official_out_of_fold/metadata/{pid}.json');mask_path=root/f'coarse/official_out_of_fold/masks/{pid}.npy'
        if digest(mask_path)!=meta['artifacts_sha256']['masks']:raise ValueError('Coarse changed')
        after_path=child/f'refinement/evaluation/masks/{pid}.npy';seal=read(child/'completion.json')
        if digest(after_path)!=seal['files'][f'refinement/evaluation/masks/{pid}.npy']:raise ValueError('Refined mask changed')
        before=np.load(mask_path,allow_pickle=False).astype(bool);after=np.load(after_path,allow_pickle=False).astype(bool);target=arrays['targets']
        for side,mask in [('coarse',before),('refined',after)]:
            if not np.isclose(style.iou(mask,target),metric[side]['iou'],rtol=0,atol=1e-12):raise ValueError('Panel IoU mismatch')
        counts=transition_counts(before,after,target)
        if any(counts[k]!=metric[k] for k in ['changed_valid_pixels','fixed_errors','introduced_errors']):raise ValueError('Panel pixel-count mismatch')
        inputs[str(mask_path)]=digest(mask_path);inputs[str(after_path)]=digest(after_path)
        return dict(id=pid,fold=v['fold'],split=v['split'],epoch=v['epoch'],coverage=v['coverage'],rgb=style.display_rgb(arrays['images']),target=target,
            before=before,after=after,metrics={side:metric[side] for side in ['coarse','refined']},transitions=counts,
            delta_iou=metric['refined']['iou']-metric['coarse']['iou'],roi=style.choose_roi((before!=after)&(target!=19)))
    random=[]
    for selected in selection['patches']:
        r=load(selected['id'])
        if r['fold']!=selected['fold'] or r['split']!=selected['split']:raise ValueError('Diagnostic fold changed')
        random.append(r)
    random.sort(key=lambda r:r['fold'])
    delta=lambda pid:patches[pid]['metric']['refined']['iou']-patches[pid]['metric']['coarse']['iou']
    chosen=[('Melhor ΔIoU',min(eligible,key=lambda p:(-delta(p),p))),('Pior ΔIoU',min(eligible,key=lambda p:(delta(p),p))),('Aleatório',selection['random_patch_id'])]
    extremes=[dict(**load(pid),role=role) for role,pid in chosen]
    tables(summary,out);panel(random,out,style,'painel_completo');panel(random,out,style,'painel_ampliado',zoom=True)
    panel(extremes,out,style,'painel_extremos',extremes=True);panel(extremes,out,style,'painel_extremos_ampliado',zoom=True,extremes=True)
    names=['tabela_medias','tabela_folds','painel_completo','painel_ampliado','painel_extremos','painel_extremos_ampliado']
    with PdfPages(out/'paineis_e_metricas.pdf') as pdf:
        for name in names:
            image=plt.imread(out/(name+'.png'));h,w=image.shape[:2];fig=plt.figure(figsize=(w/200,h/200));ax=fig.add_axes([0,0,1,1]);ax.imshow(image);ax.axis('off')
            pdf.savefig(fig,dpi=200);plt.close(fig)
    clean=lambda r:{k:v for k,v in r.items() if k not in ['rgb','target','before','after']}
    proof=dict(created_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        random_patches=[clean(r) for r in random],extremes=[clean(r) for r in extremes],eligible_patches=len(eligible),selection=selection,
        averaging=dict(folds=5,weighted=False,std_ddof=1,paired_gain=True),input_sha256=inputs,summary_sha256=digest(root/'summary.json'),
        script_sha256=digest(__file__),style_sha256=digest(stylepath),outputs_sha256={p.name:digest(p) for p in out.iterdir() if p.suffix in ['.png','.pdf']})
    save_json(out/'provenance.json',proof)
    (out/'README.md').write_text('NeuroFuser CNN: tabela de médias±DP e tabela por fold, cinco exemplos aleatórios e exemplos melhor/pior/aleatório, com ampliações.\n\nMesmas cores dos painéis anteriores; cada fold usa seu produtor e Cascade correspondentes. IoU anotada é do patch inteiro.\n\nO PDF contém as seis páginas em200dpi. Dependência indireta OOF previamente aceita; não é avaliação externa totalmente independente.\n')
    save_json(out/'completion.json',dict(valid=True,files={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='completion.json'},completed_at=proof['created_at']))
