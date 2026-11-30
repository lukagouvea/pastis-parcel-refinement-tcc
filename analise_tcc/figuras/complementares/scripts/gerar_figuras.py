#!/usr/bin/env python3
"""Cinco figuras do TCC, geradas de dados reais, sem alterar os experimentos."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.lines import Line2D

ROOT = Path('/workspace')
OUT = ROOT / 'figuras_tcc'
DATA = ROOT / 'pastis/PASTIS'
REPORT = ROOT / 'pastis-refinement/reports/refinement_comparison_20261008'
SAMPLES = ROOT / 'pastis-refinement/reports/promptmoe_comparison_20261008/data/samples'
PATCH = 30052
INK = '#26323B'
MUTED = '#66737D'
EDGE = '#C7CED3'
NEGATIVE = '#F1F3F4'
MAIZE = '#D9A12A'
FROZEN_FACE, FROZEN_EDGE = '#E8EDF3', '#617B93'
TRAIN_FACE, TRAIN_EDGE = '#FCE7D6', '#C66B2B'
COLORS = {
    0: '#F1F3F4', 1: '#5A9279', 2: '#D8C48A', 3: MAIZE,
    4: '#6C91AC', 5: '#AEA0BF', 14: '#2D736F', 15: '#C77D6B', 19: '#5D6670'
}
NAMES = {
    0: 'Fundo', 1: 'Pastagem', 2: 'Trigo de inverno', 3: 'Milho',
    4: 'Cevada de inverno', 5: 'Colza de inverno',
    14: 'Leguminosas forrageiras', 15: 'Soja', 19: 'Sem rótulo'
}
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK,
    'ytick.color': INK, 'axes.edgecolor': EDGE,
    'svg.fonttype': 'none', 'svg.hashsalt': 'pastis-tcc-30052',
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    'axes.linewidth': .5, 'path.simplify': False,
})
for folder in ('dados', 'previas', 'scripts'):
    (OUT / folder).mkdir(parents=True, exist_ok=True)

series_path = DATA / f'DATA_S2/S2_{PATCH}.npy'
semantic_path = DATA / f'ANNOTATIONS/TARGET_{PATCH}.npy'
instances_path = DATA / f'INSTANCE_ANNOTATIONS/INSTANCES_{PATCH}.npy'
series = np.load(series_path)
semantic = np.load(semantic_path)[0]
instances = np.load(instances_path)
metadata = json.loads((DATA / 'metadata.geojson').read_text())
properties = next(f['properties'] for f in metadata['features'] if f['properties']['ID_PATCH'] == PATCH)
dates = [str(properties['dates-S2'][str(i)]) for i in range(len(series))]
assert series.shape == (46, 10, 128, 128)
assert len(dates) == len(series)
assert set(np.unique(semantic)) == set(COLORS)
target = semantic == 3
assert int(target.sum()) == 1896

# Os mesmos limites espaciais P2/P98 da mediana são usados em todas as datas.
median = np.median(series.astype(np.float32), axis=0)
median_rgb_raw = median[[2, 1, 0]]
lo = np.percentile(median_rgb_raw, 2, axis=(1, 2), keepdims=True)
hi = np.percentile(median_rgb_raw, 98, axis=(1, 2), keepdims=True)
def as_rgb(x):
    image = np.clip((x[[2, 1, 0]].astype(np.float32) - lo) / np.maximum(hi-lo, 1e-6), 0, 1)
    return (image.transpose(1, 2, 0) * 255).round().astype(np.uint8)
rgb = as_rgb(median)
samples = {}
for source in ('utae', 'unet3d', 'unet2d'):
    path = SAMPLES / source / f'{PATCH}.npz'
    with np.load(path) as data:
        samples[source] = {key: data[key].copy() for key in ('rgb', 'target', 'coarse')}
    assert np.array_equal(samples[source]['rgb'], rgb)
    assert np.array_equal(samples[source]['target'], target)

sources_used = [series_path, semantic_path, instances_path, DATA/'metadata.geojson',
                REPORT/'tables/metrics_per_fold.json']
sources_used += [SAMPLES/source/f'{PATCH}.npz' for source in samples]

def panel_axes(fig, x, y, w):
    h = w * fig.get_figwidth() / fig.get_figheight()
    ax = fig.add_axes([x, y, w, h])
    ax.set_xlim(0,128); ax.set_ylim(128,0); ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_color(EDGE); spine.set_linewidth(.45)
    return ax, h

def rgb_panel(ax, image):
    ax.imshow(image, origin='upper', extent=(0,128,128,0), interpolation='none')

def vector_map(ax, array, palette, background=NEGATIVE):
    """Rótulos vetoriais sem interpolação: um caminho por cor, com runs exatos."""
    ax.set_facecolor(background)
    for value, color in palette.items():
        if color.lower() == background.lower(): continue
        mask = array == value
        vertices, codes = [], []
        for y in range(mask.shape[0]):
            transitions = np.flatnonzero(np.diff(np.r_[False, mask[y], False].astype(np.int8)))
            for x0, x1 in transitions.reshape(-1,2):
                vertices += [(x0,y),(x1,y),(x1,y+1),(x0,y+1),(x0,y)]
                codes += [MplPath.MOVETO,MplPath.LINETO,MplPath.LINETO,MplPath.LINETO,MplPath.CLOSEPOLY]
        if vertices:
            ax.add_patch(PathPatch(MplPath(vertices,codes),facecolor=color,edgecolor='none',antialiased=False))

def label(fig, x, y, text, size=7.8):
    fig.text(x,y,text,ha='center',va='bottom',fontsize=size,color=INK)

def swatch(fig, x, y, color, text, size=6.8):
    fig.patches.append(Rectangle((x,y-.009),.012,.018,transform=fig.transFigure,
                                facecolor=color,edgecolor=EDGE,linewidth=.35))
    fig.text(x+.018,y,text,va='center',ha='left',fontsize=size)

def save(fig, stem, description):
    # Sem títulos longos, rodapés, marcas d'água ou dependências externas.
    fig.savefig(OUT/f'{stem}.svg',metadata={'Date':None,'Title':description,
        'Description':f'PASTIS; patch {PATCH}. Figura científica gerada de dados reais.'})
    fig.savefig(OUT/'previas'/f'{stem}.png',dpi=220)
    plt.close(fig)

# 1. Mesmo recorte e orientação nas quatro representações.
fig=plt.figure(figsize=(6.30,2.85))
width=.226; xs=[.018,.264,.510,.756]; y=.325
for x,title in zip(xs,['(a) RGB mediano','(b) Classes','(c) Parcelas','(d) Milho']):
    ax,h=panel_axes(fig,x,y,width)
    label(fig,x+width/2,y+h+.035,title)
    if x==xs[0]: rgb_panel(ax,rgb)
    elif x==xs[1]: vector_map(ax,semantic,COLORS)
    elif x==xs[2]:
        # Coloração discreta por instância, com IDs originais preservados nos dados.
        # Uma coloração do grafo de vizinhança evita cores iguais em parcelas contíguas.
        adjacency=defaultdict(set)
        for a,b in [(instances[:,:-1],instances[:,1:]),(instances[:-1],instances[1:])]:
            pairs=np.unique(np.stack([a[a!=b],b[a!=b]],axis=1),axis=0)
            for p,q in pairs:
                if p and q: adjacency[int(p)].add(int(q)); adjacency[int(q)].add(int(p))
        pool=['#8EACBE','#D3BE91','#91AB8B','#B8A7BC','#C99587','#83ADA9','#BAC1C8']
        assigned={}
        for p in sorted((int(v) for v in np.unique(instances) if v),key=lambda v:(-len(adjacency[v]),v)):
            excluded={assigned[q] for q in adjacency[p] if q in assigned}
            assigned[p]=next(c for c in range(len(pool)) if c not in excluded)
        for p,neighbors in adjacency.items():
            assert all(assigned[p]!=assigned[q] for q in neighbors)
        vector_map(ax,instances,{p:pool[c] for p,c in assigned.items()})
    else: vector_map(ax,target,{True:MAIZE})
legend_order=[0,1,2,3,4,5,14,15,19]
for idx,v in enumerate(legend_order):
    col=idx%3; row=idx//3
    swatch(fig,.03+col*.325,.235-row*.068,COLORS[v],f'{v} · {NAMES[v]}')
save(fig,'01_amostra_pastis','Apresentação de uma amostra PASTIS')

# 2. Quatro datas exemplificativas; a mediana usa as 46 observações.
selected=[1,16,28,43]
fig=plt.figure(figsize=(6.30,2.20))
width=.165; xs=[.018,.202,.386,.570,.816];y=.275
for k,(x,index) in enumerate(zip(xs[:4],selected)):
    ax,h=panel_axes(fig,x,y,width);rgb_panel(ax,as_rgb(series[index]))
    date=dates[index];date=f'{date[6:8]}/{date[4:6]}/{date[:4]}'
    label(fig,x+width/2,y+h+.03,date,7.1)
ax,h=panel_axes(fig,xs[4],y,width);rgb_panel(ax,rgb)
label(fig,xs[4]+width/2,y+h+.03,'Mediana',7.8)
# Colchete e seta diferenciam a série de sua redução temporal.
fig.lines += [Line2D([xs[0],xs[0],xs[3]+width,xs[3]+width],[.24,.205,.205,.24],
                    transform=fig.transFigure,color=MUTED,linewidth=.6)]
label(fig,(xs[0]+xs[3]+width)/2,.085,'Exemplos da série · 46 datas',7.4)
label(fig,xs[4]+width/2,.085,'46 datas',7.4)
fig.patches.append(FancyArrowPatch((.752,.275+h/2),(.804,.275+h/2),
    transform=fig.transFigure,arrowstyle='-|>',mutation_scale=9,linewidth=.8,color=MUTED))
save(fig,'02_serie_temporal_mediana','Série temporal e composição mediana')

# 3. Comparação sem sobreposições ou métricas, antes do capítulo de resultados.
fig=plt.figure(figsize=(6.30,1.88))
xs=[.015,.214,.413,.612,.811]; width=.174;y=.205
for idx,(x,title) in enumerate(zip(xs,['(a) RGB mediano','(b) Referência','(c) U-TAE','(d) U-Net 3D','(e) U-Net 2D'])):
    ax,h=panel_axes(fig,x,y,width);label(fig,x+width/2,y+h+.035,title,7.2)
    if idx==0: rgb_panel(ax,rgb)
    else:
        mask=target if idx==1 else samples[('utae','unet3d','unet2d')[idx-2]]['coarse']
        vector_map(ax,mask,{True:MAIZE})
swatch(fig,.34,.085,MAIZE,'Milho',7.3)
swatch(fig,.51,.085,NEGATIVE,'Demais pixels',7.3)
save(fig,'03_mascaras_iniciais','Máscaras iniciais dos três segmentadores')

# 4. Adaptação espectral: detalhe da Conv1 e estado dos parâmetros.
fig=plt.figure(figsize=(6.30,3.90));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,453.6);ax.set_ylim(0,280.8);ax.axis('off')
def txt(x,y,s,size=8,weight='normal',color=INK,ha='center'):
    ax.text(x,y,s,ha=ha,va='center',fontsize=size,color=color,weight=weight,linespacing=1.35)
def box(x,y,w,h,s,kind='input',size=8):
    face,edge={'input':('white',EDGE),'frozen':(FROZEN_FACE,FROZEN_EDGE),'train':(TRAIN_FACE,TRAIN_EDGE)}[kind]
    ax.add_patch(Rectangle((x,y),w,h,facecolor=face,edgecolor=edge,linewidth=.8))
    txt(x+w/2,y+h/2,s,size)
def arrow(points,color=MUTED):
    for a,b in zip(points[:-2],points[1:-1]): ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=.8)
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=8,
                                linewidth=.8,color=color,shrinkA=0,shrinkB=0))
box(10,195,87,40,'X · 10 bandas\nmedianas')
box(10,140,87,32,'3 máscaras')
# Conv1 particionada por grupos de conexões, com soma implícita na convolução.
ax.add_patch(Rectangle((135,133),141,115,facecolor='white',edgecolor=EDGE,lw=.8))
txt(205.5,233,'Conv1 · 13 → 64',8.7)
box(143,185,125,31,'Conexões RGB + máscaras','frozen',7.4)
box(143,145,125,31,'Conexões: 7 bandas extras\npesos iniciais = 0','train',7.0)
arrow([(97,215),(115,215),(115,205),(135,205)])
arrow([(97,156),(118,156),(118,177),(135,177)])
box(316,190,126,46,'Encoder ResNet-50\n+ BatchNorm','frozen',8)
arrow([(276,205),(316,205)])
box(316,132,126,33,'PSP','train',8.5)
arrow([(379,190),(379,165)])
box(316,75,126,33,'Decoder','train',8.5)
arrow([(379,132),(379,108)])
box(316,24,126,29,'Máscara refinada',size=8)
arrow([(379,75),(379,53)])
box(153,75,112,33,'X · 10 bandas',size=8)
arrow([(265,91.5),(316,91.5)])
# A mesma imagem X é mostrada de novo somente para explicitar as fusões espectrais.
txt(205.5,121,'Pesos compartilhados nas três passagens',6.9,color=MUTED)
# Legenda compacta com escopo explícito: cores se referem aos parâmetros.
ax.add_patch(Rectangle((13,29),9,9,facecolor=FROZEN_FACE,edgecolor=FROZEN_EDGE,lw=.7))
txt(29,33.5,'Congelados',7.4,ha='left')
ax.add_patch(Rectangle((119,29),9,9,facecolor=TRAIN_FACE,edgecolor=TRAIN_EDGE,lw=.7))
txt(135,33.5,'Treináveis',7.4,ha='left')
txt(13,51,'Parâmetros',7.3,color=MUTED,ha='left')
save(fig,'04_cascadepsp_adaptacao_espectral','Adaptação espectral do CascadePSP')

# 5. Diferenças pareadas: nunca subtrair desvios padrão das tabelas marginais.
records=json.loads((REPORT/'tables/metrics_per_fold.json').read_text())
methods=[('SegRefiner','segrefiner_{}'),('CascadePSP RGB','{}_rgb_median'),('CascadePSP 10 bandas','{}_10bands')]
identifiers={
    'utae':['segrefiner_utae','utae_rgb_median_transfer','utae_10bands_transfer'],
    'unet3d':['segrefiner_unet3d','unet3d_rgb_median_transfer','unet3d_10bands_transfer'],
    'unet2d':['segrefiner_unet2d','unet2d_rgb_median','unet2d_10bands_spectral'],
}
fig=plt.figure(figsize=(6.30,2.75)); axes=[];rows=[];summaries=[]
for col,(source,title) in enumerate([('utae','U-TAE'),('unet3d','U-Net 3D'),('unet2d','U-Net 2D')]):
    ax=fig.add_axes([.275+col*.238,.30,.215,.54]);axes.append(ax)
    ax.set_xlim(-2.8,4.6);ax.set_ylim(-.48,2.48)
    ax.axvline(0,color='#7C8790',linestyle=(0,(3,3)),lw=.75,zorder=0)
    ax.set_xticks([-2,0,2,4]);ax.set_xticklabels(['−2','0','2','4'],fontsize=7.4)
    ax.set_yticks([2,1,0]);ax.set_yticklabels([m[0] for m in methods] if col==0 else [],fontsize=7.3)
    ax.tick_params(axis='y',length=0,pad=8);ax.tick_params(axis='x',length=2.5,pad=4)
    for side in ('top','right','left'): ax.spines[side].set_visible(False)
    ax.set_title(title,fontsize=8.5,pad=10)
    ax.grid(axis='x',color='#ECEFF1',lw=.5,zorder=-1)
    for method_index,identifier in enumerate(identifiers[source]):
        rec=sorted([r for r in records if r['evaluation']==identifier],key=lambda r:r['fold'])
        expected=3 if identifier=='segrefiner_utae' else 5
        assert len(rec)==expected
        gains=[]
        for r in rec:
            delta=100*(r['refined_iou']-r['coarse_iou'])
            assert abs(delta-100*r['iou_gain'])<1e-10
            gains.append(delta)
            rows.append({'origem':title,'refinador':methods[method_index][0],'avaliacao':identifier,
                'fold':r['fold'],'iou_inicial':r['coarse_iou'],'iou_refinada':r['refined_iou'],
                'delta_iou_pp':delta,'transferencia':r['transfer_from_unet2d']})
        gains=np.array(gains);mean=float(gains.mean());std=float(gains.std(ddof=1));y=2-method_index
        ax.errorbar(mean,y,xerr=std,fmt='D',ms=4.8,mfc=INK,mec='white',mew=.6,
                    ecolor=INK,elinewidth=1.1,capsize=3,zorder=4)
        # Ordenação por fold e deslocamento vertical fixo revelam todos os pontos.
        jitter=np.linspace(-.17,.17,len(gains))
        ax.scatter(gains,y+jitter,s=15,facecolors='white',edgecolors='#607D8B',linewidths=.8,zorder=3)
        if expected==3: ax.text(1.0,y+.19,'n = 3',fontsize=6.6,color=MUTED,ha='left',va='bottom')
        summaries.append({'origem':title,'refinador':methods[method_index][0],
            'n_folds':len(gains),'media_delta_iou_pp':mean,'dp_amostral_delta_iou_pp':std})
fig.text(.633,.135,'ΔIoU (p.p.)',ha='center',va='center',fontsize=8.2)
legend=[Line2D([],[],marker='o',color='none',markeredgecolor='#607D8B',markerfacecolor='white',markersize=4,label='Fold'),
        Line2D([],[],marker='D',color=INK,markeredgecolor='white',markeredgewidth=.6,markersize=4.8,linewidth=1.1,label='Média ± DP')]
fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.61,-.005),frameon=False,ncol=2,fontsize=7.4,
           handlelength=1.8,columnspacing=1.8)
save(fig,'05_ganhos_perdas_iou','Ganhos e perdas de IoU por origem e refinador')

# Dados de apoio rastreáveis, fora das figuras.
for filename,data in [('ganhos_iou_por_fold.csv',rows),('ganhos_iou_resumo.csv',summaries)]:
    with (OUT/'dados'/filename).open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
np.savez_compressed(OUT/'dados/amostra_30052.npz',rgb_mediano=rgb,referencia_multiclasse=semantic,
    parcelas=instances,mascara_milho=target,coarse_utae=samples['utae']['coarse'],
    coarse_unet3d=samples['unet3d']['coarse'],coarse_unet2d=samples['unet2d']['coarse'],
    indices_datas_exibidas=np.array(selected),datas_exibidas=np.array([dates[i] for i in selected]),
    rgb_datas=np.stack([as_rgb(series[i]) for i in selected]))
(OUT/'dados/datas_30052.json').write_text(json.dumps({
    'patch_id':PATCH,'n_datas':len(series),'datas_completas':dates,
    'indices_exibidos':selected,'datas_exibidas':[dates[i] for i in selected],
    'rgb_bandas':['B04','B03','B02'],
    'visualizacao':'P2/P98 por canal, calculados na mediana e aplicados a todas as datas',
    'mediana':'calculada nas 46 observações, por banda e por pixel, antes da visualização',
    'classes_presentes':{str(k):v for k,v in NAMES.items()},
    'convencao_binaria':'classe 3 positiva; demais classes, inclusive 19, negativas',
},ensure_ascii=False,indent=2)+'\n')

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
svgs=sorted(OUT.glob('*.svg'))
assert len(svgs)==5
validation=[]
for path in svgs:
    tree=ET.parse(path);root=tree.getroot()
    assert root.tag=='{http://www.w3.org/2000/svg}svg'
    assert root.attrib.get('viewBox')
    external=[];images=[]
    for element in root.iter():
        for name,value in element.attrib.items():
            if name.endswith('href') and not (value.startswith('#') or value.startswith('data:')):external.append(value)
        if element.tag.endswith('}image'):images.append(element)
    assert not external,(path,external)
    # Apenas RGB é raster; classes, instâncias, máscaras e gráficos são vetoriais.
    expected_images={'01':1,'02':5,'03':1,'04':0,'05':0}[path.name[:2]]
    assert len(images)==expected_images,(path,len(images),expected_images)
    validation.append({'arquivo':path.name,'bytes':path.stat().st_size,'sha256':digest(path),
                       'svg_valido':True,'referencias_externas':False,'imagens_rgb_embutidas':len(images)})
manifest={
    'patch_id':PATCH,'figuras':validation,
    'fontes':[{'caminho':str(p),'sha256':digest(p)} for p in sources_used],
    'verificacoes':{'rgb_identico_nas_tres_origens':True,'referencia_identica_nas_tres_origens':True,
        'milho_1896_pixels':True,'mediana_46_datas':True,'delta_iou_pareado_por_fold':True,
        'segrefiner_utae_3_folds_demais_5':True,'coordenadas_nativas_128x128_sem_interpolacao':True},
    'fonte_oficial':'https://github.com/VSainteuf/pastis-benchmark',
    'nomenclatura_oficial':'https://github.com/VSainteuf/pastis-benchmark/blob/main/documentation/label_names.json',
}
(OUT/'dados/manifesto.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'figuras':[p.name for p in svgs],'n_datas':len(series),'classes':np.unique(semantic).tolist(),
                  'pixels_milho':int(target.sum()),'linhas_ganhos':len(rows),'resumos':summaries},ensure_ascii=False,indent=2))

# O pacote reúne os SVGs, as prévias e o material de reprodução.
if (OUT/'LEIA-ME.md').exists():
    archive=ROOT/'figuras_tcc.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for path in sorted(OUT.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                z.write(path,path.relative_to(ROOT))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len([n for n in z.namelist() if n.endswith('.svg')]) == 5
    print(f'ZIP validado: {archive} ({archive.stat().st_size:,} bytes)')
