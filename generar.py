"""Construye index.html para GitHub Pages desde la sala del CDC Perú."""
import json, re, urllib.request, urllib.error
from datetime import datetime, timedelta, timezone, date
from pathlib import Path
SOURCE = "https://www.dge.gob.pe/portal/docs/vigilancia/sala/2026/SE48/dengue.pdf"
# CDC Perú, tablas por departamento y por semana epidemiológica.
DATA = [
["LA LIBERTAD",262,159,25852,49889,207,31662,6167,552,620,718,840,927,1188,1361,1629,2082,2386,2658,2892,3137,2932,1573],
["LAMBAYEQUE",828,2376,31185,9249,668,27139,4140,512,487,641,688,804,1009,1095,1499,1827,1936,2479,2854,2853,2536,1779],
["PIURA",3857,12014,78551,31974,1102,24785,6964,439,479,475,525,514,607,699,814,931,1113,1596,2444,2692,2417,2076],
["LIMA",1188,937,30632,87836,1655,18386,4688,141,168,170,183,166,234,227,337,433,590,1026,1483,2094,2884,3562],
["SAN MARTIN",4050,3992,6141,9115,11178,12009,6758,199,220,267,254,248,246,264,294,303,326,397,418,577,615,623],
["ANCASH",9,2145,11292,18767,19,6303,227,51,64,82,81,99,161,166,199,291,430,662,672,864,1157,1097],
["LORETO",4815,8259,6300,6622,5942,6116,2381,73,89,79,73,95,109,134,149,195,208,302,406,557,684,582],
["UCAYALI",2434,4119,7837,706,699,5507,2612,67,73,94,70,86,101,118,134,140,188,254,356,414,447,353],
["MADRE DE DIOS",1140,3035,1828,482,280,3975,1667,52,73,95,99,87,129,113,124,142,166,282,381,242,268,55],
["TUMBES",1412,720,12741,5240,1044,3774,1032,70,95,96,110,103,145,112,140,133,133,175,250,450,388,342],
["AMAZONAS",2160,3213,3156,1436,1871,3726,2406,96,76,79,78,85,82,78,72,68,66,71,90,106,122,151],
["JUNIN",4477,3755,3376,3158,1574,2951,1503,34,32,30,33,32,55,53,65,97,95,133,127,148,216,298],
["HUANUCO",2366,1313,2270,717,478,2227,436,29,47,49,66,68,69,77,74,110,108,146,192,217,272,267],
["PASCO",567,495,1037,666,80,1538,252,42,60,80,93,134,95,110,104,100,93,98,61,88,67,61],
["ICA",4168,5034,16490,30400,512,1370,506,8,8,9,10,2,7,6,14,15,29,46,66,113,230,301],
["CAJAMARCA",3492,3546,7387,2799,6273,1335,396,11,20,19,18,27,20,23,34,24,35,61,59,82,221,285],
["CUSCO",1696,3532,2546,2073,521,951,375,18,6,5,5,7,5,18,39,32,46,56,50,58,96,135],
["CALLAO",9,7,2348,5755,86,938,297,3,5,6,6,6,2,4,13,18,15,29,57,64,170,243],
["AYACUCHO",1541,689,679,356,32,93,67,0,0,0,0,0,1,1,3,3,2,1,1,1,4,9],
["PUNO **",43,24,190,201,0,66,19,0,0,0,0,0,0,0,0,0,0,1,1,0,5,40],
["APURIMAC **",0,0,0,11,2,13,9,0,0,0,0,0,0,0,0,0,0,0,0,0,1,3],
["AREQUIPA **",7,0,0,21,0,10,0,0,0,0,0,0,0,0,0,0,0,0,0,3,5,2],
["MOQUEGUA **",0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0],
["TOTAL PERÚ",40521,59364,251838,267473,34223,154875,42902,2397,2622,2994,3232,3490,4265,4659,5737,6944,7965,10473,12860,14760,15738,13837]
]

import numpy as np
from scipy import ndimage as ndi
import pymupdf as pdf
import base64,zlib

def bitmap(doc,page):
    x,m,*_=max(page.get_images(),key=lambda t:t[2]*t[3])
    def pixels(n):
        p=pdf.Pixmap(doc,n)
        return np.frombuffer(p.samples,np.uint8).reshape(p.height,p.width,p.n)[:,:,0]
    a=pixels(x)
    if m:a=np.maximum(a,255-pixels(m))
    return a<135

def groups(v):
    edges=np.flatnonzero(np.diff(np.r_[False,v,False].astype(int)))
    return list(zip(edges[::2],edges[1::2]))

def lines(a):
    a=a.copy()
    a[:,a.mean(0)>.70]=False
    a[a.mean(1)>.55]=False
    for t,b in groups(a.sum(1)>5):
        if b-t<8:continue
        line=a[t:b]
        boxes=ndi.find_objects(ndi.label(line,np.ones((3,3)))[0])
        boxes=sorted([box for box in boxes if box[0].stop-box[0].start>(b-t)*.55 and box[1].stop-box[1].start>2],key=lambda box:box[1].start)
        if boxes:yield line, boxes

def glyph(a,w=14):
    a=a[a.any(1)][:,a.any(0)]
    return ndi.zoom(a,(20/a.shape[0],w/a.shape[1]),order=0).ravel()

def fields(line,boxes,k):
    boundary=line.shape[1]*(.17 if k==1 else .146)
    cells=[]
    for y,x in boxes:
        if x.start<boundary:continue
        if not cells or x.start-end>line.shape[1]*.0055:cells.append([])
        cells[-1].append(glyph(line[y,x]))
        end=x.stop
    return glyph(line[:,:int(boundary)],110),cells

# Plantillas binarias de caracteres y rótulos del informe SE 48/2026.
def templates():
    table=json.loads(zlib.decompress(base64.b64decode(MODEL)))
    return {key:np.array([np.unpackbits(np.frombuffer(bytes.fromhex(v),np.uint8))
                         for v in vals]) for key,vals in table.items()}

def recognize(bits,bank):
    distances=sorted(((arr!=bits).mean(1).min(),key) for key,arr in bank.items()
                     if arr.shape[1]==len(bits))
    if distances[0][0]>.22 or distances[1][0]-distances[0][0]<.003:
        raise ValueError('Lectura ambigua de la tabla del CDC')
    return distances[0][1]

def extract(raw,y,se):
    bank=templates()
    tables={}
    with pdf.open(stream=raw,filetype='pdf') as doc:
        for page in doc.pages(0,min(7,len(doc))):
            text=' '.join(page.get_text().upper().split())
            if 'DENGUE' not in text or 'DEPARTAMENTO' not in text:continue
            if not re.search(rf'\bSE.{{0,140}}\b0?{se}\s*[-–]\s*{y}\b',text):continue
            k=3 if 'SEGÚN SEMANA' in text or 'SEGUN SEMANA' in text else 1
            if k in tables:continue
            data=text_table(page,k,se)
            if data:
                tables[k]=data
                if len(tables)==2:break
                continue
            for line,boxes in list(lines(bitmap(doc,page)))[2:]:
                name,cells=fields(line,boxes,k)
                key=recognize(name,bank)
                if key in data:raise ValueError('Departamento repetido')
                if k==1 and len(cells) not in (12,14):raise ValueError('Formato anual desconocido')
                data[key]=[int(''.join(recognize(g,bank) for g in cell))
                           for cell in (cells[-6:] if k==1 else cells)]
            tables[k]=data
            if len(tables)==2:break
    if set(tables)!={1,3} or tables[1].keys()!=tables[3].keys():
        raise ValueError('No coinciden las tablas del informe')
    rows=[]
    for key,annual in tables[1].items():
        week=tables[3][key]
        if week[-1]!=annual[-1]:raise ValueError('Acumulados distintos')
        if len(week)==se+1:week=[0]+week
        if not 3<=len(week)<=se+2:raise ValueError('Semanas no reconocidas')
        rows.append([key,*annual,*week[:-1]])
    validate(rows)
    return rows

def text_table(page,k,se):
    # Algunos boletines exportan las tablas como texto seleccionable.
    groups_by_y=[]
    for x,t,_,b,s,*_ in sorted(page.get_text('words'),key=lambda w:(w[1]+w[3])/2):
        mid=(t+b)/2
        if not groups_by_y or mid-groups_by_y[-1][0]>2.8:
            groups_by_y.append((mid,[]))
        groups_by_y[-1][1].append((x,s))
    result={}
    for _,entries in groups_by_y:
        line=' '.join(s for _,s in sorted(entries)).upper().replace('*','')
        match=re.fullmatch(r'([A-ZÁÉÍÓÚÑÜ ]+?)\s+([0-9 ]+)',line.strip())
        if not match:continue
        name=match[1].strip()
        numbers=list(map(int,match[2].split()))
        if name in ('PERÚ','PERU','TOTAL PERU','TOTAL'):name='TOTAL PERÚ'
        if (k==1 and len(numbers) not in (12,14)) or (k==3 and len(numbers)<2):continue
        if name in result:raise ValueError('Fila duplicada')
        result[name]=numbers[-6:] if k==1 else numbers
    return result if 'TOTAL PERÚ' in result and len(result)>1 else {}

MODEL = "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"
def validate(rows):
    if len(rows)<2 or rows[-1][0]!='TOTAL PERÚ':
        raise ValueError('Falta la fila final TOTAL PERÚ')
    names=set()
    for r in rows:
        name=r[0].strip().upper().strip('* ')
        if not re.fullmatch(r'[A-ZÁÉÍÓÚÑÜ ]+',name) or name in names:
            raise ValueError('Nombre inválido o repetido: '+name)
        names.add(name)
        if len(r)!=len(rows[-1]) or any(x<0 for x in r[1:]) or sum(r[7:])!=r[6]:
            raise ValueError('Revisar columnas y acumulado de '+name)
    for i in range(1,len(rows[-1])):
        if sum(r[i] for r in rows[:-1])!=rows[-1][i]:
            raise ValueError(f'El total nacional no coincide en columna {i+1}')

HTML = r'''<!doctype html><html lang="es-PE"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dengue en el Perú · Vigilancia epidemiológica</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f7;font:15px/1.45 "Segoe UI",system-ui,sans-serif;color:#102d43;font-variant-numeric:tabular-nums}
header{background:#102d43;color:white}main,.mast{width:min(1200px,93%);margin:auto}
.mast,.flex,nav,.annual,.key,footer{display:flex;align-items:center;justify-content:space-between;gap:14px}
.mast{padding:16px 0}.key{font-size:12px;font-weight:700;letter-spacing:1.6px;text-transform:uppercase;justify-content:start}
.key svg{width:34px}.stamp{color:#a5efe1;font-size:14px;font-weight:600}
.flex,nav,footer{flex-wrap:wrap}.intro{margin:30px 0 22px}
h1,h2,p{margin:0}h1{font-size:clamp(32px,4vw,48px);letter-spacing:-.05em;line-height:1.1}
h2{font-size:20px;letter-spacing:-.035em}p,footer,small,label{font-size:13px;color:#53697b}p{margin-top:5px}
button,select{cursor:pointer;border:1px solid #cfdae2;border-radius:8px;background:white;padding:11px 15px;color:#17354b;font:600 14px system-ui}
button{background:#086e68;color:white;border-color:transparent;display:flex;gap:10px;align-items:center}
button:hover{background:#095953}select:hover{border-color:#08766f}button svg{width:17px}
nav{align-items:end;gap:10px}label{font-weight:600}label select{display:block;margin-top:4px}
article,.stats{background:white;border:1px solid #dce5ea;border-radius:14px;box-shadow:0 3px 6px #142f4304;min-width:0}
.stats,.charts{display:grid;grid-template-columns:repeat(4,1fr);overflow:hidden}
.stats>div{padding:22px 24px;border-left:1px solid #e0e7ec;min-width:0}
.stats>div:first-child{background:#10364c;color:white;border:0}.stats>div:first-child small{color:#bce4e6}
.stats span{font-size:14px;font-weight:600}.stats strong{display:block;font-size:clamp(26px,2.7vw,38px);letter-spacing:-.045em;margin:6px 0;line-height:1.25}
.stats>div:nth-child(2) strong{color:#b74629}
.charts{grid-template-columns:1.6fr 1fr;gap:18px;margin:18px 0}article{padding:24px}
#curve{position:relative;margin-top:14px}#curve svg{width:100%;display:block;overflow:visible}
#tip{position:absolute;background:#102d43;color:#fff;font-size:13px;padding:7px 10px;border-radius:6px;pointer-events:none;white-space:nowrap;transform:translate(-50%,-100%)}
#years{display:grid;gap:19px;margin:29px 0 12px}
.annual{font-size:14px}.annual b{width:70px;text-align:right}.track{height:12px;background:#eef3f6;flex:1;border-radius:3px}
.fill{height:100%;border-radius:3px;background:#7694a9}.current{font-weight:750;color:#00746c}.current .fill{background:#008479}
#note{display:block;margin-top:9px}
table{border-collapse:collapse;width:100%;font-size:14px;text-align:right;white-space:nowrap}
th,td{padding:12px 14px;border-bottom:1px solid #e6edf0}
th{position:sticky;top:0;background:#edf3f6;font-size:12px;color:#425d70;font-weight:650}
th:nth-child(-n+2),td:nth-child(-n+2){text-align:left}td:first-child{width:40px;color:#627889}
td:nth-child(2){font-weight:600;width:25%}td:nth-child(3){font-weight:700}
td:last-child{width:35%}td .track{height:8px}td .fill{background:#14877d}
.scroll{max-height:490px;overflow:auto;margin-top:20px;border-radius:8px}
tr.active,tbody tr:hover{background:#ecf8f6}
footer{padding:20px 0 28px}a{color:#086961;font-weight:650}
@media(max-width:920px){.charts{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}.stats>div{border-bottom:1px solid #e0e7ec}.stats strong{font-size:30px}}
@media(max-width:560px){.mast{align-items:start;flex-direction:column;gap:6px}.key{font-size:10px}.stamp{font-size:13px}.intro{margin:22px 0 15px}nav{width:100%}nav label{flex:1;min-width:0}select{max-width:100%}nav select{width:100%}article{padding:16px}.stats>div{padding:15px 10px}.stats strong{font-size:clamp(18px,5.7vw,26px)}.stats span,small{font-size:12px}h2{font-size:18px}th,td{padding:11px 6px;font-size:12px}th:first-child,td:first-child,td:last-child,th:last-child{display:none}.charts{margin:12px 0;gap:12px}button{font-size:13px;padding:12px}}
@media print{.scroll{max-height:none}button{display:none}.stats,.charts,article{break-inside:avoid}*{print-color-adjust:exact}}
</style></head><body>
<header><div class="mast"><div class="key"><svg viewBox="0 0 36 28" fill="none" stroke="#63dfcb" stroke-width="3" stroke-linejoin="round"><path d="M0 16H9L14 3L21 25L26 12H36"/></svg>Vigilancia epidemiológica</div><div class="stamp" id="stamp"></div></div></header>
<main><div class="flex intro"><div><h1>Dengue en el Perú</h1><p id="summary"></p></div><nav><label>Ámbito geográfico<select id="area"></select></label><button id="save"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2v13m-5-5 5 5 5-5M3 15v6h18v-6"/></svg>Exportar CSV</button></nav></div>
<section class="stats" id="metrics" aria-live="polite"></section>
<section class="charts"><article><h2>Evolución semanal</h2><p id="period"></p><div id="curve"></div><small id="note"></small></article>
<article><h2>Comparación anual</h2><p id="cut"></p><div id="years"></div></article></section>
<article><div class="flex"><div><h2>Distribución por departamento</h2><p id="scope"></p></div><select aria-label="Periodo de la tabla" id="mode"></select></div>
<div class="scroll"><table><thead><tr><th>Pos.</th><th>Departamento</th><th>Casos</th><th>% nacional</th><th>Casos respecto al máximo</th></tr></thead><tbody id="rank"></tbody></table></div></article>
<footer><span>Fuente · <a id="source" target="_blank" rel="noopener">CDC Perú – MINSA ↗</a></span><span id="foot"></span></footer></main>
<script>
const {rows,head,se,y,url}=__DATA__, $=id=>document.getElementById(id), total=rows.at(-1), regions=rows.slice(0,-1);
const fmt=n=>n.toLocaleString('fr-FR'), pct=n=>n.toFixed(1).replace('.',',')+' %';
const title=s=>s.toLowerCase().replace(/(^| )\S/g,c=>c.toUpperCase()).replace(' De ',' de ');
$('source').href=url;$('cut').textContent='Casos acumulados hasta la SE '+se+' de cada año';
$('area').add(new Option('Perú · Nacional',rows.length-1));
regions.map((r,i)=>[r[0],i]).sort().forEach(([s,i])=>$('area').add(new Option(title(s.replace(' **','')),i)));
$('mode').add(new Option('Acumulado',6));
for(let i=total.length-1;i>=8;i--)$('mode').add(new Option('Semana '+(se+i-total.length+1),i));
const first=se-total.length+9;
$('stamp').textContent='Semana epidemiológica '+se+'  ·  '+y;
$('summary').textContent='Casos notificados del inicio de '+y+' a la SE '+se;
$('foot').textContent='Perú · '+y+' · SE 1–'+se;
function bar(v,m){return '<div class="track"><div class="fill" style="width:'+100*v/Math.max(1,m)+'%"></div></div>'}
function draw(){
 const el=$('curve'), w=rows[+$('area').value].slice(8),max=Math.max(...w),W=Math.max(245,el.clientWidth),H=230;
 const unit=10**Math.floor(Math.log10(Math.max(1,max/4))),step=Math.max(1,Math.ceil(max/4/unit)*unit),top=4*step;
 const x=j=>52+(W-72)*(w.length===1?.5:j/(w.length-1)),Y=v=>196-v/top*166;
 let s='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="Casos por semana epidemiológica"><defs><linearGradient id="shade" x2="0" y2="1"><stop stop-color="#10a392" stop-opacity=".24"/><stop offset="1" stop-color="#10a392" stop-opacity=".02"/></linearGradient></defs><g fill="#526c7e" font-size="11">';
 for(let k=0;k<=4;k++){let h=Y(step*k);s+='<path stroke="#dee7ec" d="M52 '+h+'H'+(W-16)+'"/><text x="45" y="'+(h+4)+'" text-anchor="end">'+fmt(step*k)+'</text>'}
 let path=w.map((v,j)=>(j?'L':'M')+x(j)+' '+Y(v)).join(' ');
 s+='<path fill="url(#shade)" d="'+path+' L'+x(w.length-1)+' 196 L'+x(0)+' 196 Z"/><path fill="none" stroke="#007d73" stroke-width="3" stroke-linejoin="round" d="'+path+'"/>';
 let every=Math.ceil(w.length*26/(W-72));
 w.forEach((v,j)=>{
 let cx=x(j),cy=Y(v),peak=j===w.indexOf(max)&&max>0;
 if((w.length-1-j)%every===0)s+='<text text-anchor="middle" x="'+cx+'" y="218">'+(first+j)+'</text>';
 if(peak)s+='<text text-anchor="middle" font-size="13" font-weight="700" fill="#a64120" x="'+Math.min(cx,W-28)+'" y="'+(cy-12)+'">'+fmt(v)+'</text>';
 s+='<circle cx="'+cx+'" cy="'+cy+'" r="'+(peak?5:3.6)+'" fill="'+(peak?'#cf5230':'#007d73')+'" stroke="white" stroke-width="1.5"/>';
 });
 el.innerHTML=s+'</g></svg><div hidden id="tip"></div>';
 el.onpointermove=e=>{let j=Math.max(0,Math.min(w.length-1,Math.round((e.clientX-el.getBoundingClientRect().left-52)/(W-72)*(w.length-1))));
 const t=$('tip'); t.hidden=false;t.textContent='SE '+(first+j)+' · '+fmt(w[j])+' casos'; t.style.left=Math.min(W-76,Math.max(76,x(j)))+'px';t.style.top=(Y(w[j])-8)+'px'};
 el.onpointerleave=()=>$('tip').hidden=true;
}
function render(){
 const r=rows[+$('area').value],w=r.slice(8),peak=Math.max(...w),i=+$('mode').value,years=r.slice(1,7);
 const change=r[5]?((r[6]-r[5])/r[5])*100:null;
 const region=$('area').selectedOptions[0].text;
 $('metrics').innerHTML=[['Casos acumulados',fmt(r[6]),'SE 1–'+se+' de '+y],['Variación interanual',change===null?'—':(change>0?'+':'')+pct(change),fmt(r[5])+' casos en '+(y-1)],['Casos en la SE '+se,fmt(r.at(-1)),'Semana más reciente'],['Máximo semanal',fmt(peak),(peak?'SE '+(first+w.indexOf(peak))+' · ':'')+'Periodo '+first+'–'+se]].map(([l,v,t])=>'<div><span>'+l+'</span><strong>'+v+'</strong><small>'+t+'</small></div>').join('');
 $('years').innerHTML=years.map((v,j)=>'<div class="annual '+(j===5?'current':'')+'"><span>'+(y-5+j)+'</span>'+bar(v,Math.max(...years))+'<b>'+fmt(v)+'</b></div>').join('');
 $('period').textContent=region+' · SE '+first+'–'+se+' de '+y;
 $('note').textContent=first>1?'Acumulado de las SE 1–'+(first-1)+' · '+fmt(r[7])+' casos':'';
 draw();
 const list=[...regions].sort((a,b)=>b[i]-a[i]);
 $('scope').textContent='Perú · '+(i===6?'SE 1–'+se:'SE '+(first+i-8))+' de '+y+' · '+fmt(total[i])+' casos';
 $('rank').innerHTML=list.map((a,j)=>'<tr class="'+(a===r?'active':'')+'"><td>'+(j+1)+'</td><td>'+title(a[0].replace(' **',''))+'</td><td>'+fmt(a[i])+'</td><td>'+(total[i]?(100*a[i]/total[i]).toFixed(2).replace('.',',')+' %':'—')+'</td><td>'+bar(a[i],list[0][i])+'</td></tr>').join('');
}
window.addEventListener('resize',draw);
$('area').onchange=$('mode').onchange=render;render();
$('save').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff'+[head,...rows].map(r=>r.join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));a.download='dengue_'+y+'_SE'+se+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)};
</script></html>'''


OUTPUT=Path('index.html')
LIMA=timezone(timedelta(hours=-5))
pdf.TOOLS.mupdf_display_errors(False)
def now():
    return datetime.now(LIMA)

def link(y,se):
    return f'https://www.dge.gob.pe/portal/docs/vigilancia/sala/{y}/SE{se:02d}/dengue.pdf'

def candidates(today):
    for y in (today.year,today.year-1):
        upper=min(53, (today-date(y,1,1)).days//7+2)
        for se in range(upper,0,-1):
            yield y,se

def download(y,se,etag):
    url=link(y,se)
    headers={'If-None-Match':etag} if etag else {}
    req=urllib.request.Request(url,headers=headers)
    try:
        resp=urllib.request.urlopen(req,timeout=45)
    except urllib.error.HTTPError as e:
        if e.code==304:return 'same'
        if e.code in (404,410):return None
        raise
    with resp:
        if resp.url.rstrip('/')=='https://www.dge.gob.pe/portalnuevo':return None
        if resp.url!=url or resp.read(5)!=b'%PDF-':
            raise ValueError('Respuesta distinta del PDF oficial')
        raw=bytearray(b'%PDF-')
        # Las tablas están al inicio. Detener la descarga al validar ambas.
        last_error=None
        while len(raw)<64000000:
            chunk=resp.read(1024*1024)
            if not chunk:break
            raw.extend(chunk)
            if len(raw)<6500000 or b'%%EOF' in raw[-1024:] or len(chunk)<1048576:
                try:
                    rows=extract(bytes(raw),y,se)
                    return dict(y=y,se=se,rows=rows,etag=resp.headers.get('ETag'))
                except Exception as e:last_error=e
        raise ValueError(f'No se pudieron validar las tablas: {last_error}')

def refresh(old):
    errors=[]
    for i,(y,se) in enumerate(candidates(now().date())):
        if i>=12 or (y,se)<(old['y'],old['se']):break
        same=(y,se)==(old['y'],old['se'])
        try:
            print(f'Consultando CDC Perú {y} SE {se}',flush=True)
            result=download(y,se,old.get('etag') if same else None)
            if result is None:continue
            if result=='same':result=old
            return result,('Consulta parcial. Falló '+', '.join(errors) if errors else 'Consulta completada')
        except Exception as e:
            print(f'SE {se}: {e}',flush=True)
            errors.append(f'{y} SE {se}')
            if len(errors)>=6:break
    return old,'Sin actualización verificada. Se conserva el último corte válido'

def render(d):
    y,se,rows=d['y'],d['se'],d['rows']
    first=se-len(rows[-1])+9
    head=['Departamento',*range(y-5,y+1),'SE1-'+str(first-1) if first>1 else 'Previas (ninguna)',*[f'SE{i}' for i in range(first,se+1)]]
    payload=json.dumps(dict(rows=rows,head=head,se=se,y=y,url=link(y,se))).replace('<',r'\u003c')
    return HTML.replace('__DATA__',payload).encode()


def current():
    if not OUTPUT.exists():
        return dict(y=2026,se=48,rows=DATA)
    text=OUTPUT.read_text(encoding='utf8')
    obj,_=json.JSONDecoder().raw_decode(text.split('const {rows,head,se,y,url}=',1)[1])
    validate(obj['rows'])
    return {k:obj[k] for k in ('y','se','rows')}

def publish(d):
    validate(d['rows'])
    content=render(d)
    tmp=OUTPUT.with_suffix('.tmp')
    tmp.write_bytes(content)
    tmp.replace(OUTPUT)

if __name__=='__main__':
    old=current()
    d,msg=refresh(old)
    print(msg, d['y'], d['se'])
    if msg.startswith('Sin actualización'):
        print('::warning::Se conserva el HTML anterior. Verifica la disponibilidad o el formato del informe.')
        if not OUTPUT.exists(): publish(old)
    else:
        if msg.startswith('Consulta parcial'):print('::warning::'+msg)
        publish(d)
