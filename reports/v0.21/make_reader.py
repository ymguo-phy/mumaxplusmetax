"""Publish the offline reader from the same ElegantBook manuscript and C550 data.
Requires Python 3.10+. Run after compiling the PDF with XeLaTeX twice.
"""
from pathlib import Path
from html import escape as esc
from base64 import b64encode
import json
import re
import runpy

HERE = Path(__file__).resolve().parent
NAME = "MuMaxPlus-MetaX-v0.21"
def b64(file):
    return b64encode((HERE/file).read_bytes()).decode("ascii")

module = runpy.run_path(str(HERE/"roadmap_data.py"))
data = module["main"]()
verified = module["tables"](data)
tex = (HERE/(NAME+".tex")).read_text(encoding="utf8")
def inline(s):
    s=esc(s.strip()).replace(r"\%", "%").replace("--","–")
    s=s.replace(r"\_", "_")
    s=re.sub(r"\$(\d+\.\d+)\\times10\^{-(\d+)}\$",r"\1 × 10<sup>−\2</sup>",s)
    for key,tag in (("textbf","strong"),("texttt","code")):
        s=re.sub(r"\\"+key+r"\{([^}]+)\}",r"<"+tag+r">\1</"+tag+r">",s)
    s=re.sub(r"\\href\{(https://github\.com/[^{}]+)\}\{([^}]+)\}",r'<a href="\1" target="_blank" rel="noopener">\2</a>',s)
    if "\\" in s: raise ValueError(s)
    return s

def gridtable(lines,ch,number):
    caption=inline(next(x[9:-1] for x in lines if x.startswith(r"\caption{")))
    rows=[list(map(inline,r[:-2].split(" & "))) for r in lines if r.endswith("\\\\")]
    label=f"表 {ch}.{number}"
    num=len(rows[0])>3
    if num:
        # All published decimal cells are independently checked against CSV / JSON.
        cells=verified.pop((ch,number))
        assert rows[1:]==cells and all(len(row)==len(rows[0]) for row in rows)
    cls="numbers" if num else "words"
    out=f'<figure class="tab {cls}"><figcaption><b>{label}</b>{caption}</figcaption><div tabindex="0" role="region" aria-label="{label}"><table><thead><tr>'
    out+="".join(f'<th scope="col">{v}</th>' for v in rows[0])+"</tr></thead><tbody>"
    for row in rows[1:]:
        out+=f'<tr><th scope="row">{row[0]}</th>'
        for i,s in enumerate(row[1:],1):
            style="loss" if s.startswith("-") else "em" if num and ((ch,number,i) in [(2,5,5),(2,3,5),(2,4,5),(2,1,4),(2,2,4),(3,1,3),(3,2,5),(4,1,5),(4,2,4),(5,1,4)]) else ""
            out+=f'<td class="{style}" data-label="{rows[0][i]}">{s}</td>'
        out+="</tr>"
    return out+"</tbody></table></div></figure>"

def diagram(lines,ch):
    cap=inline(next(x[9:-1] for x in lines if x.startswith(r"\caption{")))
    if ch==1:
        nodes=[inline(re.search(r" \{(.+)\};$",r)[1]) for r in lines if r.startswith(r"\node[")]
        assert len(nodes)==28
        out='<figure class="track"><ol>'
        for k in range(0,len(nodes),4):
            version,status,heading,detail=nodes[k:k+4]
            cls={"已完成":"past","当前版本":"now","建议":"future","待评估":"later"}[status]
            out+=f'<li class="{cls}"><span>{version}<small>{status}</small></span><div><strong>{heading}</strong><p>{detail}</p></div></li>'
        out+='</ol>'
    else:
        raise ValueError("unexpected diagram")
    return out+f'<figcaption><b>图 {ch}.1</b>{cap}</figcaption></figure>'

reader = """<section id="compare" class="compare" aria-label="交互对照">
<h3>按任务比较 V0.20 和 V0.21</h3>
<div class="controls"><div role="group" aria-label="精度"><button data-precision="32" aria-pressed="false">FP32</button><button data-precision="64" aria-pressed="true">FP64</button></div>
<label>网格<select id="shape" aria-label="物理网格"></select></label>
<label>任务<select id="task" aria-label="任务类型">
<option value="step">稳态单步</option><option value="field">独立求场</option><option value="warm">缓存首用</option>
<option value="1">缓存首用 + 1 步</option><option value="10">缓存首用 + 10 步</option><option value="50">缓存首用 + 50 步</option><option value="256">缓存首用 + 256 步</option>
</select></label></div><div id="chart" aria-live="polite" aria-atomic="true"></div>
<div class="compare-foot"><small id="calc-note"></small><button id="csv">下载全部对照 CSV</button></div></section>"""

cold = """<section id="cold" class="compare" aria-label="三版空缓存作业估算">
<h3>如果从空缓存开始，哪一版先算完？</h3>
<div class="controls"><label>任务长度<select id="length" aria-label="冷启动步数">
<option value="1">1 步</option><option value="10">10 步</option><option value="50">50 步</option>
<option value="256" selected>256 步</option><option value="1000">1,000 步</option><option value="10000">10,000 步</option>
</select></label><span>128×64×8　FP32</span></div>
<div id="coldPlot" aria-live="polite" aria-atomic="true"></div>
<div class="compare-foot"><small>取三版独立补测中各版 6 次估算总耗时的中位数。浅灰为首次求场，金色为额外预热，紫色为积分。长任务假设步时不变，未计进程启动与输出。</small></div>
</section>"""
body=[]
titles=[]
lines=tex.split(r"\mainmatter",1)[1].split(r"\end{document}")[0].splitlines()
i=0
ch=0
while i<len(lines):
    line=lines[i].strip()
    i+=1
    if not line or line.startswith(("%",r"\clearpage")):continue
    if line.startswith(r"\chapter{"):
        if ch:body.append("</article>")
        ch+=1
        section=tbl=0
        title=inline(line[9:-1])
        titles.append(title)
        body.append(f'<article id="c{ch}"><h2><span>第 {ch} 章</span>{title}</h2>')
    elif line.startswith(r"\section{"):
        section+=1
        body.append(f'<h3 id="s{ch}-{section}"><span>{ch}.{section}</span>{inline(line[9:-1])}</h3>')
    elif line.startswith(r"\begin{"):
        kind=line[7:].split("}")[0]
        end=lines.index(r"\end{"+kind+"}",i)
        block=lines[i:end]
        i=end+1
        if kind=="figure":body.append(diagram(block,ch))
        elif kind=="verbatim":body.append("<pre><code>"+esc("\n".join(block))+"</code></pre>")
        elif kind=="table":
            tbl+=1
            if (ch,tbl)==(5,1):body.append(reader)
            if (ch,tbl)==(2,4):body.append(cold)
            body.append(gridtable(block,ch,tbl))
        else:raise ValueError(kind)
    else:body.append("<p>"+inline(line)+"</p>")
body.append("</article>")
assert ch==len(titles)==6 and not verified
nav="".join(f'<a href="#c{i}"><small>{i:02}</small>{t}</a>' for i,t in enumerate(titles,1))
contents="\n".join(body)
template="""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><meta name="description" content="MuMax+ 沐曦开发报告与 C550 性能分析。比较 V0.20 和 V0.21 两种精度的实测与估算结果。">
<title>MuMax+ 沐曦开发报告 · V0.21</title>
<style>@@STYLE@@</style></head>
<body id="top"><a href="#c1" class="skip">跳至正文</a>
<div class="shell"><header><div class="brand"><img width="81" height="37" src="data:image/png;base64,@@LOGO@@" alt="MuMax+"><span>MuMax+ MetaX</span></div>
<div class="actions"><a href="#compare" class="key-link">交互对照</a><a class="get" href="data:application/pdf;base64,@@PDF@@" download="MuMaxPlus-MetaX-v0.21.pdf"><svg width="17" height="17" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/></svg>下载 PDF</a></div></header>
<div class="cover"><div class="art"><img alt="紫绿自旋箭头构成的半斯格明子磁化纹理" src="data:image/png;base64,@@ART@@"></div>
<div class="title"><small>独立移植研究　/　2027 年 1 月 1 日</small>
<h1>MuMax+ 沐曦开发报告</h1><p>V0.21 八层网格、整步选路与三维平面 FFT</p>
<div class="byline">沐曦 C550 <i></i> MXMACA 3.10.2 <i></i> <a href="#c6">c611deb</a></div></div></div>
<div class="layout"><nav aria-label="报告目录"><strong>目录</strong>@@NAV@@<div class="ref"><a href="https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.21" target="_blank" rel="noopener">公开仓库 ↗</a><a href="#top">返回封面 ↑</a></div></nav><main>@@CONTENT@@</main></div>
<footer><span>MuMax+ MetaX　V0.21</span><a href="#top">返回封面 ↑</a></footer></div>
<script type="application/json" id="records">@@DATA@@</script>
<script>@@JS@@</script></body></html>"""
styles="""
:root{--plum:#5c246a;--blue:#175bbb;--ink:#202531;--sub:#566174;--green:#237141;--bad:#a43722;--rule:#dce2eb;--mist:#f4f6fa;--song:"Songti SC","STSong","Source Han Serif SC","SimSun",serif;--sans:"Segoe UI","PingFang SC","Microsoft YaHei UI","Microsoft YaHei",sans-serif}
*{box-sizing:border-box}html{scroll-padding-top:28px}body{margin:0;color:var(--ink);background:white;font:16px/1.93 var(--sans);font-variant-numeric:tabular-nums}a{color:var(--blue);text-underline-offset:.22em}a:hover{color:var(--plum)}
:focus-visible{outline:3px solid var(--blue);outline-offset:4px}
.skip{position:fixed;top:-200px;z-index:10;padding:10px 20px;background:white}.skip:focus{top:0}
.shell{max-width:1296px;margin:auto;padding:0 52px}
header,footer,.brand,.actions,.get,.byline{display:flex;align-items:center}
header,footer{justify-content:space-between}header{height:83px}.brand{gap:17px;font:700 20px/1.4 Georgia,serif;letter-spacing:-.5px}.brand span{border-left:1px solid var(--rule);padding-left:17px}.brand img{object-fit:contain}
.actions{gap:28px}header a{text-decoration:none;font-size:14px;font-weight:600}.key-link{color:var(--ink)}.get{gap:8px;padding:6px 15px;border:1px solid var(--plum);color:var(--plum);border-radius:5px}.get:hover{color:white;background:var(--plum)}
.cover{position:relative;isolation:isolate;overflow:hidden;background:#faf9fb;border-bottom:10px solid var(--plum);min-height:302px;display:flex;align-items:center}
.art{position:absolute;inset:0 0 0 49%;z-index:-1}.art img{width:100%;height:100%;object-fit:cover;object-position:49% 48%}.art:after{content:"";position:absolute;inset:0;background:linear-gradient(to right,#faf9fb 0%,rgba(250,249,251,.8) 8%,transparent 34%)}
.title{padding:40px 0 42px 4.3%}.title small{font-size:14px;color:var(--plum);font-weight:600}
h1,h2,h3{font-family:Georgia,var(--song);line-height:1.38;text-wrap:balance}h1{font-size:clamp(31px,3.5vw,48px);margin:15px 0 4px;color:#1a1424;letter-spacing:-.035em}
.title p{font-size:clamp(16px,1.52vw,21px);margin:0;color:#414254}.byline{gap:13px;color:var(--sub);font-size:13px;margin-top:30px}.byline i{height:4px;width:4px;background:#838394;border-radius:100%}.byline a{color:inherit}
.layout{display:grid;grid-template-columns:232px minmax(0,1fr);gap:clamp(42px,6vw,98px);padding:54px 2.3% 24px 0}
nav{position:sticky;top:34px;align-self:start;line-height:1.5;font-size:14px}nav strong{display:block;color:var(--sub);padding-left:16px;margin-bottom:19px;font-family:var(--song);font-size:18px}
nav a{display:flex;align-items:baseline;gap:13px;padding:11px 4px 11px 16px;color:var(--sub);border-left:2px solid #e6e8ef;text-decoration:none}
nav small{font-size:12px;color:#6f7687}nav a[aria-current],nav a:hover{color:var(--blue);border-color:var(--blue);font-weight:600;background:#f5f8fe}nav a[aria-current] small{color:var(--blue)}
.ref{padding:18px 0 0 16px;margin-top:21px;border-top:1px solid var(--rule);display:flex;gap:20px}.ref a{border:0;padding:0;font-size:13px}
main{min-width:0;max-width:852px}h2{font-size:30px;margin:0 0 23px;display:flex;align-items:center;gap:17px;color:#17365d}h2 span{font:600 15px var(--sans);color:var(--blue);padding-right:17px;border-right:1px solid #b7cbe5;white-space:nowrap}
article+article{border-top:1px solid #acc1df;margin-top:56px;padding-top:44px}
p{margin:14px 0;overflow-wrap:anywhere}main p strong{color:#1c2d4a}#c1>p:first-of-type{font-size:18px;line-height:1.88}h3{font-size:22px;color:var(--blue);margin:37px 0 14px}h3 span{font:500 .87em Georgia,serif;margin-right:12px}
code{font-size:.92em;color:var(--plum)}pre{padding:18px 20px;background:var(--mist);font-size:15px;line-height:1.75;white-space:pre-wrap;overflow-wrap:anywhere;border-left:3px solid var(--blue)}
figure{margin:27px 0}figcaption{color:var(--sub);font-size:14px;margin:12px 0;line-height:1.65}figcaption b{color:var(--blue);margin-right:12px}
.track{margin:38px 0 32px}.track ol{list-style:none;margin:0;padding:0}.track li{--c:var(--blue);display:grid;position:relative;grid-template-columns:153px 1fr;column-gap:34px;line-height:1.6;padding:0 0 24px}
.track li:before{content:"";position:absolute;left:152px;top:14px;height:100%;border-left:2px solid var(--blue)}
.track li:after{content:"";position:absolute;left:146px;top:8px;width:10px;height:10px;border-radius:50%;background:var(--c);border:2px solid var(--c)}
.track li:last-child{padding-bottom:0}.track li:last-child:before{display:none}
.track .now{--c:var(--plum)}.track .future{--c:var(--green)}.track .later{--c:#687187}
.track li:not(.past):before{border-left:2px dashed #b0becd}.track li.now:after{box-shadow:0 0 0 3px white,0 0 0 5px #dcc2e5}
.track .future:after,.track .later:after{background:white}
.track li>span{font-size:15px;text-align:right;color:var(--c);padding-right:25px;font-weight:650}.track small{display:block;font-size:13px;font-weight:500;margin-top:4px}.track strong{font-size:17px;color:var(--c)}.track p{color:#454f62;font-size:15px;margin:1px 0 0}.track figcaption{margin:20px 0 0}
table{width:100%;font:14px/1.65 var(--sans);border-collapse:collapse;font-variant-numeric:tabular-nums;border-block:1.4px solid #3c475a}
.tab>div{overflow-x:auto}th,td{text-align:left;padding:11px 10px;vertical-align:top}th{font-weight:600}thead{color:#263447;border-bottom:1px solid #737e91;background:#f6f8fb}tbody tr+tr{border-top:1px solid #e3e7ec}tbody th{color:#243950;white-space:nowrap}tbody tr:hover{background:#f9f9fc}
.words td{width:40%;overflow-wrap:anywhere}.words tr td:only-of-type{width:auto}.numbers :is(td,th){text-align:right;white-space:nowrap;padding:8px 7px}.numbers th:first-child{text-align:left}
.loss{color:var(--bad);font-weight:600}.em{color:var(--green);font-weight:600}
.segments{border-top:1px solid var(--rule);padding-top:14px}.range,.axis{display:grid;grid-template-columns:92px 1fr 123px;align-items:center;gap:15px;font-size:14px}.range{padding-block:8px}.range strong{text-align:right}.r4{--line:var(--blue)}.r5{--line:var(--plum)}.scale{position:relative;height:4px;border-radius:2px;background:#e4e8ef}.scale i,.scale u{position:absolute;background:var(--line);height:100%}.scale u{top:-2px;width:8px;height:8px;border-radius:100%;transform:translateX(-50%)}
.axis div{grid-column:2;display:flex;justify-content:space-between;color:var(--sub);font-size:12px}

.compare{margin:33px 0 28px;border-block:2px solid var(--plum);padding:21px 0 18px}.compare h3{color:var(--plum);margin:0 0 18px}
.controls{display:flex;gap:17px;align-items:center;flex-wrap:wrap}.controls label{display:flex;gap:8px;align-items:center;color:var(--sub);font-size:14px}.controls div{display:flex;border:1px solid #afb6c4;border-radius:5px;overflow:hidden}
button,select{background:white;font:500 14px/1.5 var(--sans);color:#273347;cursor:pointer;border:1px solid #afb6c4;border-radius:5px;padding:8px}
select{max-width:100%}.controls button{border:0;min-width:64px;border-radius:0}.controls button:focus-visible{outline-offset:-3px}.controls button[aria-pressed=true]{background:var(--plum);color:white}
#coldPlot{padding:15px 0 12px;font-variant-numeric:tabular-nums}
#coldPlot p{font-size:15px;margin:0 0 12px}
#coldPlot .barrow>div{display:flex}
#coldPlot i:nth-child(1){background:#acb9ce}
#coldPlot i:nth-child(2){background:#d39e43}
#coldPlot i:nth-child(3){background:var(--plum)}
#chart{padding:16px 0 8px}#chart p{margin:2px 0 15px;font-size:15px}#chart p b{font-size:20px}
.barrow{display:grid;grid-template-columns:54px 1fr 112px;align-items:center;gap:14px;font-size:14px;line-height:2.25}
.barrow>div{background:#f0f2f6}.barrow i{height:16px;display:block;background:#8191aa}.barrow+.barrow i{background:var(--plum)}.barrow strong{text-align:right;font-weight:600}
.scatter{display:grid;grid-template-columns:repeat(6,1fr);gap:7px;padding:12px 0 16px;margin-top:6px;border-top:1px solid var(--rule)}
.scatter>div{display:flex;flex-direction:column;align-items:center;border-left:1px solid var(--rule);line-height:1.6}
.scatter>div:first-child{border-left:0}.scatter small{font-size:12px;color:var(--sub)}.scatter b{font-size:15px;font-weight:600}
#chart .subhead{font-weight:400;color:var(--sub);font-size:13px;margin-top:13px;margin-bottom:3px}
@media(max-width:585px){.scatter{grid-template-columns:repeat(3,1fr);row-gap:11px}.scatter>div:nth-child(4){border:0}}
.compare-foot{display:flex;justify-content:space-between;gap:20px;align-items:center;line-height:1.55;color:var(--sub)}#csv{color:var(--blue);white-space:nowrap;border:0;padding:6px;font-weight:600}#csv:hover{text-decoration:underline}
footer{margin:64px 0 32px;color:var(--sub);font-size:14px;border-top:2px solid var(--plum);padding-top:20px}
@media(max-width:1060px){.shell{padding:0 30px}.layout{grid-template-columns:190px minmax(0,1fr);gap:28px;padding-right:0}nav a{padding-left:8px;font-size:13px;gap:9px}.ref{padding-left:8px;gap:12px}.title{padding-left:3%}.cover{min-height:264px}.art{left:51%}}
@media(max-width:920px){.layout{display:block;padding-top:0}.art{left:51%}.cover{min-height:220px}.title{padding-bottom:33px;padding-top:32px}nav{position:relative;top:auto;display:flex;flex-wrap:wrap;border-bottom:1px solid var(--rule);padding:13px 0;margin-bottom:32px;gap:4px 12px}nav a{border:0;padding:4px 0}nav strong,.ref{display:none}nav a[aria-current]{background:white}main{max-width:none}}
@media(max-width:680px){
.shell{padding:0 19px}header{height:66px}.brand{gap:8px}.brand span{display:none}.brand img{width:64px}.actions{gap:13px}.actions a{font-size:13px}.get{padding:4px 9px}.cover{display:flex;flex-direction:column;align-items:stretch;margin:0 -19px;background:white;border:0}
.art{position:relative;inset:auto;height:clamp(128px,38vw,200px);border-bottom:7px solid var(--plum)}.art:after{display:none}.title{padding:22px 19px 10px}.title small{font-size:12px}h1{font-size:clamp(23px,6.7vw,33px);margin:7px 0 4px}.title p{font-size:15px}.byline{margin-top:15px;gap:9px;font-size:12px}
nav{margin-bottom:26px;gap:1px 14px;justify-content:flex-start}nav a{gap:5px}nav a small{font-size:11px}body{font-size:15px;line-height:1.85}h2{font-size:23px;gap:12px;margin-bottom:14px}h2 span{font-size:13px;padding-right:10px}h3{font-size:19px;margin-top:26px}#c1>p:first-of-type{font-size:16px}
article+article{margin-top:34px;padding-top:31px}.track{margin-top:23px}.track li{grid-template-columns:95px 1fr;column-gap:15px;padding-bottom:19px}.track li>span{font-size:12px;padding-right:16px;line-height:2}.track small{margin:0;font-size:12px}.track li:before{left:95px;top:12px}.track li:after{left:90px;top:6px;height:8px;width:8px}.track strong{font-size:15px}.track p{font-size:14px}
.words :is(table,tbody,tr,td,th){display:block}.words thead{display:none}.words tr{padding:9px 0}.words td,.words th{padding:3px 4px;width:auto}.words th{color:var(--blue);font-size:15px}.words td:before{content:attr(data-label);display:block;color:var(--sub);font-size:12px}
.numbers :is(td,th){font-size:13px}.numbers tr th:first-child{position:sticky;left:0;background:white;border-right:1px solid #ddd}.tab.numbers figcaption:after{display:block;content:"左右滑动查看完整表格";font-size:12px;padding-top:4px}
.range,.axis{font-size:12px;grid-template-columns:66px 1fr 96px;gap:5px}.axis div{font-size:10px}.controls{gap:11px}.controls label{flex:1;justify-content:space-between;gap:6px}.controls label:last-child{flex-basis:100%}.controls label:last-child select{flex:1}.controls button{min-width:50px}.controls select{padding:7px 2px;font-size:13px}
.barrow{grid-template-columns:40px 1fr 94px;gap:9px;font-size:13px}.compare-foot{gap:9px}#chart p b{font-size:17px}#chart p{font-size:14px}.compare{margin-top:23px}.compare-foot{flex-wrap:wrap}#csv{padding:0;font-size:13px}
}
@media print{.shell{padding:0}.layout{display:block}header,nav,.actions,footer,.compare,.skip{display:none}.cover{min-height:175px}.title{padding:15px}h1{font-size:23pt}main{max-width:none}body{font-size:10pt}.tab>div{overflow:visible}table,.numbers :is(td,th){font-size:9pt}.numbers :is(td,th){padding:4px}article+article{break-before:page;margin:0;padding-top:10px}h2,h3{break-after:avoid}figure,tr{break-inside:avoid}*{print-color-adjust:exact}}
"""
js=r"""
"use strict";
const data=JSON.parse(document.getElementById('records').textContent);
const byId=id=>document.getElementById(id);
function coldDraw(){
  const count=Number(byId('length').value);
  const points=Object.entries(data.coldStarts).map(([version,runs])=>{
    const sorted=runs.map(([first,extra,step])=>[first+extra+step*count,first,extra,step*count]).sort((a,b)=>a[0]-b[0]);
    const parts=sorted[2].map((x,i)=>(x+sorted[3][i])/2);
    return [version.replace('V','V0.'),...parts];
  });
  const top=Math.max(...points.map(x=>x[1])), best=Math.min(...points.map(x=>x[1]));
  let out='<p>空缓存估算 · '+count+' 步，<b>'+points.filter(x=>x[1]===best).map(x=>x[0]).join('、')+'</b> 用时最短</p>';
  for(const [ver,total,...parts] of points){
    const detail=parts.map((v,i)=>['首次求场','额外预热','积分'][i]+' '+v.toFixed(2)+' ms').join('，');
    out+='<div class="barrow" title="'+detail+'"><span>'+ver+'</span><div role="img" aria-label="'+detail+'">'+parts.map(v=>'<i style="width:'+(v/top*100).toFixed(5)+'%"></i>').join('')+'</div><strong>'+total.toFixed(2)+' ms</strong></div>';
  }
  byId('coldPlot').innerHTML=out;
}
byId('length').addEventListener('change',coldDraw);coldDraw();
let fp=32;
const precision=Array.from(document.querySelectorAll('[data-precision]'));
const grid=byId('shape'),task=byId('task');
for(const g of data.grids.filter(g=>g.bits===fp)) grid.add(new Option(g.shape,g.id));
grid.value="C";
function draw(){
  const g=data.grids.find(x=>x.bits===fp&&x.id===grid.value),k=task.value;
  const estimate=k in g.jobs,[a,b,p,wins]=estimate?g.jobs[k]:g[k];
  const unit=estimate||k==="warm"?"ms":"µs";
  const source=estimate?"缓存命中估算":"C550 实测";
  const gain=p>=0;
  const label=source+" · V0.21 耗时 ";
  let note=estimate?"逐轮相加首次求场、两步预热的额外开销和稳态步时，再取第 2 至 6 轮中位数。未计进程启动与输出。":
     k==="warm"?"首轮建立缓存。用其余五轮新进程建模至首次求场的中位数。V0.21 在 "+wins+"/5 轮中用时更短。":
     "六轮各 11 个样本，按合并样本计算中位数。V0.21 在 "+wins+"/6 轮中用时更短。";
  let markup='<p>'+label+'<b class="'+(gain?"em":"loss")+'">'+(gain?"下降 ":"增加 ")+Math.abs(p).toFixed(2)+'%</b></p>';
  for(const [i,v] of [a,b].entries()){
    markup+='<div class="barrow"><span>V0.'+(20+i)+'</span><div><i style="width:'+(100*v/Math.max(a,b)).toFixed(4)+'%"></i></div><strong>'+v.toFixed(2)+' '+unit+'</strong></div>';
  }
  if(k==="step"){
    markup+='<p class="subhead">逐轮耗时降幅，负数表示变慢。奇数轮 V0.20 先运行。</p><div class="scatter">';
    g.rounds.forEach((v,i)=>{markup+='<div><small>第 '+(i+1)+' 轮</small><b class="'+(v<0?'loss':'em')+'">'+(Math.abs(v)<.005?'≈0':(v>0?'+':'')+v.toFixed(2))+'%</b></div>'});
    markup+='</div>';
    if(g.path!=='none')note+=' 该组整步选用 '+g.path+'，首次调优 '+g.tune.toFixed(2)+' ms。此项未计入稳态单步。';
    if(g.id==='C')note+=' 三版空缓存对照见第 2 章，强制分批结果见第 3 章。';
  }
  byId('chart').innerHTML=markup;
  byId('calc-note').textContent=note;
  precision.forEach(el=>el.setAttribute("aria-pressed",Number(el.dataset.precision)===fp?"true":"false"));
}
precision.forEach(el=>el.addEventListener('click',()=>{fp=Number(el.dataset.precision);draw()}));
grid.addEventListener('change',draw);task.addEventListener('change',draw);draw();
byId('csv').addEventListener('click',()=>{
 const rows=[["网格","精度","任务","类型","V0.20","V0.21","单位","耗时降幅(%)","新版更快轮数"]];
 for(const g of data.grids){
  for(const k of Array.from(task.options).map(x=>x.value)){
    const est=k in g.jobs,[a,b,p,wins]=est?g.jobs[k]:g[k];
    rows.push([g.shape,'FP'+g.bits,task.querySelector('option[value="'+k+'"]').textContent,est?"估算":"实测",a,b,est||k==="warm"?"ms":"µs",p.toFixed(6),wins===undefined?"":wins]);
  }
 }
 const dl=document.createElement('a');
 dl.href=URL.createObjectURL(new Blob(["\uFEFF"+rows.map(r=>r.join(",")).join("\r\n")],{type:"text/csv;charset=utf-8"}));
 dl.download="MuMaxPlus-C550-v0.21.csv";dl.click();setTimeout(()=>URL.revokeObjectURL(dl.href),2000);
});
const chapters=Array.from(document.querySelectorAll('article'));
const menu=Array.from(document.querySelectorAll("nav>a"));
let active=null;
function follow(){
 let visible=0;
 chapters.forEach((el,i)=>{if(el.getBoundingClientRect().top<=140)visible=i});
 if(window.scrollY+innerHeight>document.documentElement.scrollHeight-3)visible=chapters.length-1;
 if(visible===active)return;
 active=visible;
 menu.forEach((a,i)=>{if(i===active)a.setAttribute("aria-current","location");else a.removeAttribute("aria-current")});
}
window.addEventListener('scroll',follow,{passive:true});follow();
"""

out=template
for key,val in dict(STYLE=styles,JS=js,LOGO=b64("figure/logo.png"),PDF=b64(NAME+".pdf"),
                    ART=b64("figure/Spin3D-Meron-PurpleGreen.png"),NAV=nav,CONTENT=contents,
                    DATA=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)).items():
    out=out.replace("@@"+key+"@@",val)
assert "@@" not in out and out.count('<article ')==6 and out.count('<table>')==11
path=HERE/(NAME+".html")
path.write_text(out,encoding="utf8",newline="\n")
print("Checked numerical tables and generated",path.name,path.stat().st_size)
