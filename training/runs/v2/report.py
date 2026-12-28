"""Run beside an extracted notebook results folder to make a portable HTML report."""
import csv
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent

def rows(name):
    with (folder / (name + '.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def read(name):
    return json.loads((folder / (name + '.json')).read_text(encoding='utf-8'))

settings = read('settings')
data = dict(summary=read('metrics'), breeds=rows('per_breed'), pairs=rows('confused_pairs'),
            models=rows('validation'), strategies=rows('strategies'), counts=rows('counts'), clean=settings['deduplicate'])
template = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dog breed classification · Evaluation report</title>
<style>
:root{--ink:#102f43;--quiet:#4f6778;--teal:#007567;--pale:#d9efea;--bg:#f4f7f7;--line:#dce5e7;--rust:#ac432f;--rule:1px solid var(--line)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.48 system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1170px,94%);margin:0 auto;padding:34px 0 45px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(28px,4vw,42px);letter-spacing:-.04em;line-height:1.18;margin-bottom:8px}
h2{font-size:22px;letter-spacing:-.025em}h3{font-size:17px;line-height:1.27;letter-spacing:-.015em}
.eyebrow{font-size:11px;letter-spacing:.15em;color:var(--teal);font-weight:800;margin-bottom:12px}
.topline,.filters,.line,.heading{display:flex;align-items:center;justify-content:space-between;gap:12px}
.heading{flex-wrap:wrap;margin-bottom:16px}.topline{margin-bottom:14px;border-bottom:var(--rule);padding-bottom:12px}
.topline .eyebrow{margin:0}.sub,p,small{color:var(--quiet)}.sub{font-size:14px}small{font-size:12px}
.cards,.grid,.twoup{display:grid;gap:16px}.cards{grid-template-columns:repeat(3,1fr);margin:24px 0 30px}
.card,.panel{background:white;border:var(--rule);border-radius:14px;min-width:0}.card{padding:18px 22px}
.card:first-child{background:var(--ink);color:white}.card:first-child small{color:#bfe7de}
.card strong{font-size:clamp(28px,4vw,40px);line-height:1.3;letter-spacing:-.04em;display:block}
.card span{font-weight:650;font-size:14px}.grid{grid-template-columns:minmax(0,1.95fr) minmax(300px,1fr)}
input,select,button{font:inherit;color:inherit}input,select{background:white;padding:9px 12px;border:var(--rule);border-radius:8px;font-size:14px;min-width:0}
input{width:225px}button{background:none;border:none;cursor:pointer;text-align:left;font-weight:650;padding:0}
:focus-visible{outline:3px solid #cc7410;outline-offset:2px}.scroll{max-height:463px;overflow:auto;border-radius:14px 14px 0 0}
table{width:100%;border-spacing:0;font-size:13px;white-space:nowrap;text-align:right}th,td{padding:12px 11px}
th{font-size:12px;font-weight:650;color:var(--quiet);background:#eef3f5;position:sticky;top:0;z-index:1}
td{border-top:var(--rule)}td:first-child,th:first-child{text-align:left;padding-left:18px}td:last-child,th:last-child{padding-right:18px}
tbody tr[data-id]{cursor:pointer}tr[data-id]:hover{background:#f0f7f6}tr.active{background:#e2f4ee;color:#005b51}
tr.active td:first-child{box-shadow:inset 4px 0 var(--teal)}.f1{color:var(--teal);font-weight:800}
.foot{padding:12px 18px;border-top:var(--rule);font-size:12px;color:var(--quiet)}
aside,.box{padding:22px}aside h2{line-height:1.16;margin-bottom:8px}.line{margin-top:12px;font-size:14px}
.track{height:7px;background:#e6edee;border-radius:5px;margin-top:6px;overflow:hidden}
.fill{height:100%;background:var(--teal);border-radius:5px}hr{border:0;border-top:var(--rule);margin:19px 0}
aside p{font-size:13px;margin:5px 0}aside .mistake{margin-top:8px;font-size:13px}.mistake b{color:var(--rust)}
.twoup{grid-template-columns:1fr 1fr;margin:20px 0 24px}.box p{font-size:13px;margin:7px 0 14px}
.tag{display:inline-block;background:var(--pale);color:#005b51;padding:2px 7px;border-radius:5px;font-size:11px;font-weight:700;margin-left:5px}
.box .line{border-top:var(--rule);padding:10px 0;margin:0;font-size:13px}.note{max-width:940px;font-size:13px}
@media(max-width:950px){.grid{grid-template-columns:1fr}aside{padding:18px}.cards{gap:10px}.card{padding:14px}.twoup{gap:12px}}
@media(max-width:650px){main{padding:18px 0}.cards{grid-template-columns:1fr 1fr;gap:8px;margin:18px 0 23px}
.card:first-child{grid-column:span 2}.card small{font-size:11px}.card span{font-size:13px}.card{padding:12px}
.twoup{grid-template-columns:1fr}.filters{width:100%;gap:6px}.filters input{width:50%}.filters select{width:50%}
td,th{padding:11px 9px}tr>:nth-child(3),tr>:nth-child(4),tr>:nth-child(5){display:none}
tr>:first-child{white-space:normal}tr td:first-child button{white-space:normal}
.scroll{max-height:345px}.topline small{font-size:10px}h2{font-size:20px}.box{padding:17px}}
@media print{body{background:white}.filters{display:none}.scroll{max-height:none;overflow:visible}.grid,.twoup{display:block}aside,.box{break-inside:avoid}.panel{margin-bottom:15px}th{position:static}}
</style></head><body><main>
<div class="topline"><div class="eyebrow">MODEL EVALUATION &nbsp; / &nbsp; V2</div><small id="meta"></small></div>
<h1>Dog breed classification</h1><p class="sub" id="summary"></p>
<section class="cards" id="cards" aria-label="Test metrics"></section>
<div class="heading"><div><h2>Breed explorer</h2><p class="sub">Select a breed to see its errors in both directions.</p></div>
<div class="filters"><input type="search" id="filter" placeholder="Find a breed" aria-label="Find a breed">
<select id="order" aria-label="Sort breeds"><option value="f1">Lowest F1 first</option><option value="recall">Lowest recall first</option>
<option value="precision">Lowest precision first</option><option value="high">Highest F1 first</option><option value="breed">Breed A to Z</option></select></div></div>
<div class="grid"><section class="panel"><div class="scroll" id="scroller"><table><thead><tr>
<th>Breed</th><th>F1</th><th>Precision</th><th>Recall</th><th id="k"></th><th>Photos</th></tr></thead><tbody id="body"></tbody></table></div>
<div class="foot" id="foot"></div></section><aside class="panel" id="detail" aria-live="polite"></aside></div>
<div class="twoup"><section class="panel box"><h3>Model selection</h3>
<p>Initial validation macro F1 by encoder. The selected features were then tested with multiple training seeds and prediction strategies.</p><div id="models"></div></section>
<section class="panel box"><h3>Confidence calibration</h3><p>Raw and calibrated test scores. Lower is better for both measures. Temperature was fitted on validation images.</p><div id="cal"></div></section></div>
<div class="twoup"><section class="panel box"><h3>Validation by strategy</h3>
<p>Macro F1 for each head. Two views average the original crop and its reflection.</p><div id="strategies"></div></section>
<section class="panel box"><h3>Review threshold</h3>
<p id="rule"></p><div id="review"></div></section></div><section class="panel box" style="margin-bottom:18px"><h3>Same-split comparison</h3><p id="comparison"></p><div id="quality"></div></section>
<p class="note" id="note"></p></main>
<script>
const d=__REPORT_DATA__, s=d.summary, m=s.scores, $=id=>document.getElementById(id);
const fmt=(n,p=2)=>(100*n).toFixed(p)+'%', num=n=>Number(n).toLocaleString('en-US');
const escapeText=a=>String(a).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const printName=a=>escapeText(a.replaceAll('-',' ').replaceAll('_',' '));
const title={both:'DINOv2 + EfficientNet-B0',dino:'DINOv2',b0:'EfficientNet-B0'};
$('meta').textContent=s.classes+' breeds  ·  '+num(s.test_images)+' test photos';
$('summary').textContent=title[s.model]+'  ·  '+num(s.correct)+' correct predictions  ·  '+num(s.test_images-s.correct)+' errors  ·  '+(s.visual_audit?'Visual matches screened':d.clean?'Exact duplicates removed':'Duplicates retained');
$('cards').innerHTML=[['Top-1 accuracy','top1'],['Top-'+m.k+' accuracy','top_k'],['Macro F1','macro_f1']].map(([label,key])=>{
const ci=s.ci95[key];return '<div class="card"><span>'+label+'</span><strong>'+fmt(m[key])+'</strong><small>95% CI &nbsp;'+fmt(ci[0],1)+' – '+fmt(ci[1],1)+'</small></div>'}).join('');
$('k').textContent='Top-'+m.k;
const line=(a,b,style='')=>'<div class="line '+style+'"><span>'+a+'</span><b>'+b+'</b></div>';
$('models').innerHTML=d.models.sort((a,b)=>b.val_f1-a.val_f1).map(x=>line(title[x.option]+(x.option===s.model?'<span class="tag">Selected</span>':''),fmt(x.val_f1))).join('');
$('cal').innerHTML=line('Calibration error',fmt(m.uncalibrated_ece)+' → '+fmt(m.ece))+line('Log loss',m.uncalibrated_log_loss.toFixed(4)+' → '+m.log_loss.toFixed(4))+line('Temperature',s.temperature.toFixed(3));
$('strategies').innerHTML=d.strategies.sort((a,b)=>b.val_f1-a.val_f1).map(x=>line(escapeText(x.strategy)+(x.mirror==='True'?' · two views':' · one view')+(x.selected==='True'?'<span class="tag">Selected</span>':''),fmt(x.val_f1))).join('');
const r=s.review,b=s.baseline;
$('rule').textContent='Flag photos below '+fmt(r.threshold,0)+' confidence for review. The full test scores include every flagged photo.';
$('review').innerHTML=line('Photos flagged',num(r.flagged)+' / '+num(s.test_images))+line('Errors flagged',num(r.errors_flagged)+' / '+num(s.test_images-s.correct))+line('Errors above threshold',num(r.accepted-r.correct_accepted))+line('Accuracy above threshold',r.accepted?fmt(r.correct_accepted/r.accepted):'No photos');
$('comparison').textContent='Single head '+fmt(b.acc)+' vs. selected strategy '+fmt(m.top1)+' on the same test photos. Paired 95% interval for the change in accuracy runs from '+(b.change_ci95[0]*100).toFixed(2)+' to '+(b.change_ci95[1]*100).toFixed(2)+' percentage points. '+(b.change_ci95[0]<=0 && b.change_ci95[1]>=0?'This interval includes zero.':'')+' This archive has been evaluated previously.';
$('quality').innerHTML=line('Images retained across all splits',num(s.counts.keep))+line('Exact copies excluded',num(s.counts['exact copy']||0))+line('Likely repeat photos excluded',num(s.counts['near copy']||0))+line('Images set aside for conflicting labels',num(s.counts['label conflict']||0));
$('note').textContent='Intervals use a within-breed bootstrap with the trained model held fixed. Breed-level percentages can shift substantially with one mistake. Precision is the share of predictions for a breed that were correct. Recall is the share of that breed’s photos identified correctly.';
function pick(idx){
document.querySelectorAll('tr[data-id]').forEach(el=>{const yes=+el.dataset.id===idx;el.classList.toggle('active',yes);el.querySelector('button').setAttribute('aria-pressed',yes)});
let item=d.breeds[idx], name=item.breed, n=Number(item.support), good=Math.round(item.recall*n);
let counts=d.counts.find(x=>x.breed===name);
let html='<div class="eyebrow">BREED DETAIL</div><h2>'+printName(name)+'</h2><p>'+good+' of '+n+' correct · '+counts.train+' training photos</p>';
for(let [label,key] of [['Precision','precision'],['Recall','recall'],['F1','f1'],['Top-'+m.k+' accuracy','top_k']]){
let value=+item[key];html+=line(label,fmt(value,1))+'<div class="track"><div class="fill" style="width:'+(value*100)+'%"></div></div>'}
for(let [label,key,other] of [['Mistaken for','actual','predicted'],['Incorrectly assigned this label','predicted','actual']]){
let xs=d.pairs.filter(p=>p[key]===name);html+='<hr><h3>'+label+'</h3>';
html+=xs.length?xs.map(p=>line(printName(p[other]),num(p.mistakes),'mistake')).join(''):'<p>No errors in this direction.</p>'}
$('detail').innerHTML=html;
}
function draw(){
let key=$('order').value, query=$('filter').value.toLowerCase().replace(/[-_ ]/g,'');
let ids=d.breeds.map((_,i)=>i).filter(i=>d.breeds[i].breed.toLowerCase().replace(/[-_ ]/g,'').includes(query));
ids.sort((i,j)=>{let a=d.breeds[i],b=d.breeds[j];return (key==='breed'?0:key==='high'?b.f1-a.f1:a[key]-b[key])||a.breed.localeCompare(b.breed)});
$('body').innerHTML=ids.map(i=>{const b=d.breeds[i];return '<tr data-id="'+i+'"><td><button>'+printName(b.breed)+'</button></td><td class="f1">'+fmt(b.f1,1)+'</td><td>'+fmt(b.precision,1)+'</td><td>'+fmt(b.recall,1)+'</td><td>'+fmt(b.top_k,1)+'</td><td>'+num(b.support)+'</td></tr>'}).join('');
$('scroller').scrollTop=0;$('foot').textContent=ids.length+' of '+s.classes+' breeds  ·  '+$('order').selectedOptions[0].text;
if(ids.length) pick(ids[0]);else $('detail').textContent='No matching breeds. Try another name.';
}
$('body').addEventListener('click',e=>{let row=e.target.closest('tr');if(row)pick(+row.dataset.id)});
$('filter').addEventListener('input',draw);$('order').addEventListener('change',draw);draw();
</script></body></html>"""
payload = json.dumps(data, ensure_ascii=True, allow_nan=False).replace('<', r'\u003c')
(folder / 'report.html').write_text(template.replace('__REPORT_DATA__', payload), encoding='utf-8')
