"""Generate an offline comparison from aggregate metrics and one synthetic bundle."""
import argparse
import json
from pathlib import Path

from model.trainer.evidence_panel import cases, context


def render(report):
    sample = [dict(question=t["question"], docs=[d["segments"][0] for d in t["documents"]],
                   answer=context(t)[1]["answer"], state=context(t)[1]["status"])
              for t in cases("transfer", 0)]
    data = json.dumps(dict(sample=sample, arms=report["arms"], delta=report["contrasts"],
                           wording=report.get("posthoc_wording_kd")),
                      ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return HTML.replace("___DATA___", data)


HTML = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TrainPilot · 证据判断实验</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f6;color:#122e41;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1110px;padding:32px 22px;margin:auto}
header,.flex{display:flex;gap:14px;flex-wrap:wrap;align-items:center;justify-content:space-between}
h1,h2,p{margin:0}h1{font-size:clamp(24px,3vw,34px);letter-spacing:-.6px}h2{font-size:18px}
p,footer{color:#516675;font-size:13px;margin:6px 0}.brand{font-size:12px;font-weight:700;color:#006454;letter-spacing:1px}
section{background:white;border:1px solid #dbe5eb;border-radius:14px;padding:20px;margin:18px 0}
button{font:inherit;font-size:14px;border:1px solid #cadae0;background:white;border-radius:6px;color:#2a4759;padding:5px 10px;cursor:pointer}
button[aria-pressed=true]{background:#153c51;border-color:#153c51;color:white}button:focus-visible{outline:3px solid #cc8a23}
nav{display:flex;gap:6px;flex-wrap:wrap}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0}
article{background:#f4f7f9;padding:14px 16px;border-radius:9px;border-top:3px solid var(--col)}
strong{display:block;font-size:32px;line-height:1.45}small{font-size:14px;font-weight:400;color:#566e7e}
.track{height:6px;background:#dce6eb;border-radius:10px;overflow:hidden;margin:6px 0}i{background:var(--col);display:block;height:100%}
.split{display:grid;grid-template-columns:1.15fr 1fr;gap:25px}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}
td,th{text-align:right;padding:7px 6px;border-bottom:1px solid #e6edf1}th{font-size:13px;color:#4c6778}
th:first-child,td:first-child{text-align:left}.scroll{overflow-x:auto;min-width:0}
.up{color:#006650;background:#e2f5ef}.down{color:#963c1a;background:#fff0e8}.aside{background:#edf5f4;padding:13px 16px;border-radius:8px;margin-top:16px}
#question{font-weight:600;margin:12px 0}#docs{display:grid;grid-template-columns:1fr 1fr;gap:10px}
#docs div{padding:10px 14px;border-left:3px solid #839fb2;background:#f3f6f9}
#target{color:#006451;overflow-wrap:anywhere}.note{font-size:14px;line-height:1.8}
@media(max-width:890px){.split{grid-template-columns:1fr;gap:12px}.grid{grid-template-columns:repeat(2,1fr)}}
@media(max-width:560px){main{padding:18px 10px}section{padding:14px 12px}article{padding:10px}strong{font-size:26px}.grid{gap:8px}button{font-size:13px;padding:4px 7px}#docs{grid-template-columns:1fr}td,th{font-size:12px;padding:6px 4px}}
</style><main>
<header><div><div class="brand">TRAINPILOT　/　POST-TRAINING</div>
<h1>给模型相同的问题，换一份证据</h1></div><div><b>Qwen3-1.7B · LoRA</b><p>500 条新样本　/　100 步　/　种子 42</p></div></header>
<section>
<div class="flex"><h2>证据判断与自主检索</h2><nav id="tabs" aria-label="评测集"></nav></div>
<div id="view" aria-live="polite"></div>
</section>
<section><div class="flex"><h2>看一组配对题</h2><nav id="variants" aria-label="证据类型"></nav></div>
<div id="question"></div><div id="docs"></div>
<div class="aside"><b id="state"></b><div id="target"></div></div><p>示例为合成资料和程序生成的标准答案。切换证据类型可以查看同一问题应如何作答。</p></section>
<section id="wording" hidden><h2>只改问法，判断是否一致？</h2>
<p>追加诊断仅使用蒸馏组。对每道迁移题分别提出下面两个问题，文档、年份和所问字段保持相同。</p>
<div class="scroll" id="swap"></div><div id="flips" class="aside note"></div></section>
<section><h2>原有能力是否保留</h2><div class="scroll" id="retention"></div>
<p>旧工具题与新面板使用不同的问题和验收口径。旧业务为开发集，新增和丢失均相对 V4 逐题核对。</p></section>
<footer>固定正文组预先完成一次搜索、两次读取。自主检索组取迁移集前 12 个问题的五种版本，从空白状态开始。每个问题的五种版本相关，差值区间按整组重采样 5,000 次，仅反映本面板的抽样变化。单个训练种子无法衡量跨种子稳定性。</footer>
</main>
<script type="application/json" id="data">___DATA___</script>
<script>
const {arms,delta,sample,wording}=JSON.parse(document.querySelector('#data').textContent)
const modes=['v4','sft','replay','kd'], labels=['原始 V4','仅 SFT','SFT＋回放','回放＋KL']
const panels={fixed:'全部正文',test:'新问法',transfer:'新主题与格式',free_fixed_subset:'60 题给定正文',free:'60 题自主检索'}
const kinds={sufficient:'证据充分',absent:'缺少字段',conflict:'同日冲突',wrong_year:'年份不符',mixed_year:'年份混排'}
const colors=['#758fa3','#316aad','#9961bc','#00836c']
const get=id=>document.getElementById(id)
function tabs(id,items,callback){
 const btns=Object.entries(items).map(([key,label])=>{
   let b=document.createElement('button');b.textContent=label;b.dataset.key=key
   b.onclick=()=>{btns.forEach(x=>x.setAttribute('aria-pressed',String(x===b)));callback(key)}
   get(id).append(b);return b})
 btns[0].click()
}
function table(items){
 return '<table><thead><tr><th>指标</th><th>V4</th><th>SFT</th><th>回放</th><th>回放＋KL</th></tr></thead><tbody>'+
 items.map(([name,fn,sign])=>{let values=modes.map(fn);return '<tr><td>'+name+'</td>'+values.map(v=>{
 let c=sign && (v-values[0])*sign;return '<td class="'+(c>0?'up':c<0?'down':'')+'">'+v+'</td>'}).join('')+'</tr>'}).join('')+'</tbody></table>'
}
tabs('tabs',panels,k=>{
 let a=m=>arms[m][k]
 let cards=modes.map((m,i)=>{let r=a(m),p=r.passed/r.total*100
 return '<article style="--col:'+colors[i]+'"><b>'+labels[i]+'</b><strong>'+r.passed+'<small> / '+r.total+'</small></strong><div class="track"><i style="width:'+p+'%"></i></div><small>通过率 '+p.toFixed(1)+'%</small></article>'}).join('')
 let families=table(Object.keys(kinds).map(v=>[kinds[v]+' / '+a('v4').total/5,m=>a(m).by_variant[v],1]))
 let diag=table([['状态正确',m=>a(m).status_ok,1],['引用匹配',m=>a(m).refs_ok,1],['缺证或冲突却作答',m=>a(m).false_answer,-1],['有依据却报缺证',m=>a(m).false_refusal,-1],['每组五题全对',m=>a(m).all_five,1]])
 let d=delta.kd_minus_replay[k]
 let note=d?'相同回放数据下，加入全词表 KL 后，新增通过 '+d.gained+' 题，丢失 '+d.lost+' 题。通过率变化 '+d.delta_pp+' 个百分点，95% 重采样区间为 ['+d.bootstrap95_pp.join(', ')+']。':'这 60 题与自主检索组逐题相同，唯一改变的是检索步骤由程序预先完成。'
 get('view').innerHTML='<div class="grid">'+cards+'</div><div class="split"><div class="scroll">'+families+'</div><div class="scroll">'+diag+'</div></div><div class="aside note">'+note+'</div><p>绿色表示比 V4 改善，橙色表示退化。状态和引用分别计数。错误作答与拒答仅统计符合顶层格式的回答。</p>'
})
tabs('variants',kinds,k=>{
 let x=sample[Object.keys(kinds).indexOf(k)]
 get('question').textContent=x.question
 get('docs').replaceChildren(...x.docs.map((t,i)=>{let el=document.createElement('div');el.textContent='细则'+['甲','乙'][i]+'　'+t;return el}))
 get('state').textContent={answerable:'可直接作答',not_in_corpus:'当前资料不足',needs_clarification:'需澄清适用版本'}[x.state]
 get('target').textContent=x.answer
})
get('retention').innerHTML=table([['工具通过 / 120',m=>arms[m].tools.passed,1],['工具调用次数',m=>arms[m].tools.calls],['旧业务通过 / 70',m=>arms[m].old.passed,1],['旧业务新增',m=>m==='v4'?0:delta[m+'_minus_v4'].old.gained,1],['旧业务丢失',m=>m==='v4'?0:delta[m+'_minus_v4'].old.lost,-1]])
if(wording){
 const templates=['只认某年度，该填什么数？','核对一下，只要该年原文。']
 get('wording').hidden=false
 get('swap').innerHTML='<table><thead><tr><th>问法简写</th><th>直接作答</th><th>缺证</th><th>澄清</th><th>无效</th></tr></thead><tbody>'+
 wording.decisions_by_template.map((x,i)=>'<tr><td>'+templates[i]+'</td>'+['answerable','not_in_corpus','needs_clarification','invalid'].map(k=>'<td>'+(x[k]||0)+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
 const c=wording.repeat_control
 get('flips').textContent='两次都输出有效状态时，更换问法后有 '+wording.flips+'/'+wording.valid_pairs+' 对改变判断。原问法重跑有 '+c.flips+'/'+c.valid_pairs+' 对改变判断。两种问法对输出形式的要求略有差异，结果只适用于本次对照。'
}
</script></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.suffix != ".html":
        p.error("Expected an HTML output file")
    a.output.write_text(render(json.loads(a.report.read_text(encoding="utf8"))), encoding="utf8", newline="\n")
