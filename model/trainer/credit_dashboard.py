"""Render a self-contained comparison from the public metrics. No raw rollouts required."""
import argparse
import json
from pathlib import Path


def compact(report):
    result = {}
    for seed, shared in report["common_cost"].items():
        rows = {}
        names = (("v4", "step", "cap_last", "skip_failed", "teacher") if "teacher" in report["arms"]
                 else ("v4", "binary", "trajectory", "step"))
        for name in names:
            trial = report["baseline"] if name == "v4" else report["arms"][name][seed]
            t, old = trial["tools"], trial["old"]
            matched = shared["totals"][name]
            row = dict(passed=t["passed"], total=t["total"], baseline=old["passed"], old_n=old["total"],
                       retrieve=t["retrieval_passed"], retrieve_n=t["retrieval_total"],
                       calls=t["calls"], repeats=t["repeats"], recover=t["recovered_after_miss"],
                       misses=t["needs_recovery"], complete=t["failed_despite_complete_evidence"],
                       incomplete=t["failed_without_complete_evidence"], tokens=t["input_tokens"]+t["tokens"],
                       shared_calls=matched["calls"], shared_n=shared["n"], families=t["by_family"])
            if name != "v4":
                info = trial["training"]
                pair = t["versus_v4"]
                row.update(gain=pair["gained"], lost=pair["lost"], shared_misses=pair["common_misses"])
                if name == "teacher":
                    row.update({k: info[k] for k in ("accepted", "planned", "decisions", "api_attempts", "action_tokens")})
                else:
                    row.update(flat=info["flat"], groups=info["groups"], gap=info["abs_logp_gap"],
                               clip=info["clip_fraction"], action_tokens=info["action_tokens"])
            rows[name] = row
        result[seed] = rows
    return result


HTML = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TrainPilot · 工具策略对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f7;color:#162b41;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1150px;margin:auto;padding:36px 28px}header,section{margin-bottom:20px}
header,.spread{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
small,footer,p{font-size:13px;color:#526477;margin:6px 0}b{font-weight:650}
.brand{display:flex;align-items:center;gap:8px;font-weight:700;font-size:13px;letter-spacing:1px}
.logo{background:#113751;color:white;padding:2px 8px;border-radius:5px}h1{margin:12px 0 0;font-size:clamp(24px,3vw,34px);font-weight:720}
.buttons{display:flex;align-items:center;gap:5px}button{border:1px solid #cbd4dd;color:#243f57;background:white;cursor:pointer;font:inherit;border-radius:7px;padding:6px 14px}
button[aria-pressed=true]{background:#173e5c;color:white;border-color:#173e5c}button:focus-visible{outline:3px solid #d39624;outline-offset:3px}
.grid{display:grid;grid-template-columns:repeat(var(--count),1fr);gap:12px}
.card,article{background:white;border:1px solid #dce2e8;border-radius:12px;padding:18px 20px;min-width:0}
.card{border-top:4px solid var(--c)}.card h2{font-size:16px;margin:0}
.large{font-size:36px;font-weight:710;letter-spacing:-1px;line-height:1.4}
.large span{font-size:19px;color:#627185;font-weight:400;letter-spacing:0}
.track{height:6px;background:#eef1f4;border-radius:4px;overflow:hidden;margin:7px 0 12px}.track i{display:block;background:var(--c);height:100%}
.extra{border-top:1px solid #e1e6ec;margin-top:11px;padding-top:10px;font-size:13px;color:#41556c}
.gain{color:#006458}.loss{color:#a34121}h2{font-size:18px;margin:0 0 4px}
.layout{display:grid;grid-template-columns:1.22fr 1fr;gap:16px}
table{border-collapse:collapse;width:100%;font-size:14px;margin-top:12px}
th,td{padding:7px 5px;text-align:right;border-bottom:1px solid #e7ebef;white-space:nowrap}
th{font-size:12px;color:#4c6278;font-weight:600}th:first-child,td:first-child{text-align:left}
.up{color:#006056;background:#e6f5ee;font-weight:600}.down{color:#923c1a;background:#fff0e7;font-weight:600}
section article+article{margin-top:0}.scroll{overflow-x:auto}.sub{font-size:15px;margin-top:18px}
.show{display:inline-block;padding:1px 7px;border-radius:4px}
footer{padding:4px 0 14px}#note{font-size:13px;white-space:normal}
@media(max-width:935px){.layout{grid-template-columns:1fr}.grid{grid-template-columns:1fr 1fr}main{padding:22px 16px}}
@media(max-width:540px){.card{padding:12px 11px}article{padding:14px}.card h2{font-size:14px}.grid{gap:8px}.large{font-size:29px}.extra{font-size:12px}.spread{gap:6px}th,td{padding:7px 4px;font-size:12px}}
</style>
<main>
<header><div><div class="brand"><span class="logo">TP</span> TRAINPILOT　/　实验记录</div>
<h1>__TITLE__</h1><p>Qwen3-1.7B · 工具 V4 起点 · 40 个训练问题 · 每题采样 4 条轨迹</p></div>
<div class="buttons" role="group" aria-label="随机种子"><small>随机种子　</small>
<button data-seed="42">42</button><button data-seed="43">43</button></div></header>
<div aria-live="polite" id="view"></div>
<footer>口径说明　各方案的旧业务均使用同一开发集。检索题使用合成资料，问候和澄清沿用历史问法。切换种子后，V4 权重和评测题保持不变，各组共同答对的题目集合可能变化。运行记录仅含汇总数据。</footer>
</main>
<script id="metrics" type="application/json">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('metrics').textContent)
const failure=Boolean(data['42'].teacher)
const modes=Object.keys(data['42'])
const labels=failure?['V4 基线','原分步奖励','末步截断','整组跳过','截断后纠错']:['V4 基线','二值奖励','轨迹奖励','分步奖励']
const colors=['#8797aa','#9463bd','#316fb3','#008674','#ba6025']
const categories={lookup:'单次查询',two_hop:'两跳补证',empty_retry:'旧码查询',pagination:'正文分页',time:'年份选择',conflict:'资料冲突',missing:'缺证判断',clarify:'主动澄清',injection:'资料指令干扰',no_tool:'问候'}
const fmt=n=>n.toLocaleString('zh-CN')
function table(header,body){
 return '<div class="scroll"><table><thead><tr>'+header.map(s=>'<th scope="col">'+s+'</th>').join('')+'</tr></thead><tbody>'+body.join('')+'</tbody></table></div>'
}
function render(seed){
 document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.seed===seed)))
 const rows=modes.map(k=>data[seed][k]),base=rows[0]
 const cards=rows.map((r,i)=>'<div class="card" style="--c:'+colors[i]+'"><h2>'+labels[i]+'</h2>'+
 '<div class="large">'+r.passed+'<span> / '+r.total+'</span></div><div class="track"><i style="width:'+100*r.passed/r.total+'%"></i></div>'+
 (i?'<span class="gain">新增 '+r.gain+'</span>　<span class="loss">丢失 '+r.lost+'</span>':'<span>固定原始策略</span>')+
 '<div class="extra">需检索任务　'+r.retrieve+'/'+r.retrieve_n+'<br>旧业务回归　'+r.baseline+'/'+r.old_n+'</div></div>').join('')
 const breakdown=Object.keys(categories).map(k=>{
  let baseline=base.families[k]
  return '<tr><td>'+categories[k]+'</td>'+rows.map(r=>{
   let v=r.families[k],c=v.passed===baseline.passed?'':v.passed>baseline.passed?'up':'down'
   return '<td class="'+c+'">'+v.passed+'/'+v.total+'</td>'}).join('')+'</tr>'})
 const comparison=(label,fn)=>'<tr><td>'+label+'</td>'+rows.map(r=>'<td>'+fn(r)+'</td>').join('')+'</tr>'
 const cost=[comparison('全部工具请求',r=>r.calls),comparison('共同通过题请求',r=>r.shared_calls),
 comparison('重复请求',r=>r.repeats),comparison('总 token',r=>fmt(r.tokens)),comparison('空查后恢复',r=>r.recover+'/'+r.misses),
 comparison('证据齐仍失败',r=>r.complete),comparison('证据未齐失败',r=>r.incomplete)]
 const title=failure?['任务类型','V4','分步','截断','跳过','纠错']:['任务类型','V4','二值','轨迹','分步']
 const training=rows.slice(1,4).map((r,i)=>'<tr><td>'+labels[i+1]+'</td><td>'+r.flat+'/'+r.groups+'</td><td>'+fmt(r.action_tokens)+'</td><td>'+r.gap.toFixed(5)+'</td><td>'+(100*r.clip).toFixed(3)+'%</td></tr>')
 const s=rows[4]
 const note=failure?'<p>整组跳过会额外排除全部失败的组。纠错组在截断权重上追加监督微调，额外请求教师 '+s.api_attempts+' 次，验收通过 '+s.accepted+'/'+s.planned+' 组，共 '+s.decisions+' 个动作、'+fmt(s.action_tokens)+' 个监督 token。</p>':''
 document.getElementById('view').innerHTML='<section class="grid" style="--count:'+rows.length+'">'+cards+'</section>'+
 '<section class="layout"><article><div class="spread"><h2>各类任务通过数</h2><small>对比 V4　<span class="show up">提高</span> <span class="show down">下降</span></small></div>'+
 table(title,breakdown)+'</article><article><h2>调用成本与失败恢复</h2>'+
 table(['指标',...title.slice(1)],cost)+'<p id="note">各组共同通过 '+base.shared_n+' 道检索题。空查后恢复按实际触发的任务计数，分母随策略变化。最后两行仅含需要指定证据的任务。</p>'+
 '<h2 class="sub">相同任务上都触发空查时</h2>'+
 rows.slice(1).map((r,i)=>{const m=r.shared_misses;return '<p>'+labels[i+1]+' 恢复 '+m.candidate+'/'+m.total+'，对应 V4 恢复 '+m.baseline+'/'+m.total+'</p>'}).join('')+'</article></section>'+
 '<section><article><h2>训练信号与稳定性</h2>'+
 table(['训练方法','同分组','有效动作 token','平均绝对 logp 偏差','比率越界占比'],training)+
 '<p>同分组不更新。比率越界占比统计重算概率除以采样概率超出 [0.8, 1.2] 的动作 token。</p>'+note+'</article></section>'
}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>render(b.dataset.seed))
render('42')
</script></html>"""


def render(report):
    data = json.dumps(compact(report), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    title = "四条轨迹都失败时，如何继续学习？" if "teacher" in report["arms"] else "多轮工具调用的奖励对照"
    return HTML.replace("__TITLE__", title).replace("__DATA__", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.suffix.lower() != ".html":
        p.error("Expected an .html destination")
    args.output.write_text(render(json.loads(args.source.read_text(encoding="utf8"))), encoding="utf8", newline="\n")
