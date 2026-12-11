"""Freeze an additional expression holdout before the third training round.

The scenario generator is still correlated with earlier synthetic dialogues.
No result from this new panel selects training data or checkpoints.
"""
import asyncio,copy,hashlib,json,random
from pathlib import Path
from unittest.mock import patch
from .progressive_data import plan_episode,collect,REASONS
from .data import write,canonical

ROOT=Path('runs/semantic_v3_20261211')
INITIAL=[
    '我这边要走请假申请，麻烦现在帮我填写','我想把请假申请办一下，可以协助我吗',
    '能替我建一张请假单吗？我接着补充信息','麻烦你处理一下我的休假申请，我分几次说',
    '想请几天假，先从申请资料填起吧','方便帮我开一个请假草稿吗',
    '我有请假的安排，咱们现在把申请填好','请给我建个请假申请，我会补上所需内容',
    '帮忙办理我的请假，缺什么你问我','我需要一份请假单，现在开始填写好吗',
    '我希望申请休假，请带着我把单子填完','先替我起草本人的请假申请吧']


async def main_async():
    data=ROOT/'data';data.mkdir(parents=True,exist_ok=True)
    if (data/'expression_holdout.jsonl').exists():raise FileExistsError('PRESERVE_EXPRESSION_HOLDOUT')
    bank=copy.deepcopy(REASONS);bank['test']=['参加家庭事务协调','办理旧房资料交割','陪家属领取复查报告','参加亲属毕业典礼','安排家中门窗检修','办理个人资格登记']
    episodes=[];states=[]
    with patch('model.distillation.semantics.progressive_data.REASONS',bank):
        for n in range(160):
            e=plan_episode('test',n+800);e['id']=f'dialogue3_expression_test_{n:04d}'
            e['source']='new_fictional_expression_holdout_frozen_before_third_training'
            e['turns'][0]['message']=INITIAL[n%len(INITIAL)]
            rng=random.Random(2026121150+n)
            for turn in e['turns'][1:]:
                slots=(turn['gold']['tasks'] or [{}])[0].get('slots',{});family=turn['family']
                if family.startswith('progressive_type'):
                    typ=slots['leave_type'];turn['message']=rng.choice([f'假别填{typ}',f'选择的假期类别是{typ}',f'就用{typ}这个类别',f'我这回申请的是{typ}'])
                elif family.startswith('progressive_dates'):
                    a,b=slots['start_date'],slots['end_date'];turn['message']=rng.choice([f'我打算从{a}一直休到{b}',f'请把时间填成{a}至{b}',f'起日{a}，止日{b}'])
                elif family.startswith('progressive_reason'):
                    reason=slots['reason'];turn['message']=rng.choice([reason,f'原因是{reason}',f'事由：{reason}'])
                elif family=='side_query_during_collection':turn['message']='先存一下上面填写的内容，我想看自己的请假记录'
                elif family=='revise_type_prepared':turn['message']=f"草稿的类型请换为{slots['leave_type']}，剩下不动"
                elif family=='revise_reason_prepared':turn['message']=f"原因调整为{slots['reason']}，假别和日期都维持原值"
            episodes.append(e);states.extend(await collect(e,split='new_expression_test'))
    unique=list({canonical(r['context']):r for r in states}.values())
    write(data/'expression_holdout.jsonl',episodes);write(data/'expression_states.jsonl',unique)
    manifest={'scope':'New expressions and fictional scenario groups; same synthetic generator family, not real-user generalization.',
              'episodes':len(episodes),'turns':len(states),'unique_contexts':len(unique),'unique_utterances':len({r['context']['message'] for r in states}),
              'policy':'Frozen before third training; no scores used for model selection.',
              'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [data/'expression_holdout.jsonl',data/'expression_states.jsonl']}}
    (data/'expression_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False),flush=True)


if __name__=='__main__':asyncio.run(main_async())
