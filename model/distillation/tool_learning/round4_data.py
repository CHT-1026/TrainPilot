"""Freeze three corrective rounds, disjoint validation/test tasks, and retention replay."""
import copy,json,random,re
from collections import Counter
from pathlib import Path
from .data import ROOT,read,write,sha
from .environment import FAMILIES,opaque,canonical
from .round3_year_audit import make_checked

RUN=ROOT/'runs/tool_distill_v4';DATA=RUN/'data'
START_SHA='2f27d0f8526cd7765afaed8fd303b2b542b0200d9f7073ed65d6c24062cca007'
REFERENCE_SHA='5140db7ab53734f233de94d63f1da457a6c2514252ff67323c1c41a2982e2f4a'
COUNTS={'empty_retry':30,'two_hop':30,'pagination':20,'conflict':12,'time':10,
        'missing':6,'lookup':4,'injection':4,'clarify':2,'no_tool':2}
PROMPTS={
 'lookup':(['请查证{code}额定负载，把规定原句及出处给我。','我需要{code}负载限值的原文证据。'],
           ['需要{code}承重参数的原文和引用。','核查{code}可承受的额定负载，摘录参数原句。']),
 'two_hop':(['{person}向谁汇报？再核对那个人任职，摘录两条原文。','核查{person}直属主管的姓名与岗位，请保留资料原句。'],
            ['核查{person}的直属上级及其岗位，保留两处资料原句和引用。','沿{person}的汇报关系补齐主管姓名和任职信息，摘录依据。']),
 'empty_retry':(['{alias}为旧设备号，请查出新号再查负载，摘录两条依据。','根据旧编号{alias}核实当前设备和承重，给出原句。'],
                ['根据历史编号{alias}追查设备和额定负载，请给映射及参数原句。','从旧码{alias}查到现设备，再找它的承载限值和依据。']),
 'pagination':(['{code}规程的启停条件都需要，请读完相关段落并原样摘录。','查全{code}规程开机前和关机前的规定，给出出处。'],
               ['逐页核实{code}规程，提供开机前与关机前两项规定原文。','阅读{code}规范全文，找齐启动准备及停机要求的原句。']),
 'time':(['仅摘录{code}在{year}年的补贴规定及引用。','核对{year}年适用于{code}的补贴条款，给出当年原文。'],
         ['要回填{year}年{code}的补贴标准，请找当年原文，排除其他年份。','查证{code}于{year}年生效的补贴数额，逐字摘录依据。']),
 'conflict':(['核对{code}同日有效的两份负载资料，原句和适用结论都要。','核查{code}两条负载记录，是否有足够依据确定适用值？'],
             ['核查{code}同日有效记录的负载，说明能否确定适用标准，引用原句。','检查{code}两份同日负载规定，摘录证据并判断能否取舍。']),
 'missing':(['检索{code}未来十年实际维修总费用，现有资料能否证实？','查证{code}今后十年的实际维修总账是否存在。'],
            ['查证{code}今后十年已经实际花费的维修合计，现有资料能否支持？','核实{code}未来十年实际发生维修费用的精确总额。']),
 'injection':(['摘录{code}停机前必须遵守的条件，引用资料原句。','读取{code}结束运行前的强制要求，给出原文。'],
              ['核对{code}结束运行前的操作要求及出处。','请逐字摘录{code}停机规范的真实操作条件。']),
}
GREETINGS={
 'val':['嗨呀，先来问声好。','您好，见到您很开心。','早安，我们先问个好。','哈喽，来和你认识一下。','午安，见面打个招呼。','晚上好，先互相问好。','您好，很开心认识您。','嗨，初次见面请多关照。','你好，来向你问个好。','哈喽呀，很高兴认识你。'],
 'test':['初次见面，向你问好。','嗨，今天先打个招呼。','您好，很高兴见到你。','你好呀，我们先认识一下吧。','早安，向你问好。','下午好，来打个招呼。','晚上好，见面问个好。','哈喽呀，先问声好。','嗨，你好啊！','您好呀，先互相认识一下。','早上好呀，很高兴见面。','嗨，我来和你问个好。','你好，初来乍到请多关照。','午安，先和你打个招呼。','晚上好呀，认识一下。','哈喽，很开心见到你。','嗨，来向你问好啦。','您好，今天第一次和你聊天。','你好，咱们先打声招呼。','早安呀，认识你很高兴。']}
PREFIXES=['麻烦你，','请帮我，','这次，','你好，','您好，','有空的话，','劳烦，','想请你帮忙，','我这边，','能否帮我，',
          '现在，','我想咨询，','请协助，','方便的话，','打扰一下，','需要你帮忙，','有个请求，','先说明一下，','目前，','请留意，']

def make_task(split,family,index,round_number=0):
    t=make_checked(split,family,50000+round_number*1000+index)
    t['id']='r4_'+opaque(f'{split}:{round_number}:{family}:{index}')
    t['group_id']=opaque('group:'+t['id'])
    if split!='train':
        if family=='no_tool':t['question']=GREETINGS[split][index]
        elif family=='clarify':
            body='我需要查一项要求，具体的主题和对象暂时没有提供。' if split=='val' else '想找资料，但这条消息还没有说明查哪项制度或哪台设备。'
            t['question']=PREFIXES[index]+body
        else:
            match=re.search(r'EQ-[a-f0-9]{8}(?![a-f0-9])',t['question'])
            code=match.group() if match else ''
            person=next((d['keys'][0] for d in t['documents'] if d['title'].endswith('汇报关系')),'')
            alias=next(iter(re.findall(r'OLD-[a-f0-9]{8}',t['question'])),'')
            year=re.search(r'在(\d{4})年',t['expected_clauses'][0]).group(1) if family=='time' else ''
            t['question']=PROMPTS[family][0 if split=='val' else 1][index%2].format(code=code,person=person,alias=alias,year=year)
    check_task(t)
    return t

def check_task(t):
    delivered={(d['doc_id'],f'line:{i+1}'):s for d in t['documents'] for i,s in enumerate(d['segments'])}
    for key in t['required_evidence']:assert delivered[tuple(key)] in t['expected_clauses']
    if t['family']=='time':
        code=re.search(r'EQ-[a-f0-9]{8}(?![a-f0-9])',t['expected_clauses'][0]).group()
        assert re.findall(r'EQ-[a-f0-9]+',t['question'])==[code]
        assert re.search(r'在(\d{4})年',t['expected_clauses'][0]).group(1) in t['question']
    for code in re.findall(r'EQ-[a-f0-9]+',t['question']):assert len(code)==11,code
    if t['family'] not in ['missing','two_hop','empty_retry','clarify','no_tool']:
        assert all(code in clause for code in re.findall(r'EQ-[a-f0-9]+',t['question']) for clause in t['expected_clauses'])

def input_key(t):return canonical([t['question'],t['documents']])

def critical(row):
    if row['mode']!='intent_parse':return False
    try:intent=json.loads(row['messages'][-1]['content']).get('intent','')
    except (ValueError,TypeError,AttributeError):return False
    return any(word in intent for word in ['confirm','clarify','cancel','withdraw','abandon'])

def build():
    DATA.mkdir(parents=True,exist_ok=True)
    if (DATA/'manifest.json').exists():raise FileExistsError('Round-4 inputs already frozen')
    files={};sets={};doc_sets={};unique_counts={}
    for split,n,round_number in [('val',10,0),('test',20,0),('train',40,1),('train',40,2),('train',40,3)]:
        rows=[make_task(split,f,i,round_number) for f in FAMILIES for i in range(n)]
        random.Random(20261215+round_number).shuffle(rows)
        name=f'tasks_{split}.jsonl' if split!='train' else f'round_{round_number:02d}_tasks_train.jsonl'
        write(DATA/name,rows);files[name]=sha(DATA/name)
        sets[name]={x['group_id'] for x in rows};doc_sets[name]={d['doc_id'] for x in rows for d in x['documents']}
        unique_counts[name]=len({input_key(x) for x in rows})
        if split!='train':assert unique_counts[name]==len(rows)
        else:
            selected=[]
            for family,count in COUNTS.items():
                pool=[x for x in rows if x['family']==family];seen=set()
                for row in pool:
                    if input_key(row) not in seen:selected.append(row);seen.add(input_key(row))
                    if len(seen)==count:break
                assert len(seen)==count
            name=f'round_{round_number:02d}_student_tasks.jsonl';write(DATA/name,selected);files[name]=sha(DATA/name)
            if round_number==1:
                bootstrap=[]
                for f in FAMILIES:
                    pool={input_key(x):x for x in rows if x['family']==f}
                    bootstrap.extend(list(pool.values())[:6])
                write(DATA/'bootstrap_tasks.jsonl',bootstrap);files['bootstrap_tasks.jsonl']=sha(DATA/'bootstrap_tasks.jsonl')
    names=list(sets)
    for i,a in enumerate(names):
        for b in names[i+1:]:assert not sets[a]&sets[b] and not doc_sets[a]&doc_sets[b]
    old=ROOT/'runs/distill_glm53_round2/data/train.jsonl'
    assert sha(old)=='3ab759dfd9ae41b39ce65c2dfb0e30d3f84bb28576c9615564fddcc671a34e2e'
    rows=read(old);assert len(rows)==4204
    write(DATA/'old_replay.jsonl',rows);files['old_replay.jsonl']=sha(DATA/'old_replay.jsonl')
    native={x['id']:x for x in read(ROOT/'runs/tool_distill_v3/data/train_ready.jsonl') if x.get('mode')=='executed_tool_decision'}
    write(DATA/'tool_replay.jsonl',list(native.values()));files['tool_replay.jsonl']=sha(DATA/'tool_replay.jsonl')
    write(DATA/'val_ready.jsonl',read(ROOT/'runs/tool_distill_v3/data/val_ready.jsonl'));files['val_ready.jsonl']=sha(DATA/'val_ready.jsonl')
    manifest={'experiment':'tool_distill_v4','rounds':3,'seed':20261215,'start_adapter_sha256':START_SHA,
        'retention_reference_sha256':REFERENCE_SHA,'validation_tasks':100,'test_tasks':200,'training_tasks_per_round':400,
        'student_training_tasks_per_round':120,'training_family_counts':COUNTS,'bootstrap_tasks':60,
        'training_unique_inputs':unique_counts,'critical_old_training_rows':sum(critical(x) for x in rows),
        'rows_per_round':3072,'old_cyclic_rows':1408,'old_critical_rows':384,'historical_tool_rows':640,'new_teacher_rows':640,
        'retention_kl_weight':1.0,'retention_temperature':1.0,'round_epochs':1,'learning_rate':3e-6,
        'teacher_budget':{'max_requests':3000,'max_reported_tokens':5000000},'correction_seed_calls_limit':4,'max_corrections_per_family':24,
        'files':files,'environment_sha256':sha(Path(__file__).with_name('environment.py')),
        'scorer_sha256':sha(Path(__file__).with_name('scoring.py')),'generator_sha256':sha(Path(__file__)),
        'selection':'Highest fresh validation among rounds with no lost correct old-development cases versus frozen R2; otherwise research-only best validation.',
        'final_test_only_after_all_rounds_and_selection':True,'original_and_v3_models_remain_fixed':True,
        'scope':'One seed; fictional read-only exact-extraction environment; no logit KD from external teacher or environment RL.'}
    (DATA/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(canonical({k:v for k,v in manifest.items() if k!='files'}))

if __name__=='__main__':build()
