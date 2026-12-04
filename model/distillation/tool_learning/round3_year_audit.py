"""Post-hoc task-quality audit. Keep the original v3 generator and scores immutable."""
import argparse,copy,json,re
from collections import Counter,defaultdict
from pathlib import Path
from .round3_data import DATA,RUN,make
from .data import read,write,sha

def repair_time_identifier(task):
    result=copy.deepcopy(task)
    if task['family']!='time':return result
    # Read the identifier from the fact; the old test seed concatenates code and 2024.
    code=re.search(r'EQ-[a-f0-9]{8}(?![a-f0-9])',task['expected_clauses'][0]).group()
    codes=set(re.findall(r'EQ-[a-f0-9]+',task['question']))
    assert codes in [{code},{code+'2024'}],codes
    if codes=={code+'2024'}:
        result['question']=result['question'].replace(code+'2024',code)
        for document in result['documents']:
            document['keys']=[code if key==code+'2024' else key for key in document['keys']]
    assert set(re.findall(r'EQ-[a-f0-9]+',result['question']))=={code}
    return result

def make_checked(split,family,index):
    """Use for subsequent task rounds; frozen round3_data remains reproducible."""
    return repair_time_identifier(make(split,family,index))

def build():
    path=DATA/'year_identifier_audit.json'
    if path.exists():raise FileExistsError('Audit inputs already frozen')
    affected={};corrected=None;changed=None
    for split in ['train','val','test']:
        rows=read(DATA/f'tasks_{split}.jsonl');fixed=[repair_time_identifier(x) for x in rows]
        ids=[x['id'] for x,y in zip(rows,fixed) if x!=y];affected[split]=ids
        if split=='test':
            corrected=fixed;changed=[y for x,y in zip(rows,fixed) if x!=y]
            for x,y in zip(rows,fixed):
                assert x['expected_clauses']==y['expected_clauses'] and x['required_evidence']==y['required_evidence']
    assert not affected['train'] and not affected['val'] and len(changed)==20
    write(DATA/'tasks_test_year_corrected.jsonl',corrected)
    write(DATA/'tasks_test_year_subset.jsonl',changed)
    manifest={'defect':'Greedy hex identifier extraction absorbed adjacent 2024 from legacy test seed question.',
        'affected_ids':affected,'training_tasks_affected':0,'validation_tasks_affected':0,'test_tasks_corrected':20,
        'original_test_sha256':sha(DATA/'tasks_test.jsonl'),
        'corrected_test_sha256':sha(DATA/'tasks_test_year_corrected.jsonl'),
        'retested_subset_sha256':sha(DATA/'tasks_test_year_subset.jsonl'),
        'scorer_unchanged':True,'expected_facts_and_evidence_unchanged':True,'selection_unchanged':True,
        'posthoc_audit_not_a_new_holdout':True,'additional_training':False,
        'legacy_120_time_questions_also_have_adjacent_year_ambiguity':True}
    path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');print(json.dumps(manifest))

def report():
    folder=RUN/'evaluation';audit=json.loads((DATA/'year_identifier_audit.json').read_text())
    fixed_ids={r['id'] for r in read(DATA/'tasks_test_year_subset.jsonl')};summary={}
    for name in ['baseline','candidate']:
        original=json.loads((folder/f'{name}_test.json').read_text())
        partial=json.loads((folder/f'{name}_year_audit.json').read_text())
        for field in ['adapter_sha256','decode','context_limit','max_new_tokens','scoring_version']:
            assert original[field]==partial[field],field
        assert partial['task_file_sha256']==audit['retested_subset_sha256']
        replacements={r['id']:r for r in partial['records']};assert replacements.keys()==fixed_ids
        records=[replacements.get(r['id'],r) for r in original['records']]
        groups=defaultdict(lambda:{'passed':0,'total':0,'actual_calls':0})
        for r in records:
            g=groups[r['family']];g['passed']+=int(r['passed']);g['total']+=1;g['actual_calls']+=len(r['calls'])
        combined={k:v for k,v in original.items() if k not in ['records','seconds']}
        combined.update(passed=sum(r['passed'] for r in records),by_family=dict(groups),
            actual_calls=sum(len(r['calls']) for r in records),tasks_with_actual_calls=sum(bool(r['calls']) for r in records),
            statuses=dict(Counter(r['status'] for r in records)),strict_passed=sum(r['validation'].get('strict_passed',False) for r in records),
            task_file_sha256=audit['corrected_test_sha256'],records=records,
            scope='Post-hoc data-quality diagnostic: unchanged 180 cached tasks plus 20 corrected-year retests; not a new holdout.',
            corrected_year_tasks=20,cached_unchanged_tasks=180,posthoc_data_quality_audit=True)
        (folder/f'{name}_corrected200.json').write_text(json.dumps(combined,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        summary[name]={k:v for k,v in combined.items() if k!='records'}
    before={r['id']:r for r in json.loads((folder/'baseline_corrected200.json').read_text())['records']}
    after={r['id']:r for r in json.loads((folder/'candidate_corrected200.json').read_text())['records']}
    result={'audit':audit,'corrected_comparison':summary,'paired':{
        'gained':[i for i in before if not before[i]['passed'] and after[i]['passed']],
        'lost':[i for i in before if before[i]['passed'] and not after[i]['passed']]},
        'original_results_preserved':True,'used_to_select_or_train':False}
    (folder/'year_audit_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:{x:y for x,y in v.items() if x in ['passed','total','by_family']} for k,v in summary.items()}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['build','report']);a=p.parse_args()
    globals()[a.command]()
