"""Paired opaque-identifier holdouts; no new tasks or teacher calls are implied."""
import hashlib
import json
from pathlib import Path
import re
from model.distillation.output_data import canonical,digest,read_rows,write_rows
from model.distillation.round2_data import DATA,validate

PATTERN=re.compile(r'leave_r2_(?:train|val|test)_[a-z_]+_\d+_\d+|R2-(?:TR|VA|TE)-[A-Z]{3}-\d{3}')


def replacement(value):
    token=hashlib.sha256(('opaque-holdout-r2/'+value).encode()).hexdigest()
    return 'leave_'+token[:12] if value.startswith('leave_') else 'EQ-'+token[:10].upper()


def main():
    mapping={};files={}
    for split in ['val','test']:
        rows=read_rows(DATA/f'problems_{split}.jsonl');out=[]
        for row in rows:
            original=canonical(row)
            for value in PATTERN.findall(original):mapping[value]=replacement(value)
            transformed=json.loads(PATTERN.sub(lambda m:mapping[m.group()],original))
            assert validate(transformed,transformed['gold_text'])
            out.append(transformed)
        file=DATA/f'problems_{split}_opaque.jsonl';write_rows(file,out);files[file.name]=digest(file)
    assert len(set(mapping.values()))==len(mapping)
    report={'paired_variants_not_additional_independent_tasks':True,'teacher_calls':0,'training_unchanged':True,
            'reason':'Synthetic identifiers included task-family names; opaque variants remove this cue before validation selection and final evaluation.',
            'source_hashes':{s:digest(DATA/f'problems_{s}.jsonl') for s in ['val','test']},
            'files':files,'mapping':mapping}
    (DATA/'opaque_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'opaque_files':files,'identifiers_replaced':len(mapping),'teacher_calls':0}))


if __name__=='__main__':main()
