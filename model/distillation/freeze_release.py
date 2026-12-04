"""Freeze an evaluated adapter and build a portable, sanitized release archive."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def freeze(release, adapter, expected_sha, base):
    if not re.fullmatch(r'[a-z0-9][a-z0-9._-]+', release):
        raise ValueError('Invalid release ID')
    if sha(adapter / 'adapter_model.safetensors') != expected_sha:
        raise ValueError('Selected adapter hash mismatch')
    frozen = ROOT / 'runs/frozen' / release / 'adapter'
    if frozen.exists():
        if sha(frozen / 'adapter_model.safetensors') != expected_sha:
            raise ValueError('Frozen release already exists with different weights')
    else:
        shutil.copytree(adapter, frozen)
    public = ROOT / 'model/releases' / release
    public.mkdir(parents=True, exist_ok=True)
    export = json.loads((base / 'export_manifest.json').read_text(encoding='utf-8'))
    manifest = {
        'schema_version': 1, 'release': release, 'date': '2026-12-04',
        'status': 'evaluated_research_checkpoint', 'deployed': False,
        'architecture': 'Qwen3-1.7B', 'base_parameters': 1720574976,
        'trainable_lora_parameters': 6422528,
        'adapter_weight_sha256': expected_sha,
        'base_source_checkpoint_sha256': export['source_sha256'],
        'base_export_dtype': export['dtype'], 'base_weights': export['weights'],
        'base_is_project_full_sft': True, 'base_included_in_adapter_archive': False,
        'training_config': 'model/config/distill_glm53_round2.json',
        'evaluation_summary': 'model/distillation/results/round2_summary.json',
        'selected_epoch': 1, 'selected_step': 526,
        'limitations': ['Synthetic task checks do not establish tool-use capability.',
                        'Three historical pilot cases regress relative to the first distillation round.',
                        'The project Full SFT base is required; vanilla Qwen weights are not equivalent.'],
    }
    files = {}
    for path in sorted(frozen.iterdir()):
        if not path.is_file() or path.name == 'README.md':
            continue
        content = path.read_bytes()
        if path.name == 'adapter_config.json':
            config = json.loads(content)
            config['base_model_name_or_path'] = 'runs/distill_fullsft_base'
            content = (json.dumps(config, indent=2, ensure_ascii=False) + '\n').encode()
        files['adapter/' + path.name] = content
    manifest['files'] = {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}
    files['manifest.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    archive = ROOT / '.qa' / (release + '.zip')
    archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            entry = zipfile.ZipInfo(name, (2026, 12, 4, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(entry, content)
    manifest['asset'] = {'name': archive.name, 'sha256': sha(archive), 'bytes': archive.stat().st_size}
    # Distribution is registry metadata; changing it must not change frozen archive bytes.
    manifest['artifact_distribution'] = 'private_local_and_training_server'
    target = public / 'manifest.json'
    if target.exists():
        old = json.loads(target.read_text())
        if (old.get('adapter_weight_sha256') != expected_sha or old.get('files') != manifest['files']
                or old.get('base_weights') != manifest['base_weights']):
            raise ValueError('Refusing to replace different frozen weights')
    target.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'release': release, 'adapter_sha256': expected_sha,
                      'archive': str(archive.relative_to(ROOT)), 'asset_sha256': sha(archive)}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release', default='student-distill-r2-20261204')
    p.add_argument('--adapter', type=Path, default=ROOT / 'runs/distill_glm53_round2/student/epoch_01/adapter')
    p.add_argument('--expected-sha', default='5140db7ab53734f233de94d63f1da457a6c2514252ff67323c1c41a2982e2f4a')
    p.add_argument('--base', type=Path, default=ROOT / 'runs/distill_fullsft_base')
    a = p.parse_args()
    freeze(a.release, a.adapter, a.expected_sha, a.base)
