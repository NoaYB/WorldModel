"""Read original trees and record/check preservation; never writes to originals."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from red_world_model.client import ROOT


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


def snapshot():
    workspace = ROOT.parent.parent
    source = workspace/'CYBERWORLD: WORLD MODELS FOR SAMPLE EFFICIENT AUTONOMOUS CYBER DEFENSE/CyberWorld-768D (1)'
    runtime = workspace/'CyberWorld/CyberWorld-768Dnotzip'
    baseline = ROOT.parent/'CyberWorld-red-wm-baseline'
    manifest = (ROOT.parent/'source_manifest.sha256').read_text().splitlines()
    for entry in manifest:
        expected, relative = entry.split('  ', 1)
        for tree in (source, baseline):
            if digest(tree/relative) != expected:
                raise AssertionError(f'baseline manifest changed: {tree/relative}')
    simulator = runtime/'cyberwheel'
    patch = subprocess.check_output(['git', '-C', str(simulator), 'diff'])
    if patch != (baseline/'cyberwheel_patch/cyberwheel_6e535b5.patch').read_bytes():
        raise AssertionError('installed CyberWheel tracked diff changed')
    for saved in (baseline/'cyberwheel_patch/configs').rglob('*.yaml'):
        live = simulator/'cyberwheel/data/configs'/saved.relative_to(baseline/'cyberwheel_patch/configs')
        if digest(saved) != digest(live):
            raise AssertionError(f'installed CyberWheel YAML changed: {live}')
    files = {}
    for category in ('src', 'scripts', 'requirements', 'tests', 'results', 'checkpoints'):
        for path in (runtime/category).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                files[str(path.relative_to(runtime))] = digest(path)
    return {'original_runtime_files': files, 'manifest_entries': len(manifest),
            'cyberwheel_patch_sha256': hashlib.sha256(patch).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', type=Path)
    parser.add_argument('--check', type=Path)
    args = parser.parse_args()
    if bool(args.record) == bool(args.check): parser.error('choose record or check')
    current = snapshot()
    if args.record:
        with args.record.open('x') as file: json.dump(current, file, indent=2)
        print(json.dumps({'status':'RECORDED', 'files':len(current['original_runtime_files'])}))
    else:
        if json.loads(args.check.read_text()) != current:
            raise AssertionError('original source/runtime/output snapshot changed')
        print(json.dumps({'status':'PASSED', 'files':len(current['original_runtime_files']),
                          'manifest_entries':current['manifest_entries']}))


if __name__ == '__main__': main()
