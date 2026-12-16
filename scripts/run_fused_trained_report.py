"""Run report50k with verified persistent snapshots and resumable completed phases.

Invoke synchronously in a Colab code cell. Mount persistent storage first and
verify it independently; temporary /content storage alone is not a backup.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from fused_persistence import Snapshots, atomic_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='models/edcloud-lr2e-05-s100')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--backup-root', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--validation-timeout', type=int, default=0,
                        help='validation time limit in seconds; 0 disables the limit (default)')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.validation_timeout < 0:
        parser.error('--validation-timeout must be zero or positive')
    if str(args.backup_root.resolve()).startswith('/content/') and not os.path.ismount('/content/drive'):
        parser.error('mount Google Drive before using a backup directory under /content')
    root = Path(__file__).resolve().parents[1]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    snapshots = Snapshots(root, out, args.backup_root)
    state_path = out / 'study_status.json'
    config = {'model': args.model, 'model_sha256': sha256(root / args.model / 'model.safetensors'),
              'source_sha256': {str(p.relative_to(root)): sha256(p) for directory in ('src', 'scripts')
                                for p in sorted((root / directory).rglob('*.py'))},
              'subset': 'report50k', 'device': args.device, 'max_seq_len': 128,
              'scoring_dtype': 'float32', 'self_term_dtype': 'float64', 'batch_queries': 128,
              'budget_gb': 4., 'k': 1000, 'mmap_doc_clouds': True,
              'skip_cpu_encode': True, 'validation_timeout_s': args.validation_timeout}
    if args.resume and not state_path.exists():
        snapshots.restore()
    if state_path.exists():
        if not args.resume:
            parser.error('study already exists; use --resume or a new output/backup folder')
        state = json.loads(state_path.read_text())
        if state['config'] != config:
            parser.error('resume model/source/settings differ from the saved run')
    else:
        state = {'config': config, 'status': 'running', 'phases': []}
    state['status'] = 'running'

    def save(label):
        atomic_json(state_path, state)
        snapshots.save(label)

    def run(name, argv, timeout=None, force=False):
        if not force and any(p['name'] == name and p['status'] == 'passed' for p in state['phases']):
            print('RESTORED COMPLETED PHASE:', name, flush=True)
            return
        if name == 'balanced_timing' and (out / 'balanced.json').exists():
            (out / 'balanced.json').rename(out / f'balanced_partial_{time.time_ns()}.json')
        phase = {'name': name, 'command': [sys.executable, '-u', *argv],
                 'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'status': 'running'}
        state['phases'].append(phase)
        save(name + '-started')
        print('START:', name, flush=True)
        process = None
        try:
            with (out / (name + '.log')).open('w') as log:
                process = subprocess.Popen(phase['command'], cwd=root, stdout=log, stderr=subprocess.STDOUT)
                started = time.monotonic()
                while True:
                    try:
                        code = process.wait(timeout=60)
                        break
                    except subprocess.TimeoutExpired:
                        elapsed = time.monotonic() - started
                        print(name, 'still running; elapsed seconds:', round(elapsed), flush=True)
                        if name != 'balanced_timing':
                            atomic_json(args.backup_root / 'live_status.json',
                                        {'phase': name, 'elapsed_s': round(elapsed), 'status': 'running'})
                        if timeout is not None and elapsed >= timeout:
                            process.kill()
                            process.wait()
                            raise TimeoutError(name)
                phase['returncode'] = code
                phase['status'] = 'passed' if code == 0 else 'failed'
        except BaseException as error:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()
            phase['status'] = 'timeout' if isinstance(error, TimeoutError) else 'interrupted'
            phase['error'] = type(error).__name__ + ': ' + str(error)
            state['status'] = 'incomplete: ' + name + ' ' + phase['status']
            save(name + '-incomplete')
            raise
        phase['ended_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if phase['status'] != 'passed':
            state['status'] = 'incomplete: ' + name + ' failed'
        save(name + '-finished')
        print('END:', name, phase['status'], flush=True)
        if phase['status'] != 'passed':
            raise SystemExit(1)

    save('started')
    run('unit_tests', ['-m', 'pytest', 'tests/test_fused.py', 'tests/test_energy.py',
                      'tests/test_fused_smoke.py', 'tests/test_fused_cache.py',
                      'tests/test_fused_persistence.py', '-q'])
    # Text/data caches are disposable, so recreate them after a restored session.
    run('prepare_data', ['scripts/prepare_fused_smoke.py', '--subsets', 'tiny', 'small', 'report50k'], force=True)
    run('tiny_small_equivalence',
        ['scripts/check_equivalence.py', '--subset', 'tiny', 'small', '--sims', 'ed-cloud',
         '--cloud-backend', 'numba', '--model', args.model, '--gpu', args.device,
         '--skip-cpu-encode', '--mmap-doc-clouds'])
    for backend in ('torch', 'numba'):
        run('quality_' + backend,
            ['scripts/evaluate.py', '--subset', 'report50k', '--model', args.model,
             '--sim', 'ed-cloud', '--device', args.device, '--cloud-backend', backend,
             '--mmap-doc-clouds', '--out-root', str(out / 'quality' / backend)])
    run('cpu_fp64_equivalence',
        ['scripts/check_equivalence.py', '--subset', 'report50k', '--sims', 'ed-cloud',
         '--cloud-backend', 'numba', '--model', args.model, '--gpu', args.device,
         '--skip-cpu-encode', '--mmap-doc-clouds'], timeout=args.validation_timeout or None)
    state['report50k_equivalence_passed'] = True
    save('equivalence-passed')
    run('balanced_timing',
        ['scripts/benchmark_fused_balanced.py', '--model', args.model, '--subset', 'report50k',
         '--device', args.device, '--mmap-doc-clouds', '--out', str(out / 'balanced.json'),
         '--checkpoint-root', str(args.backup_root / 'timing')])
    state['status'] = 'complete'
    save('complete')
    print('TRAINED_REPORT50K_STUDY_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
