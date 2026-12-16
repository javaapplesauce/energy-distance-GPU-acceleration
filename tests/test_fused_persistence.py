"""Persistence must survive lost local outputs and reject corrupt backups."""
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

spec = importlib.util.spec_from_file_location('fused_persistence', Path(__file__).resolve().parents[1] / 'scripts/fused_persistence.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_restore_after_local_results_are_lost(tmp_path):
    root = tmp_path / 'session'
    output = root / 'results/fused/run'
    output.mkdir(parents=True)
    module.atomic_json(output / 'study_status.json', {'phase': 'quality', 'passed': True})
    (output / 'quality.json').write_text('{"ndcg@10": 0.8}')
    store = module.Snapshots(root, output, tmp_path / 'persistent')
    receipt = store.save('quality')
    shutil.rmtree(root)
    assert store.restore()
    assert json.loads((output / 'quality.json').read_text()) == {'ndcg@10': 0.8}
    assert json.loads((output / 'study_status.json').read_text())['passed']
    (store.destination / receipt['archive']).write_bytes(b'corrupt')
    with pytest.raises(IOError, match='corrupt'):
        store.restore()


def test_backup_cannot_be_inside_disposable_checkout(tmp_path):
    with pytest.raises(ValueError, match='outside'):
        module.Snapshots(tmp_path, tmp_path / 'results', tmp_path / 'backup')


def test_failed_quality_gate_blocks_timing_and_resume_skips_completed_phases(tmp_path, monkeypatch):
    import sys
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import run_fused_trained_report as runner

    root = tmp_path / 'project'
    (root / 'scripts').mkdir(parents=True)
    script = root / 'scripts/run_fused_trained_report.py'
    script.write_text('# fixed source for this fake-process test\n')
    model = root / 'models/edcloud-lr2e-05-s100'
    model.mkdir(parents=True)
    (model / 'model.safetensors').write_bytes(b'fixed test weights')
    monkeypatch.setattr(runner, '__file__', str(script))
    output, durable = root / 'results/fused/run', tmp_path / 'drive'
    argv = ['study', '--out', str(output), '--backup-root', str(durable)]
    monkeypatch.setattr(sys, 'argv', argv)
    commands = []
    gate_fails = True

    class Process:
        def __init__(self, command, **kwargs):
            commands.append(command)
            gate = 'scripts/check_equivalence.py' in command and 'report50k' in command
            self.code = 1 if gate and gate_fails else 0

        def wait(self, timeout=None):
            return self.code

        def poll(self):
            return self.code

    monkeypatch.setattr(runner.subprocess, 'Popen', Process)
    with pytest.raises(SystemExit) as failure:
        runner.main()
    assert failure.value.code == 1
    assert not any('scripts/benchmark_fused_balanced.py' in cmd for cmd in commands)
    assert json.loads((output / 'study_status.json').read_text())['status'].startswith('incomplete')
    shutil.rmtree(output)
    commands.clear()
    gate_fails = False
    monkeypatch.setattr(sys, 'argv', argv + ['--resume'])
    runner.main()
    assert not any('pytest' in cmd for cmd in commands)
    assert not any('scripts/evaluate.py' in cmd for cmd in commands)
    assert any('scripts/benchmark_fused_balanced.py' in cmd for cmd in commands)
    assert json.loads((output / 'study_status.json').read_text())['status'] == 'complete'
