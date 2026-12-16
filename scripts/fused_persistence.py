"""Verified, atomic snapshots of experiment outputs on a persistent filesystem."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid
import zipfile


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.part-' + uuid.uuid4().hex)
    with temporary.open('w') as handle:
        json.dump(data, handle, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    if json.loads(path.read_text()) != data:
        raise IOError('persistent JSON readback failed')


class Snapshots:
    def __init__(self, root, output, destination):
        self.root, self.output, self.destination = map(lambda p: Path(p).resolve(), (root, output, destination))
        self.relative = self.output.relative_to(self.root)
        if self.destination.is_relative_to(self.root):
            raise ValueError('backup directory must be outside the temporary project checkout')
        self.destination.mkdir(parents=True, exist_ok=True)

    def save(self, label):
        filename = label + '-' + uuid.uuid4().hex + '.zip'
        local = self.output / ('snapshot-' + uuid.uuid4().hex + '.tmp')
        files = [p for p in self.output.rglob('*') if p.is_file() and p != local and not p.name.startswith('snapshot-')]
        equivalence = self.root / 'results/fused/equivalence'
        if equivalence.exists():
            files.extend(p for p in equivalence.glob('*.json') if p.is_file())
        try:
            with zipfile.ZipFile(local, 'w', zipfile.ZIP_DEFLATED) as archive:
                for path in sorted(set(files)):
                    archive.write(path, str(path.relative_to(self.root)))
            expected = sha256(local)
            temporary = self.destination / (filename + '.part')
            with local.open('rb') as source, temporary.open('wb') as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
                target.flush()
                os.fsync(target.fileno())
            final = self.destination / filename
            temporary.replace(final)
            if sha256(final) != expected:
                raise IOError('persistent snapshot checksum failed')
            receipt = {'archive': filename, 'sha256': expected, 'label': label,
                       'output_relative': str(self.relative), 'bytes': final.stat().st_size}
            atomic_json(self.destination / 'latest.json', receipt)
            print('VERIFIED PERSISTENT SNAPSHOT:', final, expected, flush=True)
            return receipt
        finally:
            local.unlink(missing_ok=True)

    def restore(self):
        index = self.destination / 'latest.json'
        if not index.exists():
            return False
        receipt = json.loads(index.read_text())
        if receipt['output_relative'] != str(self.relative):
            raise ValueError('snapshot belongs to a different output directory')
        archive = self.destination / receipt['archive']
        if sha256(archive) != receipt['sha256']:
            raise IOError('persistent snapshot is corrupt')
        with zipfile.ZipFile(archive) as saved:
            for info in saved.infolist():
                path = Path(info.filename)
                allowed = path.is_relative_to(self.relative) or path.is_relative_to('results/fused/equivalence')
                if path.is_absolute() or '..' in path.parts or not allowed:
                    raise ValueError('snapshot contains an unexpected path')
            saved.extractall(self.root)
        return True
