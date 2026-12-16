"""Package project code and fixed IDs for Colab, excluding credentials, data and weights."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
files=[root/name for name in ('pyproject.toml','uv.lock','README.md','AGENTS.md')]
for folder in ('src','scripts','tests','data/subsets'):
    files.extend(p for p in (root/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
manifest={'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
          'uncommitted_extension':bool(subprocess.check_output(['git','status','--porcelain'],cwd=root,text=True)),
          'sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
args.out.parent.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(args.out,'w',zipfile.ZIP_DEFLATED) as archive:
    for path in files:
        archive.write(path,'energy-distance-GPU-acceleration/'+str(path.relative_to(root)))
    archive.writestr('energy-distance-GPU-acceleration/colab_source_manifest.json',json.dumps(manifest,indent=2))
print(args.out)
