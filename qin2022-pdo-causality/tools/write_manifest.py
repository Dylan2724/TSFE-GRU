"""Explicitly freeze a NEW local release manifest after intentional edits."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.utilities import sha256


def main():
    entries = []
    exclude = {'snapshot_manifest.json','verification/checksum_manifest.txt'}
    skip_dirs = {'__pycache__','.git','.venv','.pytest_cache','reproduction_runs','results_smoke','qa_v1'}
    for path in sorted(ROOT.rglob('*')):
        relative = path.relative_to(ROOT)
        if (not path.is_file() or relative.as_posix() in exclude
                or any(n in skip_dirs for n in relative.parts)
                or path.name.startswith('~$') or path.suffix in ['.pyc','.partial']
                or (path.name=='permutations.npy' and path.parent.name=='compute')):
            continue
        entries.append(dict(path=relative.as_posix(), bytes=path.stat().st_size, sha256=sha256(path)))
    manifest = dict(description='Intentional updated release snapshot; no self-hashes, runtime outputs or restored batch arrays.', files=entries)
    (ROOT/'snapshot_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    lines = [f"{item['sha256']}  {item['path']}\n" for item in entries]
    lines.append(f"{sha256(ROOT/'snapshot_manifest.json')}  snapshot_manifest.json\n")
    (ROOT/'verification/checksum_manifest.txt').write_text(''.join(lines),encoding='utf-8')
    print('Wrote NEW snapshot:',len(entries),'files;',sum(x['bytes'] for x in entries),'bytes.')


if __name__=='__main__':
    main()
