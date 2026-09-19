"""Restore exact training permutation NPY files from lossless NPZ archives.

Python standard library only. Existing matching files are reused. Different
existing files are never overwritten. Run from any working directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def digest(stream):
    value = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        value.update(block)
    return value.hexdigest()

def inside(relative):
    path = (ROOT / relative).resolve()
    if ROOT not in path.parents:
        raise ValueError('Archive path escapes the repository: ' + relative)
    return path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    entries = json.loads((ROOT / 'batch_archives.json').read_text(encoding='utf-8'))
    for item in entries:
        archive, target = inside(item['archive']), inside(item['target'])
        with zipfile.ZipFile(archive) as z:
            if z.namelist() != [item['member']]:
                raise ValueError('Unexpected members in ' + str(archive))
            with z.open(item['member']) as stream:
                if digest(stream) != item['sha256']:
                    raise ValueError('Archive content checksum mismatch: ' + str(archive))
            if args.verify_only:
                print('Verified:', item['archive'])
                continue
            if target.exists():
                with target.open('rb') as stream:
                    if digest(stream) != item['sha256']:
                        raise FileExistsError('Refusing to overwrite different file: ' + str(target))
                print('Already restored:', item['target'])
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.restore-', delete=False) as out:
                temporary = Path(out.name)
                with z.open(item['member']) as stream:
                    shutil.copyfileobj(stream, out)
            try:
                with temporary.open('rb') as stream:
                    if digest(stream) != item['sha256']:
                        raise ValueError('Restored file checksum mismatch')
                os.replace(temporary, target)
            finally:
                if temporary.exists():
                    temporary.unlink()
            print('Restored:', item['target'])

if __name__ == '__main__':
    main()
