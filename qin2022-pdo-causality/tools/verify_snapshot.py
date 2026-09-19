"""Check the SHA-256 manifest of the prepared release snapshot (stdlib only)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    manifest = json.loads((ROOT / 'snapshot_manifest.json').read_text(encoding='utf-8'))
    failed = []
    for item in manifest['files']:
        path = (ROOT / item['path']).resolve()
        if ROOT not in path.parents or not path.is_file():
            failed.append(item['path'] + ': missing or outside repository')
            continue
        checksum = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                checksum.update(block)
        if path.stat().st_size != item['bytes'] or checksum.hexdigest() != item['sha256']:
            failed.append(item['path'] + ': changed since export')
    if failed:
        raise SystemExit('\n'.join(failed))
    print('PASS:', len(manifest['files']), 'release files match the export snapshot.')
    print('Restored permutation arrays are checked by tools/restore_batch_orders.py.')

if __name__ == '__main__':
    main()
