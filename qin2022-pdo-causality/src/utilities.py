"""Portable paths and immutable run configuration checks."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def initialize_run(directory, config):
    directory = Path(directory).resolve()
    if directory == ROOT or directory in [ROOT/n for n in
            ['results', 'predictions', 'checkpoints', 'results_ewma',
             'results_window6', 'results_season12']]:
        raise ValueError('Choose a fresh run directory, not an archived result directory.')
    for protected in ['results', 'predictions', 'checkpoints', 'results_ewma',
                      'results_window6', 'results_season12']:
        if (ROOT/protected) in directory.parents:
            raise ValueError('Run output cannot be inside archived results.')
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'config.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != config:
        raise ValueError('Run configuration changed; use another output directory.')
    path.write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
    return directory
