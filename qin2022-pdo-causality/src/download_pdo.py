"""Freeze NOAA ERSST v5 PDO; never silently refresh the analysis data."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat'

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def download(force=False):
    directory = ROOT / 'data'
    directory.mkdir(exist_ok=True)
    target = directory / 'pdo_monthly.csv'
    if target.exists() and not force:
        return target
    raw = urlopen(URL, timeout=90).read()
    (directory / 'ersst.v5.pdo.snapshot.dat').write_bytes(raw)
    rows = []
    for line in raw.decode().splitlines():
        fields = line.split()
        if len(fields) < 13 or not fields[0].isdigit():
            continue
        year = int(fields[0])
        if 1854 <= year <= 2020:
            rows.extend((f'{year}-{month:02d}-01', float(value))
                        for month, value in enumerate(fields[1:13], 1))
    df = pd.DataFrame(rows, columns=['date', 'pdo'])
    assert len(df) == 2004 and np.isfinite(df.pdo).all()
    assert df.pdo.abs().max() < 20, 'Missing-value sentinel detected'
    df.to_csv(target, index=False)
    provenance = dict(url=URL, retrieved_utc=datetime.now(timezone.utc).isoformat(),
                      sha256=sha256(target), raw_sha256=hashlib.sha256(raw).hexdigest(),
                      period=['1854-01', '2020-12'], n_months=len(df),
                      warning='Current NOAA snapshot, not a verified 2020 publication vintage.')
    local = ROOT.parent / 'other' / 'Data_60' / 'pdo_data.csv'
    if local.exists():
        old = pd.read_csv(local).iloc[:2004]['Value'].to_numpy()
        provenance['local_comparison'] = dict(path=str(local), sha256=sha256(local),
            n_different=int(np.sum(~np.isclose(old, df.pdo))),
            max_abs_difference=float(np.max(np.abs(old-df.pdo))))
    (directory / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    return target

def load_data(end='2020-12'):
    df = pd.read_csv(ROOT / 'data' / 'pdo_monthly.csv', parse_dates=['date'])
    df = df[df.date <= pd.Timestamp(end+'-01')].copy()
    dates = pd.DatetimeIndex(df.date)
    assert dates.equals(pd.date_range('1854-01-01', end+'-01', freq='MS'))
    assert np.isfinite(df.pdo).all()
    return dates, df.pdo.to_numpy(dtype=float)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--force', action='store_true')
    print(download(parser.parse_args().force))
