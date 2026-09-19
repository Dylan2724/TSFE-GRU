# Frozen PDO input

`pdo_snapshot.csv` is the public input snapshot, with columns `date,pdo` and
2,004 monthly observations from January 1854 through December 2020.
`pdo_monthly.csv` is an identical-byte compatibility copy consumed by the
original experiment scripts. Neither file is refreshed by the release builder.

`ersst.v5.pdo.snapshot.dat` preserves the NOAA download. Its source URL,
retrieval time, raw SHA-256 and processed SHA-256 are in `provenance.json`.
`checksums.txt` covers the data files and metadata; paths are relative to this
directory. Run `python tools/verify_release.py` from the repository root.

The original NOAA URL is
https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat.
This is a frozen September 2026 snapshot, not an authenticated publication-era
data vintage. A local historical comparison differed in 28 months by at most
0.02 index units. The historical file's checksum, rather than its workstation
path, is retained in the provenance record.

`qin_table1_reported.csv` contains monthly SGRU, GRU and ARIMA scores transcribed
from Qin et al. (2022), Table 1: https://doi.org/10.1029/2021GL096479.
Published scores are contextual benchmarks, not matched-seed observations.

Training uses 1854–1978 and testing uses 1979–2020. Primary scores cover 421
common origins from December 1984 through December 2019 after historical-input
and endpoint restrictions. Operational-date outputs have different masks and
are stored separately in `results/operational_dates/`.
