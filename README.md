# SeaBird-CTD-Processing

Process **Sea-Bird CTD** casts from raw `.hex` to binned profiles, reproducing SBE Data Processing (DatCnv → Filter → AlignCTD → Derive → BinAvg).
Developed for the Bamfield Marine Sciences Centre CTD archive and **EOSC 473/573** (Methods in Oceanography, University of British Columbia).
Not affiliated with or endorsed by Sea-Bird Scientific.

---

## Instruments

| Instrument | Read by |
|------------|---------|
| SBE19plus (V1, V2) | [`seabirdscientific`](https://pypi.org/project/seabirdscientific/) |
| SBE25 | own decoder |
| SBE19 (SEACAT) | own decoder |

---

## Quickstart

```bash
pip install git+https://github.com/HalBradbury/SeaBird-CTD-Processing.git
```

### 1 · Check

`sbe-process check FOLDER` reprocesses SBE's own binned files in `FOLDER/5_bin/` and reports the differences. Run it on one cast each field season before trusting the output.

### 2 · Process

`sbe-process run FOLDER CONFIG.xmlcon` processes every `FOLDER/hex/*.hex` into `1_cnv/` … `5_bin/`, as SBE Data Processing leaves them. From Python:

```python
import seabird_ctd_processing as sbe

scans, binned, header = sbe.process_cast('bam260001.hex', '7274_O2_FL_Feb23.xmlcon')
```

---

## Notes

- `seabirdscientific` is pinned to 3.1.2; its API changed at v3.
- Matches SBE Data Processing 7.26.7 on 98–100% of bins for 2024–2026 casts. Oxygen from the older sensors (2004–2008, 2014–2017) matches only to ~0.1 ml/L.
- Downloading casts from the instrument still needs Fathom or SeaTerm.
- Tests: `pytest`; set `SBE_TEST_FOLDER` to an instrument folder to compare real casts. No cast data are kept in this repository.

---

## Licence

Released under the [MIT Licence](LICENSE).
