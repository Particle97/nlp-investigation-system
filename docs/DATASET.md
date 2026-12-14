# Dataset card: offshore wind & grid integration (UK / EU / US, 2020-2024)

## Scope
Domain: sustainability, renewable energy & grid transition. Sub-topic: offshore wind deployment and grid integration in the UK, EU and US, 2020-2024.
The corpus is deliberately overlapping (shared entities such as South Fork, Vineyard Wind, Hornsea 2; shared years) so that conflict detection and multi-hop questions are possible.

## Provenance and counts
- 35 files in `data/raw/` (25 committed, 10 gitignored): **17 PDF, 9 HTML, 9 CSV**. Every file has a row in `data/sources.csv` (URL, licence, publisher, date, retrieved date 2026-12-11).
- Downloaded with `scripts/fetch_sources.py` from `scripts/manifest.csv`; completeness checked by `scripts/check_sources.py` and `tests/test_sources.py`.
- Sources: DOE/NREL (via OSTI and energy.gov), EIA, IRENA, WindEurope, ENTSO-E, European Commission, DESNZ, Ofgem, IEA Wind TCP, Ember, Our World in Data, NESO.

## Licences
| Licence | Files | Committed? |
|---|---|---|
| US-gov public domain | P01, P02, P15-P18, H01, H03-H05, C05 | yes |
| IRENA open use with attribution (statement printed in the PDF) | P07, P08, P10 | yes |
| OGL v3.0 (P12, statement in PDF) / OGL, version not stated (H12, Ofgem copyright page) | P12, H12 | yes |
| CC BY 4.0 | C01 Ember, C02-C04 Our World in Data, H11 European Commission (EC legal notice, checked 2026-12-11) | yes |
| NESO Open Data Licence | C06-C09 | yes |
| Restrictive / no licence stated | P05, P06, H06, H07 (WindEurope); P11, H10 (ENTSO-E); P13 (IEA Wind); P14 (Grant Thornton for Ofgem); P09, P19 (IRENA highlights: no statement in file, IRENA web terms say non-commercial + attribution) | **no, gitignored, local use only** |

The 10 gitignored files are listed in `.gitignore`; their `sources.csv` licence starts with "Restrictive". Attribution: cite publisher and year per `sources.csv`.

## Reproducing the dataset
```powershell
pip install requests pandas beautifulsoup4 pypdf pytest
python -m pytest tests/test_sources.py     # passes on a fresh clone: the 10 gitignored files may be absent
python scripts/fetch_sources.py            # downloads only missing files (the 10 local-only ones); exit 1 if any failed
python scripts/check_sources.py --strict   # all 35 files must now be present and logged
```
`python scripts/fetch_sources.py P05 H06` re-downloads specific doc_ids. Fetching the full set from an empty `data/raw/` was tested on 2026-12-11: all 35 URLs returned 200 with no errors. Re-tested on 2026-12-14 in a fresh clone (README steps, the 10 gitignored files absent): `fetch_sources.py` exit 0, all 10 downloaded. The 8 PDFs and H10 match the manifest sha256. H06 and H07 print `ok-CHANGED`, but their parsed paragraphs and metadata are identical to the files the reported index was built from (`nlpinv.ingest.parsers.parse`).

**Known quirks**
- Pages that redirect: H01 (energy.gov/eere to energy.gov/cmei), H06 and H07 (windeurope.org/stats/... to the product page), P05/P06 (WindEurope signed blob URLs), P02/P16 (OSTI).
- `scripts/manifest.csv` stores the sha256 seen on 2026-12-11. PDFs and CSVs matched on re-fetch. **HTML pages H01, H03, H04, H06, H07 differ on every fetch** (dynamic page content), so the fetcher prints `ok-CHANGED`. This is expected; the text content is the same.
- Live "latest" data (Ember C01, OWID C02-C04, EIA C05, NESO C06-C09) can be revised upstream; a hash mismatch there means numbers may differ from the ones in the reports.
- Not retrievable by script and therefore excluded: NREL (nrel.gov), the MIT-hosted mirror (403), IRENA press releases (403). IRENA's terms page also returns 403.
- The downloader uses a plain descriptive User-Agent, one request per second, no authentication or API keys.

## Built-in properties
- **Same metric across years:** IRENA capacity statistics 2023/2024/2025, DOE market report 2023 vs 2024, WindEurope 2022 vs 2023, Ember/OWID series.
- **Region vs global:** IRENA/OWID global and country series vs WindEurope (Europe), DESNZ/IEA Wind (UK), DOE/EIA (US).
- **Verified disagreements (checked in the files):**
  1. South Fork Wind: EIA H03 says 130 MW; DOE/NREL P02 says 132 MW.
  2. Vineyard Wind 1: EIA H03 says 800 MW; DOE/NREL P02 says 806 MW.
  3. Offshore share of renewable capacity: IRENA 2024 highlights P19 says about 1.9%; IRENA 2025 highlights P09 says about 1.8%.
  4. Europe 2022 wind total: 255 GW (Europe) vs 204 GW (EU-27) inside P05, a scope difference rather than an error.
- **Near-duplicates:** P01 and P16 are byte-identical (same sha256) copies of the DOE 2023 report from different hosts. P15 (2024 executive summary) shares about 85% of its sentences with P02 (full 2024 report).

## Limitations
- Download sources are not equally parseable: PDFs with figures and tables lose structure in text extraction.
- Ember C01 is global-level data at 16 MB with no offshore split; offshore capacity comes from IRENA via OWID (C02).
- NESO C06-C09 are constraint costs (a curtailment proxy), not curtailment volumes by project.
- Some pages (IRENA press releases, NREL site, MIT mirror) were not retrievable and are not included.
- Page dates for some HTML files are unknown and left blank in `sources.csv`.
- English only; some 2025 publications contain 2024 data and are included for that reason.

## Personal data
None expected: the files are institutional reports, statistics and agency web pages. Author names appear only in report front matter.
