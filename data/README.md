# Input snapshots

## Zurich surveillance inputs

Figure 1 and Supplementary Figures S1 and S2 use these three exact CSV snapshots. Place them under `data/raw/` or pass the directory that already contains them to the fitting or efficiency command. The S1 EpiSewer fit uses the wastewater observations prepared for Figure 1. The S1 EpiEstim calculation reads the two clinical snapshots to retain the 56-day prehistory.

| Filename | Data used | SHA-256 |
| --- | --- | --- |
| `2025-10-13-WISE-dPCR.csv` | ARA Werdhoelzli SARS-CoV-2 loads from WISE | `1d99af422938d17d4f4f90bd2c55af6c79c61c0e24c16eb255abdcd4afd5bf90` |
| `covid19_cases_switzerland_openzh-phase2.csv` | Daily Zurich case counts in `ZH_diff` from the OpenZH-derived extract | `7d77b3f37d6df669bf3b9454efc95a0e712ac22ec43319cf460d765a979016c5` |
| `covid19_hospitalized_switzerland_openzh-phase2.csv` | Daily Zurich hospital series in `ZH` from the OpenZH-derived extract | `68bfbe2fd2e6a437c6794b4f288daf0f06cfa7612df0ca019de3a92c502dce09` |

The manuscript identifies the upstream sources as [WISE wastewater surveillance](https://wise.ethz.ch/) and [OpenZH COVID-19 surveillance](https://github.com/openZH/covid_19). Exact snapshot download locations and redistribution status are pending. The current run starts from the snapshots listed above.

## WastewaterSCAN sequencing inputs

The six checked-in TSVs in `data/wastewaterscan/metagenomic/` describe the same 2,519 samples across 32 pseudonymized locations in 22 states, from 28 October 2025 through 17 September 2026. Each row contains a fresh sample ID, date, state, state-specific `City N` code, detection, and RPKMF. The location codes are used for the S3 tile plot. State and collection date identify the groups and days for Figure 2. Exact dates and measurement values remain in the TSVs and may be linkable to external records.

Maintainers with the named source snapshots can rebuild the public tables using the local dictionary. Use the current dictionary to preserve the existing codes and checksums. Keep `data/local/site_aliases.json` with the local inputs.

```sh
python -I analysis/wastewaterscan/prepare_metagenomic.py PATH_TO_NAMED_SEQUENCING_TABLES
```

## Local Figure 2 inputs

Use the six TSV filenames in the checked-in metagenomic directory for the corresponding files in each local input directory.

| Directory under `data/raw/wastewaterscan/` | Contents |
| --- | --- |
| `ddpcr/` | WastewaterSCAN concentrations and state columns from the preceding analysis. |
| `clinical/` | CDC FluView for influenza A and B, NREVSS for HMPV, RSV, and SARS-CoV-2, and NVSN for EV-D68. The EV-D68 table uses approximate positive counts from reported positivity and enrolment. |
| `geography/` | `us_states_insets.gpkg`, the projected 2024 US Census 1:20,000,000 state polygons with Alaska and Hawaii inset. SHA-256 `31ebb3f27ef49d8f768a8126340264b7b8a0a33e7ea8556421fb446d8d692380`. |

The [fit recipe](../analysis/wastewaterscan/figure2_fits.json) gives the exact input paths and SHA-256 values. Access and redistribution details for the local source snapshots are pending.

## Figure 2 analysis window

Both full wastewater streams cover 28 October 2025 through 17 September 2026. All clinical files contain Saturday-ending observations starting 4 October 2025. Their final weeks differ by virus.

| Clinical series | Last week in the source | Rows retained for Figure 2 |
| --- | --- | ---: |
| Influenza A | 12 September 2026 | 494 |
| Influenza B | 12 September 2026 | 494 |
| HMPV | 10 October 2026 | 427 |
| EV-D68 | 26 September 2026 | 45 |
| RSV | 10 October 2026 | 428 |
| SARS-CoV-2 | 10 October 2026 | 448 |

Figure 2 retains the 45 full weeks from Sunday 2 November 2025 through Saturday 12 September 2026. The first retained clinical observation is labelled 8 November. Each wastewater target has 2,441 metagenomic samples and 6,627 ddPCR measurements in the common window. The last metagenomic sample was collected on 11 September. The model uses one shared spline calendar and reports each curve over its observed support. S3 describes the full sequencing snapshot.
