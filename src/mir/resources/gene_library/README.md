# src/mir/resources/gene_library

Gene segment library files and generation scripts for the `mir` package.

## Files

| File | Description |
|------|-------------|
| `olga_gene_library.txt` | V/D/J alleles from OLGA default models — generated, do not edit by hand |
| `imgt_gene_library.txt` | V/D/J alleles fetched from IMGT V-QUEST — generated, requires network |
| `build_gene_library.log` | Append-only build log with timestamps, commit hashes, allele counts, and consistency reports |
| `region_annotations.txt` | Arda-derived amino-acid regions used to build germline distances |
| `build_region_annotations.py` | Offline builder for the region annotations |
| `build_gene_library.py` | Script that generates the two libraries and the consistency log |

## Column schema

Both generated files are tab-separated with a header row:

```
species   locus   gene   allele   sequence   functionality
```

| Column | Values | Example |
| ------ | ------ | ------- |
| `species` | `human`, `mouse` | `human` |
| `locus` | `TRB`, `TRA`, `TRG`, `TRD`, `IGH`, `IGK`, `IGL` | `TRB` |
| `gene` | `V`, `D`, `J` | `V` |
| `allele` | Full IMGT allele name | `TRBV3-1*02` |
| `sequence` | Nucleotide sequence (uppercase, no gaps) | `GACACAG…` |
| `functionality` | Functional, open reading frame, or pseudogene | `F`, `ORF`, `P` |

The OLGA and IMGT files are retained reference tables. Runtime germline distances
use the arda-native allele namespace and baked matrices in `germline_dist/`;
`region_annotations.txt` records the arda-derived regions. Regenerating the OLGA
or IMGT tables alone does not update those matrices.

## Script functions

| Function | Description |
| -------- | ----------- |
| `build_olga_library()` | Parse OLGA `model_params.txt` files; returns rows |
| `build_imgt_library()` | Fetch alleles from IMGT V-QUEST; returns rows |
| `write_library(rows, path)` | Write rows to a TSV file with header |
| `compute_stats(rows)` | Return per-(species, locus, gene) allele counts |
| `check_library_consistency(olga, imgt)` | Compare the two libraries; return formatted report |
| `append_log(path, section)` | Append a dated section to the build log |

## Generating the libraries

```bash
# Both libraries + consistency check (IMGT requires network)
python src/mir/resources/gene_library/build_gene_library.py

# OLGA only (no network needed)
python src/mir/resources/gene_library/build_gene_library.py --olga

# IMGT only
python src/mir/resources/gene_library/build_gene_library.py --imgt

# Consistency check only (reads existing files from disk)
python src/mir/resources/gene_library/build_gene_library.py --check
```

The OLGA builder searches two paths in priority order:

1. `src/mir/resources/olga/default_models/` — local model copies
2. The installed `olga` package's `default_models/` directory

Note: mouse B-cell (IGH/IGK/IGL) OLGA models use synthetic non-IMGT allele names
and are excluded from the OLGA library; use the IMGT library for those.

The IMGT builder fetches from the IMGT V-QUEST reference directory.
Species `human` → `Homo_sapiens`, `mouse` → `Mus_musculus`.
Loci with D segments (TRB, TRD, IGH) are fetched for V, D, and J;
all others for V and J only.

## Running the tests

```bash
.venv/bin/python -m pytest tests/test_germline.py -q
```
