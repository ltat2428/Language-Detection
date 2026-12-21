# Dataset splitting and evaluation

Use `train.csv` alone to fit embeddings and classifiers. Reserve `test.csv` for monolingual evaluation. The public code-switching index contains identifiers and counts by category only. It cannot be used as labeled text.

## Rebuild locally

Use Python 3.12 and install dependencies from the repository root.

```sh
python3 -m pip install -r requirements.txt
python3 src/build_dataset.py --data dataset/processed --out dataset/processed
python3 -m unittest discover -s tests
```

Both directories default to this folder. A rerun replaces only generated outputs after validation. Use `--mode mono` to omit code-switching inputs and outputs. That mode leaves any previous code-switching files untouched. Use a separate output directory for partial builds.

Supply the following CSVs in the input directory. The revisions identify the reported run. The build accepts updated input versions without checking historical hashes.

| Project branch | Revision | Input |
| --- | --- | --- |
| clean-data | b720ffe3 | processed_data/monolingual_multilength_cleaned.csv |
| clean-data | b720ffe3 | processed_data/noisy_vi_cleaned.csv |
| clean-data | b720ffe3 | processed_data/codeswitching_cleaned.csv, for authorized users only |
| src | e73d36a0 | monolingual_multilength_with_origin.csv |
| noisy-vi-data | 5d6b1029 | noisy_vi_with_origin.csv |

Copy the files by basename. The monolingual CSV can also be named `monolingual_cleaned.csv`. Supply only one name. The preprocessing module comes from the same clean-data revision. No raw corpora are needed. Tested with NumPy 2.3.5, SciPy 1.16.3, scikit-learn 1.7.2, pandas 3.0.1, Beautiful Soup 4.13.5 and emoji 2.16.0.

## Split and checks

- Match origin tables using the shared preprocessor on the origin side only. An unmatched sample stops the build. All 91 ambiguous matches retain every candidate in `origin_ids`. The first sorted ID is the representative. Use `split_group_id` for group membership.
- Mask contiguous Vietnamese mobile numbers in Vietnamese model text after matching origins. One training record was masked. The original input CSVs remain unchanged.
- Connect rows by shared origins or text normalized with NFC, whitespace folding and case folding. Count whitespace units containing a letter or digit for length bins.
- Stratify components by language, form and length with seed 42. Optimize whole-component counts using integer programming. Retry with two rows of slack if strict quotas fail. Validate the overall test count within five rows of the rounded target.
- The recorded split used strict quotas. All 18,849 rows were retained across 14,535 components. Training contains 15,079 rows and testing contains 3,770. The sets share no text keys, source IDs, group IDs, candidate origins or split group IDs.
- See [balance.csv](balance.csv) for language, noise, length and pair counts. [duplicates.csv](duplicates.csv) lists eight extra monolingual occurrences kept together with their matches and one excluded code-switching duplicate. The combined `full_dataset_cleaned.csv` is generated locally.

## Code-switching

The full local build creates `test_codeswitching.csv` with 3,752 de-en, 3,187 es-en and 2,717 vi-en records. The index maps `cs-NNNNNN` to the one-based record position in the cleaned input, excluding its header. Rebuild the index when that input changes.

Parse `tokens` and `token_labels` with `json.loads`. The source supplies whitespace-separated labels and no token column, so the loader splits cleaned text on whitespace. It preserves explicit tokens and source labels when provided. All lengths match. Filter on `both_languages_present=True` for an evaluation requiring both token languages. Eleven records only retain one language after cleaning. No labels were invented.

Keep code-switching text and annotations local. [VietMix terms](https://huggingface.co/datasets/razent/vietmix) restrict use to noncommercial research and prohibit redistribution. Obtain authorized access before using the full evaluation set. The local files may contain contact details. Review regenerated files before any publication.

## Attribution and terms

The split combines excerpts, cleaned text and noisy variants. Source terms apply separately to their respective contributions.

- See [data sources](../DATA_SOURCES.md) for WiLI-2018, Wikipedia revision links, ODbL and Tatoeba attribution. The [Tatoeba CSVs](../prepared/tatoeba) retain contributor names and sentence links under [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/).
- The teencode subset is adapted from [ViLexNorm](https://github.com/ngxtnhi/ViLexNorm), [EACL 2024 paper and authors](https://aclanthology.org/2024.eacl-long.85/). The adapted subset is shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Use this combined snapshot for noncommercial research.
