# Assay-Aware BindingDB

Official code repository for **Assay-Aware BindingDB**, a large-scale structured experimental-context augmentation of BindingDB paired with a leakage-aware benchmark and context-conditioned binding affinity prediction framework.

- **Dataset (Hugging Face):** [`AustinApple/Assay-Aware-BindingDB`](https://huggingface.co/datasets/AustinApple/Assay-Aware-BindingDB)
- **Coverage:** **266,560** protein--ligand entries across **8,968** unique publications (**1,890** targets, **129,632** compounds) spanning four major binding assay types: **ITC**, **SPR**, **RBA**, and **FPA**.

## Dataset Composition

| Assay | Records (Retained) | Unique PMIDs | Targets | Compounds | $K_d$ | $K_i$ | $\mathrm{IC}_{50}$ | Schema Leaf Fields |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ITC** | 2,798 | 524 | 359 | 1,944 | 2,798 | — | — | 20 |
| **SPR** | 6,500 | 835 | 567 | 4,658 | 6,500 | — | — | 22 |
| **RBA** | 229,326 | 6,682 | 933 | 106,846 | — | 166,585 | 62,741 | 38 |
| **FPA** | 27,936 | 1,182 | 465 | 17,162 | 2,919 | 7,436 | 17,581 | 54 |
| **Unique total** | **266,560** | **8,968** | **1,890** | **129,632** | **12,217** | **174,021** | **80,322** | — |

> **Data Availability & Copyright Notice:** The public Hugging Face release provides structured assay metadata indexed by BindingDB `reactant_set_id` and `pmid`. Verbatim evidence passages from original publications are excluded from the public release to respect publisher copyright and licensing restrictions. Users can reconstruct the complete binding affinity table by joining `reactant_set_id` with BindingDB version `202601` using `data/reconstruct_bindingdb.py`.

## Repository Structure

```text
Assay-Aware-BindingDB/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/                       # Download, BindingDB join, preprocessing, and paper+protein splits
│   ├── download_dataset.py
│   ├── reconstruct_bindingdb.py
│   ├── preprocess.py
│   └── splits/
├── extraction/                 # Schemas, prompts, schema validation, and extraction-quality evaluation
│   ├── schemas/                # Assay-specific JSON schemas (itc, spr, rba, fpa)
│   ├── prompts/                # Stage 1 evidence, Stage 2 JSON synthesis, and LLM judge prompts
│   ├── validate_schema.py
│   └── evaluate_extraction.py
├── features/                   # Boltz-2 vectors, Qwen3 embeddings, numeric parsing, and field redaction
│   ├── extract_boltz2.py
│   ├── encode_protocol.py
│   ├── parse_numeric.py
│   └── redact.py
├── models/                     # Cross-attention assay-conditioned model and Protocol-only baseline
│   ├── assay_aware.py
│   └── protocol_baseline.py
├── configs/                    # Per-assay model, feature, redaction, and training configs
│   ├── itc.yaml
│   ├── spr.yaml
│   ├── rba.yaml
│   └── fpa.yaml
├── evaluation/                 # Weighted metrics, PMID-cluster bootstrap, shuffle control, summaries
│   ├── metrics.py
│   ├── bootstrap.py
│   ├── shuffle_control.py
│   └── summarize_results.py
├── train.py                    # Train Full, Molecular (Mol.), or Protocol (Prot.) models across splits
├── predict.py                  # Run inference with trained checkpoints
└── examples/
    └── quickstart.ipynb
```

## Installation

```bash
git clone https://github.com/AustinApple/Assay-Aware-BindingDB.git
cd Assay-Aware-BindingDB
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Optional dependencies:**
> - Extracting frozen molecular representations requires installing [Boltz-2](https://github.com/jwohlwend/boltz).
> - Running local protocol text embedding uses `Qwen/Qwen3-Embedding-8B` via `sentence-transformers` (GPU recommended).

## Quickstart

### 1. Download Assay-Aware BindingDB from Hugging Face

```bash
python data/download_dataset.py --out-dir data/raw --assays itc spr rba fpa
```

### 2. Reconstruct Full Records with BindingDB (`202601`)

Download `BindingDB_All.tsv`, `BindingDB_rsid_eaids.tsv`, and `BindingDB_Assays.tsv` from BindingDB (`202601`), then join on `reactant_set_id`:

```bash
python data/reconstruct_bindingdb.py \
  --hf-dir data/raw \
  --bindingdb-tsv /path/to/BindingDB_All.tsv \
  --rsid-eaids-tsv /path/to/BindingDB_rsid_eaids.tsv \
  --assays-tsv /path/to/BindingDB_Assays.tsv \
  --out-dir data/reconstructed
```

### 3. Preprocess Cohorts & Build Paper- and Protein-Disjoint Splits

```bash
python data/preprocess.py \
  --input-dir data/reconstructed \
  --out-dir data/processed \
  --splits-dir data/splits \
  --seeds 0 1 2 3 4 5 6 7 8 9
```

### 4. Extract Frozen 128-d Boltz-2 Representations (`boltz2_g.npy`)

Training `Full` and `Mol.` requires the frozen 128-dimensional pair-pooled embedding `g` captured immediately before `AffinityModule.affinity_heads.affinity_out_mlp` in [Boltz-2](https://github.com/jwohlwend/boltz):

```bash
# 4a. Generate per-complex Boltz-2 YAML inputs
python features/extract_boltz2.py \
  --mode prepare \
  --cohort data/processed/spr/cohort.csv \
  --records data/reconstructed/spr.jsonl \
  --yaml-dir data/boltz2_inputs/spr

# 4b. Run Boltz-2 structure/affinity inference saving affinity_module_inputs, then extract 128-d `g` via forward pre-hook
python features/extract_boltz2.py \
  --mode extract \
  --boltz-results-dir /path/to/boltz_results_spr \
  --checkpoint /path/to/boltz2_aff.ckpt \
  --embed-dir data/boltz2_embeddings/spr

# 4c. Align per-record `g` vectors with cohort.csv -> data/processed/spr/boltz2_g.npy
python features/extract_boltz2.py \
  --mode collect \
  --cohort data/processed/spr/cohort.csv \
  --embed-dir data/boltz2_embeddings/spr \
  --out-npy data/processed/spr/boltz2_g.npy
```

> **Direct online hook:** Instead of saving intermediate `affinity_module_inputs`, you can import `capture_g_from_affinity_module` from `features/extract_boltz2.py` (or attach a PyTorch `register_forward_pre_hook` to `affinity_heads.affinity_out_mlp`) directly inside a Boltz-2 inference run.

### 5. Redact, Parse Numerics, and Encode Protocol Embeddings

```bash
# Structured protocol features (redacted per Table S6)
python features/encode_protocol.py \
  --config configs/spr.yaml \
  --cohort data/processed/spr/cohort.csv \
  --records data/reconstructed/spr.jsonl \
  --out-dir data/processed/spr \
  --redact

# Optional: BindingDB native one-line DESCRIPTION baseline (Table S11; use --oneliner-redactor llm for Qwen3.5-27B redaction or --no-redact for unredacted)
python features/encode_protocol.py \
  --config configs/spr.yaml \
  --cohort data/processed/spr/cohort.csv \
  --records data/reconstructed/spr.jsonl \
  --out-dir data/processed/spr_oneliner_redacted \
  --oneliner \
  --redact \
  --oneliner-redactor rules
```

### 6. Train & Evaluate

```bash
# Train Full (context-conditioned) and Molecular baseline across all 10 seeds
python train.py --config configs/spr.yaml --data-dir data/processed/spr --splits-dir data/splits --out-dir runs/spr --variant full --seeds 0 1 2 3 4 5 6 7 8 9
python train.py --config configs/spr.yaml --data-dir data/processed/spr --splits-dir data/splits --out-dir runs/spr --variant mol  --seeds 0 1 2 3 4 5 6 7 8 9

# One-liner baseline (copy aligned Boltz-2 embeddings; train.py automatically sets --token-dropout 0.0 when oneliner_mode=true, matching Table S11)
cp data/processed/spr/boltz2_g.npy data/processed/spr_oneliner_redacted/boltz2_g.npy
python train.py --config configs/spr.yaml --data-dir data/processed/spr_oneliner_redacted --splits-dir data/splits --out-dir runs/spr_oneliner --variant full --seeds 0 1 2 3 4 5 6 7 8 9

# Paired PMID-cluster bootstrap (Algorithm S1, N_b = 2,000)
python evaluation/summarize_results.py \
  --preds-a runs/spr/full \
  --preds-b runs/spr/mol \
  --n-boot 2000

# SPR paper-level test-time protocol-shuffling negative control
python evaluation/shuffle_control.py \
  --config configs/spr.yaml \
  --data-dir data/processed/spr \
  --splits-dir data/splits \
  --ckpt-dir runs/spr/full \
  --n-perms 20
```

## Dataset Versioning

The Hugging Face dataset (`AustinApple/Assay-Aware-BindingDB`) tracks two key revisions:

- **Manuscript benchmark snapshot (`16fdb4cfc2549de1164330abdb4603a198c93bfc`):** Exact 266,560-record corpus used to generate the reported modeling results in the manuscript and Supporting Information. Retrieve it with:
  ```bash
  python data/download_dataset.py --out-dir data/raw --assays itc spr rba fpa --revision 16fdb4cfc2549de1164330abdb4603a198c93bfc
  ```
- **Current `main` release (`9152bbaf61b3bdb91210121b831669c5b0273584`):** Applies release-only normalizations while preserving all 266,560 records and 8,968 unique PMIDs:
  - `9d60098`: condensed 236 sentence-like or quoted free-text strings across 3,762 field values (1.4% of rows) into telegraphic factual phrases to minimize publisher copyright exposure.
  - `9152bba`: restored `"Nikolovska-Coleska equation"` on 2 FPA records (`reactant_set_id` `58538`, `58539`; redacted in Table S6) for 100% Draft-7 JSON schema compliance across all 266,560 records.

Because protocol embeddings encode the full structured description text, users seeking exact bit-for-bit reproduction of reported embeddings should pin `--revision 16fdb4cfc2549de1164330abdb4603a198c93bfc`.

## License

This repository's code is released under the [MIT License](LICENSE). Underlying BindingDB data and referenced publications remain subject to their respective licenses.
