# open-world-ids-conformal

Code and results of the article *Open-World Network Intrusion Detection with Conformal Novelty Detection and Drift-Adaptive Learning*.

The study combines leave-attack-family-out evaluation, conformal novelty detection with a controlled false-positive rate, and label-efficient updating on day-ordered traffic.

## Contents

| Path | Content |
|---|---|
| `src/owids/` | loaders, models, conformal layer, leave-family-out and stream experiments, command line |
| `configs/experiments.yaml` | experimental parameters |
| `scripts/` | aggregation, diagnostics and figures |
| `results/tables/` | aggregated tables |
| `docs/RESULTS.md` | trace of the reported values |

## Installation

```
pip install -r requirements.txt
PYTHONPATH=src python -m pytest -q tests
```

## Data

No dataset is redistributed here. Obtain the data from the owners, under their own terms:

- improved CIC-IDS2017 and CSE-CIC-IDS2018 (https://intrusion-detection.distrinet-research.be/CNS2022/)
- UNSW-NB15 (https://research.unsw.edu.au/projects/unsw-nb15-dataset)

## Use

```
export PYTHONPATH=src DATA_DIR=data
python -m owids.cli lofo:synthetic:0 --out /tmp/o --fast      # smoke test on synthetic data
python -m owids.cli lofo:cic2017:0,1,2,3,4 --out out
python -m owids.cli stream:cic2017:0,1,2,3,4 --out out
```

## Archive

Trained models and run outputs are held on Zenodo under the reserved DOI 10.5281/zenodo.25410313. The record is restricted until the article is published.

## Notes on provenance

This is a cleaned release of the development repository. Commit and branch identifiers in the documents and result files (for example `r/<run>`) refer to that repository, and the dates of any pre-registered plan rest on its history. Working notes, job-control scripts and upload scripts were removed, and result uploads were replaced by local storage. The methods and the reported results were not changed.

## Licence

The code is released under the MIT licence (see `LICENSE`). Datasets and third-party pretrained models keep their own licences.
