# stroke_seg package

Installable PyTorch Lightning project for 3D stroke segmentation.

**Full repository guide:** [../README.md](../README.md)

## Install

```bash
pip install -e .
```

## Scripts

| Script | Purpose |
|--------|---------|
| `scripts/train_proprietary_sweep.py` | 5-model size sweep |
| `scripts/train_proprietary_ablation.py` | 10-fold loss ablation |
| `scripts/train_isles_ablation.py` | ISLES FSD/DTS/DTF/TFS |
| `scripts/infer_metrics.py` | Metrics + causal CSVs |
| `scripts/infer_visual.py` | Threshold sweep + PNGs |

## Docs

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/TRAINING.md](docs/TRAINING.md)
- [docs/INFERENCE.md](docs/INFERENCE.md)
- [docs/DATASETS.md](docs/DATASETS.md)
- [configs/README.md](configs/README.md)
