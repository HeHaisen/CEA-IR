# Contributing

Install the development dependencies and run the CPU suite from the repository root.

```sh
python -m pip install -e '.[dev]'
OMP_NUM_THREADS=2 python -m pytest -q
```

| Change | Code and verification |
| --- | --- |
| CEA factor generation or assembly | Edit `src/cea_ir/models/adapter.py`. Test the factorized update against a dense reference, including gradients. |
| Backbone or scale | Edit `models/blocks.py` or `models/network.py` under `src/cea_ir/`. Check both scales and verify that a saved model reloads with identical outputs. |
| Dataset | Add the pairing and split rules in `data/benchmarks.py`. Keep pixel transforms in `data/dataset.py`. Test one real pair and document the layout. |
| Optimization | Edit `objectives.py`, `train.py` or a recipe. Keep checkpoint writing in `checkpoints.py`. Test interruptions at an epoch boundary. |
| Metrics and inference | Keep shared padding and unpadding in `inference.py`. Describe metric changes in `docs/training.md` and verify the affected evaluation protocol. |

Submit focused changes on a feature branch. In a pull request, identify the
affected recipe or command, list the checks run, and describe any change in training or inference behavior. Keep datasets, model weights and run
artifacts outside version control.
