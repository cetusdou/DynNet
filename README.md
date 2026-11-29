# DynNet

Code and selected data for [Dou et al., *Nature Communications* (2026)](https://doi.org/10.1038/s41467-026-73257-z).

With advances in artificial intelligence tools, we used AI assistance to organize and improve the DynNet code package.

## Installation

```bash
pip install -r requirements.txt
```

## Contents

- `models/`: DynNet models and released checkpoints
- `train/`: training functions and losses
- `utils/`: simulation and initialization utilities
- `data/`: datasets used in the study
- `example/`: analysis notebooks and a MISA checkpoint check

Run Python from the repository root to import the modules. A quick local check is available with:

```bash
python -m unittest discover -s tests
python -m example.misa_checkpoint_check
```

## Contact

- Advisor and corresponding author: Chunhe Li (<chunheli@fudan.edu.cn>)
- First author: Jingyu Dou (<doujingyu17@gmail.com>)
