# Gradient–Smoothing Alignment for LightGCN

This directory is a small, RecBole-compatible implementation of
gradient–smoothing alignment for LightGCN. It retains the path

```text
LightGCN-style propagation -> GSA statistics -> head/tail partition
                           -> tail-to-head graph augmentation
```

It is not a standalone training program. RecBole continues to own dataset
loading, negative sampling, optimization, validation, checkpointing, and
evaluation.

The underlying framework is [RUCAIBox/RecBole-GNN](https://github.com/RUCAIBox/RecBole-GNN).

## Files

- `model.py`: a `GeneralGraphRecommender` implementing the LightGCN-style
  forward pass, BPR loss, GSA computation, degree/tau partitioning,
  candidate recomputation, and graph augmentation.
- `trainer.py`: a minimal copy of the repository's RecBole training loop with
  explicit `begin_epoch` and `finalize_gsa_epoch` calls.
- `config.yaml`: the necessary Book-Crossing GSA/RecBole fields, with only
  fields used by this implementation retained.

## Use inside the existing framework

The classes can be passed directly to the repository's existing configuration
and data preparation functions:

```python
from GSA import LightGCNGSA, LightGCNGSATrainer
from recbole_gnn.config import Config
from recbole_gnn.utils import create_dataset, data_preparation

config = Config(
    model=LightGCNGSA,
    dataset="book-crossing",
    config_file_list=["GSA/config.yaml"],
)
dataset = create_dataset(config)
train_data, valid_data, test_data = data_preparation(config, dataset)

model = LightGCNGSA(config, train_data.dataset).to(config["device"])
trainer = LightGCNGSATrainer(config, model)
trainer.fit(train_data, valid_data, saved=True, show_progress=config["show_progress"])
trainer.evaluate(test_data, load_best_model=True, show_progress=config["show_progress"])
```

For name-based discovery instead, place `model.py` at
`recbole_gnn/model/general_recommender/lightgcngsa.py` and export or copy
`LightGCNGSATrainer` into `recbole_gnn/trainer.py`. No model or trainer logic
needs to change.

## Fidelity notes

- The model consumes RecBole `Interaction` batches and standard `USER_ID`,
  `ITEM_ID`, and `NEG_ITEM_ID` fields.
- Negative mixup remains configurable and is enabled in the supplied setting.
- The trainer updates the partition only after all batches in the epoch, so the
  resulting partition is consumed by the following epoch.
