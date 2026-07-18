# Gradient–Smoothing Alignment for LightGCN/GALORE

This directory is a small, RecBole-compatible extraction of the implementation
used in `recbole_gnn/model/general_recommender/galore.py`. It retains the path

```text
LightGCN-style propagation -> GSA statistics -> head/tail partition
                           -> GALORE tail-to-head graph augmentation
```

It is not a standalone training program. RecBole continues to own dataset
loading, negative sampling, optimization, validation, checkpointing, and
evaluation.

## Files

- `model.py`: a `GeneralGraphRecommender` implementing the LightGCN-style
  GALORE forward pass, BPR loss, GSA computation, degree/tau partitioning,
  candidate recomputation, and graph augmentation.
- `trainer.py`: a minimal copy of the repository's RecBole training loop with
  explicit `begin_epoch` and `finalize_gsa_epoch` calls.
- `config.yaml`: the necessary Book-Crossing GALORE/RecBole fields copied from
  the experiment configuration, with only fields used by this extraction added.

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

## Alignment computation

Let `E` be the concatenated layer-0 user/item embeddings and `P` the symmetric
normalized adjacency of the original interaction graph. The smoothing direction
is

```text
delta = P @ E - E
```

For each BPR triple, the same analytical diagnostic gradients used in GALORE
are computed:

```text
c     = sigmoid(score_neg - score_pos) / batch_size
g_pos = -c * propagated_user_embedding
g_neg = +c * propagated_user_embedding

a_pos = cosine(g_pos, delta[pos_item])
a_neg = cosine(g_neg, delta[neg_item])
```

Positive and sampled-negative observations are accumulated with `index_add_`.
The trainer finalizes them after the last batch of the epoch. Repeated item
observations are averaged, and optional EMA smoothing is

```text
new = (1 - ema_rho) * old + ema_rho * current
```

`ema_rho` is therefore the update rate, not the decay.

## Partition and GALORE consumption

The first epoch uses the degree partition because alignment has not yet been
observed. The two retained strategies match the repository:

- `split_strategy: degree`: `degree_k_threshold > 0` selects items at or above
  the threshold as head; otherwise the highest-degree 20% are head.
- `split_strategy: tau`: items with `item_alignment <= align_tau` are head and
  items above the threshold are tail.

After each configured refresh epoch, the completed alignment statistics update
`popular_item_list`. GALORE then recomputes tail-to-head candidates from
item co-interaction similarity `R.T @ R`. The next epoch's graph construction
uses those candidates for cluster-matched tail-to-head item edges.

The active GALORE edge-retention probabilities are not alignment based. GSA
changes the partition and consequently the candidate dictionary and added
edges. This distinction is preserved here.

## Fidelity notes

- The model consumes RecBole `Interaction` batches and standard `USER_ID`,
  `ITEM_ID`, and `NEG_ITEM_ID` fields.
- The forward pass averages propagated layers 1 through L, as GALORE does; it
  does not average the layer-0 embedding as the standalone LightGCN class does.
- Alignment smoothing uses the original graph and layer-0 embeddings even when
  recommendation training uses the augmented graph.
- Negative mixup remains enabled by configuration because it is active in the
  original GALORE training path.
- The trainer updates the partition only after all batches in the epoch, so the
  resulting partition is consumed by the following epoch.
