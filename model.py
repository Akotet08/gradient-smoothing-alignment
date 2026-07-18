"""RecBole-compatible extraction of LightGCN + GSA + GALORE partition use."""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.random import choice
from sklearn.cluster import KMeans

from recbole.model.loss import BPRLoss, EmbLoss
from recbole.utils import InputType
from recbole_gnn.model.abstract_recommender import GeneralGraphRecommender


class LightGCNGSA(GeneralGraphRecommender):
    """The LightGCN-style path used inside GALORE, exposed as a RecBole model."""

    input_type = InputType.PAIRWISE

    def __init__(self, config, train_dataset):
        super().__init__(config, train_dataset)
        self.data = train_dataset
        self.emb_size = config["embedding_size"]
        self.n_layers = config["n_layers"]
        self.eps = config["eps"]
        self.reg_weight = config["reg_weight"]
        self.require_pow = config["require_pow"]
        self.split_strategy = config["split_strategy"]
        self.align_tau = config["align_tau"]
        self.ema_rho = max(0.0, min(1.0, float(config["ema_rho"])))
        self.split_update_interval = max(1, int(config["split_update_interval"]))
        self.degree_k_threshold = int(config["degree_k_threshold"])
        self.separation_rate = float(config["separation_rate"])
        self.drop_rate = float(config["drop_rate"])
        self.negative_mixup = bool(config["negative_mixup"])
        self.top_k = int(config["top_k_head_candidates"])
        self.edge_num = int(config["edge_num"])
        self.n_clusters = int(config["n_clusters"])

        self.embedding_dict = nn.ParameterDict({
            "user_emb": nn.Parameter(nn.init.xavier_uniform_(torch.empty(self.n_users, self.emb_size))),
            "item_emb": nn.Parameter(nn.init.xavier_uniform_(torch.empty(self.n_items, self.emb_size))),
        })
        self.sparse_norm_adj = self._original_normalized_adjacency().to(self.device)
        self.local_nor_adj = self.sparse_norm_adj
        self.mf_loss, self.reg_loss = BPRLoss(), EmbLoss()
        self.restore_user_e = self.restore_item_e = None

        self.register_buffer("item_alignment", torch.zeros(self.n_items))
        self._item_ema_initialized = False
        self._align_item_sum: Optional[torch.Tensor] = None
        self._align_item_cnt: Optional[torch.Tensor] = None
        self.current_epoch = -1
        self._finalized_epoch: Optional[int] = None

        self.item_degrees = np.array(
            [train_dataset.item_counter.get(i, 0) for i in range(self.n_items)], dtype=np.int64
        )
        self._initialize_degree_partition()
        self.sim_dict = self._compute_sim_dict()

    @property
    def user_embedding(self):
        return _EmbeddingView(self.embedding_dict["user_emb"])

    @property
    def item_embedding(self):
        return _EmbeddingView(self.embedding_dict["item_emb"])

    def begin_epoch(self, epoch_idx):
        """Called by GSA trainer before the first batch of each epoch."""
        self.current_epoch = int(epoch_idx)
        self._finalized_epoch = None
        self._align_item_sum = torch.zeros(self.n_items, device=self.device)
        self._align_item_cnt = torch.zeros(self.n_items, dtype=torch.long, device=self.device)
        self.local_nor_adj = self._graph_add_edge()

    @torch.no_grad()
    def finalize_gsa_epoch(self):
        """Finalize alignment, then refresh the partition for the next epoch."""
        if self._finalized_epoch == self.current_epoch:
            return
        valid = self._align_item_cnt > 0
        if valid.any():
            current = self._align_item_sum / self._align_item_cnt.clamp_min(1).float()
            if not self._item_ema_initialized or self.ema_rho >= 1.0:
                self.item_alignment[valid] = current[valid]
                self._item_ema_initialized = True
            else:
                self.item_alignment[valid] = (
                    (1.0 - self.ema_rho) * self.item_alignment[valid]
                    + self.ema_rho * current[valid]
                )
        completed_epochs = self.current_epoch + 1
        if self.split_strategy == "tau" and completed_epochs % self.split_update_interval == 0:
            self.popular_item_list = torch.where(
                self.item_alignment <= self.align_tau
            )[0].cpu().tolist()
            self.sim_dict = self._compute_sim_dict()
        self._finalized_epoch = self.current_epoch

    # Alias retained for compatibility with the repository's snapshot hooks.
    finalize_item_diagnostics = finalize_gsa_epoch

    def forward(self, adjacency=None):
        adjacency = self.local_nor_adj if adjacency is None else adjacency
        embeddings = torch.cat(
            [self.embedding_dict["user_emb"], self.embedding_dict["item_emb"]], dim=0
        )
        layers = []
        for _ in range(self.n_layers):
            embeddings = torch.sparse.mm(adjacency, embeddings)
            layers.append(embeddings)
        final = torch.stack(layers, dim=1).mean(dim=1)
        return torch.split(final, [self.n_users, self.n_items])

    def calculate_loss(self, interaction):
        self.restore_user_e = self.restore_item_e = None
        user = interaction[self.USER_ID]
        pos_item = interaction[self.ITEM_ID]
        neg_item = interaction[self.NEG_ITEM_ID]
        user_all, item_all = self.forward()
        u, pos, neg = user_all[user], item_all[pos_item], item_all[neg_item]
        if self.negative_mixup:
            mix = torch.rand((len(user), 1), device=self.device) * 0.5
            neg = (1.0 - mix) * neg + mix * pos
        pos_scores = (u * pos).sum(dim=1)
        neg_scores = (u * neg).sum(dim=1)
        mf_loss = self.mf_loss(pos_scores, neg_scores)
        reg_loss = self.reg_loss(u, pos, require_pow=self.require_pow)
        loss = mf_loss + self.reg_weight * reg_loss

        # Exact diagnostic path from GALORE.calculate_loss.
        with torch.no_grad():
            ego = torch.cat(
                [self.embedding_dict["user_emb"], self.embedding_dict["item_emb"]], dim=0
            )
            smoothing_delta = torch.sparse.mm(self.sparse_norm_adj, ego) - ego
            _, item_delta = torch.split(smoothing_delta, [self.n_users, self.n_items])
            coefficient = torch.sigmoid(neg_scores - pos_scores) / len(user)
            pos_grad = -coefficient.unsqueeze(1) * u
            neg_grad = coefficient.unsqueeze(1) * u
            self._accumulate(pos_item, F.cosine_similarity(pos_grad, item_delta[pos_item], dim=1))
            self._accumulate(neg_item, F.cosine_similarity(neg_grad, item_delta[neg_item], dim=1))
        return loss

    def _accumulate(self, item_idx, alignment):
        self._align_item_sum.index_add_(0, item_idx, alignment.detach())
        self._align_item_cnt.index_add_(0, item_idx, torch.ones_like(item_idx))

    def _initialize_degree_partition(self):
        if self.degree_k_threshold > 0:
            head = np.flatnonzero(self.item_degrees >= self.degree_k_threshold)
        else:
            count = int(0.2 * len(self.data.item_counter))
            head = np.argsort(-self.item_degrees, kind="stable")[:count]
        self.popular_item_list = head.tolist()

    def _compute_sim_dict(self):
        edge_idx, _ = self.data.get_bipartite_inter_mat(row="user", row_norm=False)
        users = edge_idx[0].cpu().numpy()
        items = edge_idx[1].cpu().numpy()
        interaction = sp.csr_matrix(
            (np.ones(len(users)), (users, items)), shape=(self.n_users, self.n_items)
        )
        item_sim = interaction.T @ interaction
        head = np.asarray(self.popular_item_list, dtype=np.int64)
        if len(head) == 0:
            return {}
        tail = np.asarray([i for i in range(self.n_items) if i not in set(head)], dtype=np.int64)
        if len(tail) == 0:
            return {}
        scores = item_sim[tail][:, head].toarray()
        result = {}
        for row, tail_item in enumerate(tail):
            order = np.argsort(scores[row])[-self.top_k :][::-1]
            candidates = [int(head[j]) for j in order if scores[row, j] > 0]
            if candidates:
                result[int(tail_item)] = candidates
        return result

    def _graph_add_edge(self):
        edge_idx, _ = self.data.get_bipartite_inter_mat(row="user", row_norm=True)
        users = edge_idx[0].cpu().numpy().astype(int)
        items = edge_idx[1].cpu().numpy().astype(int)
        keep = choice(len(users), max(1, int(len(users) * (1.0 - self.drop_rate))), replace=False)
        row = users[keep]
        col = items[keep] + self.n_users

        clusters = KMeans(
            n_clusters=min(self.n_clusters, self.n_items), random_state=0, n_init=10
        ).fit_predict(self.embedding_dict["item_emb"].detach().cpu().numpy())
        added_left, added_right = [], []
        for tail, candidates in self.sim_dict.items():
            limit = min(self.edge_num, len(candidates))
            if limit:
                head = candidates[np.random.randint(limit)]
                if clusters[tail] == clusters[head]:
                    added_left.append(tail + self.n_users)
                    added_right.append(head + self.n_users)
        row = np.concatenate([row, np.asarray(added_left, dtype=np.int64)])
        col = np.concatenate([col, np.asarray(added_right, dtype=np.int64)])
        values = np.ones(len(row), dtype=np.float32)
        size = self.n_users + self.n_items
        adjacency = sp.csr_matrix((values, (row, col)), shape=(size, size))
        adjacency = adjacency + adjacency.T
        degree = np.asarray(adjacency.sum(1)).flatten()
        inv = np.power(degree + self.eps, -0.5)
        inv[np.isinf(inv)] = 0.0
        normalized = sp.diags(inv) @ adjacency @ sp.diags(inv)
        return _to_torch_sparse(normalized).to(self.device)

    def _original_normalized_adjacency(self):
        edge_idx, _ = self.data.get_norm_adj_mat(enable_sparse=False)
        row, col = edge_idx[0], edge_idx[1]
        values = np.ones(edge_idx.shape[1], dtype=np.float32)
        size = self.n_users + self.n_items
        adjacency = sp.csr_matrix((values, (row, col)), shape=(size, size))
        adjacency = adjacency + adjacency.T
        degree = np.asarray(adjacency.sum(1)).flatten()
        inv = np.power(degree + self.eps, -0.5)
        inv[np.isinf(inv)] = 0.0
        return _to_torch_sparse(sp.diags(inv) @ adjacency @ sp.diags(inv))

    def predict(self, interaction):
        user_all, item_all = self.forward(self.sparse_norm_adj)
        return (user_all[interaction[self.USER_ID]] * item_all[interaction[self.ITEM_ID]]).sum(1)

    def full_sort_predict(self, interaction):
        if self.restore_user_e is None:
            self.restore_user_e, self.restore_item_e = self.forward(self.sparse_norm_adj)
        scores = self.restore_user_e[interaction[self.USER_ID]] @ self.restore_item_e.T
        return scores.view(-1)


class _EmbeddingView:
    def __init__(self, weight):
        self.weight = weight


def _to_torch_sparse(matrix):
    coo = matrix.tocoo()
    indices = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    values = torch.tensor(coo.data, dtype=torch.float)
    return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce()
