"""Minimal copy of the repository's RecBole trainer with GSA epoch hooks."""

import torch
from torch.nn.utils.clip_grad import clip_grad_norm_
from tqdm import tqdm

from recbole.trainer import Trainer
from recbole.utils import get_gpu_usage, set_color


class LightGCNGSATrainer(Trainer):
    """Standard RecBole optimization plus the original GSA epoch lifecycle."""

    def _train_epoch(self, train_data, epoch_idx, loss_func=None, show_progress=False):
        self.model.train()
        self.model.begin_epoch(epoch_idx)
        loss_func = loss_func or self.model.calculate_loss
        total_loss = None
        iter_data = (
            tqdm(
                train_data,
                total=len(train_data),
                ncols=100,
                desc=set_color(f"Train {epoch_idx:>5}", "pink"),
            )
            if show_progress
            else train_data
        )

        for interaction in iter_data:
            interaction = interaction.to(self.device)
            self.optimizer.zero_grad()
            losses = loss_func(interaction)
            if isinstance(losses, tuple):
                loss = sum(losses)
                values = tuple(part.item() for part in losses)
                total_loss = values if total_loss is None else tuple(map(sum, zip(total_loss, values)))
            else:
                loss = losses
                total_loss = loss.item() if total_loss is None else total_loss + loss.item()
            self._check_nan(loss)
            loss.backward()
            if self.clip_grad_norm:
                clip_grad_norm_(self.model.parameters(), **self.clip_grad_norm)
            self.optimizer.step()
            if self.gpu_available and show_progress:
                iter_data.set_postfix_str(
                    set_color("GPU RAM: " + get_gpu_usage(self.device), "yellow")
                )

        # The completed epoch's alignment creates the partition used next epoch.
        self.model.finalize_gsa_epoch()
        return total_loss
