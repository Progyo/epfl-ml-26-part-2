"""IBM Tiny Time Mixer (TTM-R2) as evaluated in Liu et al., "Time-Series Foundation Models for ISP Traffic
Forecasting" (arXiv:2511.17529): univariate per series, zero-shot, or few-shot fine-tuning of the head. The model
and its loading come from IBM's official package, https://github.com/ibm-granite/granite-tsfm; the few-shot loop
follows the paper's settings.

Every cell of an OD matrix is one series; on a link matrix only the link cells are (the others forecast 0).

Needs granite-tsfm (`tsfm_public`), which pins torch<2.12. Run with `venv/ttm/bin/python`: that venv layers
granite-tsfm (installed with --no-deps) on top of the ml_epfl packages (see experiments/prototypes/README.md).

Paper settings: per-series min-max scaling fit on train; few-shot = AdamW, OneCycle, at most 10 epochs with patience
3, batch 64, on 10/30/50% of the training windows with the backbone frozen (``finetune_fraction``). `get_model` picks
the released TTM whose context and horizon fit the request; TTM-R2 needs at least 52 context steps. Some released
variants are tuned with a resolution prefix and need the data frequency, given as ``freq`` (e.g. "5min", "15min").

Memory: training rows are (window start, series) pairs gathered per batch from the scaled series, never
materialized. The fraction of training windows is capped at ``max_train_rows`` rows (default 100k), a deviation from
the paper's plain percentages.
"""

from __future__ import annotations

import time

import numpy as np

from ntf.model.base import ForecastingModel
from ntf.model.utils import SeriesScaler, default_device, scatter_rows, select_rows, series_index


def available() -> bool:
    from importlib.util import find_spec

    return find_spec("tsfm_public") is not None


class TTMForecastingModel(ForecastingModel):
    """TTM-R2 zero-shot, or few-shot (``finetune_fraction=0.1`` as in the paper's ``ttm_fewshot``)."""

    def __init__(self, context_length: int = 512, steps: int = 1, *,
                 model_path: str = "ibm-granite/granite-timeseries-ttm-r2", finetune_fraction: float | None = None,
                 max_train_rows: int = 100_000, freq: str = "5min", scaler: str = "minmax", lr: float = 1e-3,
                 batch_size: int = 64, max_epochs: int = 10, patience: int = 3, max_steps: int | None = None,
                 max_val_rows: int = 1024, chunk_rows: int = 4096, device: str | None = None, seed: int = 42,
                 verbose: bool = True):
        super().__init__(context_length, steps)
        if finetune_fraction is not None and not 0 < finetune_fraction <= 1:
            raise ValueError("finetune_fraction must be in (0, 1].")
        self.model_path, self.finetune_fraction, self.max_train_rows = model_path, finetune_fraction, max_train_rows
        self.freq = freq
        self.scaler = SeriesScaler(scaler)
        self.lr, self.batch_size, self.max_epochs, self.patience = lr, batch_size, max_epochs, patience
        self.max_steps, self.max_val_rows, self.chunk_rows = max_steps, max_val_rows, chunk_rows
        self.device, self.seed, self.verbose = device or default_device(), seed, verbose
        self.model = None
        self.model_context = self.model_horizon = None
        self.freq_token: int | None = None
        self.index: np.ndarray | None = None  # flat indices of the forecast series
        self.train_seconds = 0.0

    # ---------------------------------------------------------------------------------------------- training

    def _train(self, train: np.ndarray, val: np.ndarray) -> None:
        if not available():
            raise ImportError("TTM needs granite-tsfm; run with venv/ttm/bin/python (see experiments/prototypes).")
        import torch
        from tsfm_public.toolkit.get_model import get_model
        from tsfm_public.toolkit.time_series_preprocessor import DEFAULT_FREQUENCY_MAPPING

        torch.manual_seed(self.seed)
        self.index = series_index(len(self.graph.nodes), self.graph.link_mask)
        self.scaler.fit(train)
        self.model = get_model(self.model_path, context_length=self.context_length, prediction_length=self.steps)
        self.model_context = int(self.model.config.context_length)
        self.model_horizon = int(self.model.config.prediction_length)
        if self.model_context > self.context_length or self.model_horizon < self.steps:
            raise ValueError(f"No TTM fits context {self.context_length} and {self.steps} steps "
                             f"(got context {self.model_context}, horizon {self.model_horizon}).")
        if getattr(self.model.config, "resolution_prefix_tuning", False):
            self.freq_token = DEFAULT_FREQUENCY_MAPPING.get(self.freq, DEFAULT_FREQUENCY_MAPPING["oov"])
            if self.verbose:
                print(f"  [ttm] frequency-tuned model: freq {self.freq!r} -> token {self.freq_token}")
        self.model.to(self.device).eval()
        if self.finetune_fraction:
            self._finetune(train, val)

    def _forward(self, past, future=None, mask=None):
        import torch

        extra = {}
        if self.freq_token is not None:
            extra["freq_token"] = torch.full((len(past),), self.freq_token, dtype=torch.long, device=self.device)
        if mask is not None:
            extra["past_observed_mask"] = mask
        if future is not None:
            extra["future_values"] = future
        return self.model(past_values=past, **extra)

    def _sampler(self, values: np.ndarray, n_rows: int, rng):
        """Scaled (T, S) float32 series plus sampled (window start, series) pairs; no window is copied."""
        scaled = self.scaler.transform(values).reshape(len(values), -1)[:, self.index].astype(np.float32)
        starts = np.arange(self.model_context, len(values) - self.steps + 1)
        total = len(starts) * scaled.shape[1]
        picks = rng.choice(total, size=min(n_rows, total), replace=False)
        return scaled, starts[picks // scaled.shape[1]], picks % scaled.shape[1]

    def _batch(self, scaled, starts, columns):
        """(b, context + steps) rows for the given pairs, dropping rows with gaps."""
        rows = scaled[starts[:, None] + np.arange(-self.model_context, self.steps), columns[:, None]]
        return rows[np.isfinite(rows).all(axis=1)]

    def _finetune(self, train: np.ndarray, val: np.ndarray | None) -> None:
        import torch

        rng = np.random.default_rng(self.seed)
        n_windows = (len(train) - self.model_context - self.steps + 1) * len(self.index)
        n_rows = min(self.max_train_rows, max(1, int(self.finetune_fraction * n_windows)))
        scaled, starts, columns = self._sampler(train, n_rows, rng)
        validation = self._sampler(val, self.max_val_rows, rng) if val is not None else None
        for p in self.model.backbone.parameters():
            p.requires_grad = False
        optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=self.lr)
        steps_per_epoch = -(-len(starts) // self.batch_size)
        total_steps = int(min(self.max_steps or np.inf, steps_per_epoch * self.max_epochs))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=self.lr, total_steps=total_steps)
        if self.verbose:
            print(f"  [ttm] few-shot: {len(starts):,} training rows ({self.finetune_fraction:.0%} of {n_windows:,}, "
                  f"cap {self.max_train_rows:,}), {total_steps} steps")
        best, best_state, stale, steps = np.inf, None, 0, 0
        started = time.perf_counter()
        for epoch in range(self.max_epochs):
            self.model.train()
            order = rng.permutation(len(starts))
            for begin in range(0, len(order), self.batch_size):
                pick = order[begin: begin + self.batch_size]
                rows = self._batch(scaled, starts[pick], columns[pick])
                if not len(rows):
                    continue
                batch = torch.as_tensor(rows, device=self.device)
                out = self._forward(batch[:, : self.model_context, None], batch[:, self.model_context:, None])
                optimizer.zero_grad(set_to_none=True)
                out.loss.backward()
                optimizer.step()
                scheduler.step()
                steps += 1
                if steps >= total_steps:
                    break
            loss = self._val_loss(*validation) if validation is not None else None
            if self.verbose:
                print(f"  [ttm] epoch {epoch + 1}: {steps} steps" + (f", val {loss:.4g}" if loss is not None else ""))
            if loss is not None:
                if loss < best:
                    best, stale = loss, 0
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                else:
                    stale += 1
                if stale >= self.patience:
                    break
            if steps >= total_steps:
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        self.train_seconds = time.perf_counter() - started

    def _val_loss(self, scaled, starts, columns) -> float:
        import torch

        self.model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for begin in range(0, len(starts), 512):
                rows = self._batch(scaled, starts[begin: begin + 512], columns[begin: begin + 512])
                if not len(rows):
                    continue
                batch = torch.as_tensor(rows, device=self.device)
                pred = self._forward(batch[:, : self.model_context, None]).prediction_outputs[:, : self.steps, 0]
                total += torch.sum((pred - batch[:, self.model_context:]) ** 2).item()
                count += pred.numel()
        return total / max(count, 1)

    # -------------------------------------------------------------------------------------------- prediction

    def _predict(self, context: np.ndarray) -> np.ndarray:
        import torch

        scaled = select_rows(self.scaler.transform(context[:, -self.model_context:]), self.index)
        observed = np.isfinite(scaled)
        scaled = np.where(observed, scaled, 0.0).astype(np.float32)
        outputs = []
        with torch.no_grad():
            for begin in range(0, len(scaled), self.chunk_rows):
                values = torch.as_tensor(scaled[begin: begin + self.chunk_rows, :, None], device=self.device)
                mask = torch.as_tensor(observed[begin: begin + self.chunk_rows, :, None], device=self.device)
                out = self._forward(values, mask=mask)
                outputs.append(out.prediction_outputs[:, : self.steps, 0].float().cpu().numpy())
        rows = np.concatenate(outputs).astype(np.float64)
        return self.scaler.inverse(scatter_rows(rows, len(context), self.index, len(self.graph.nodes)))
