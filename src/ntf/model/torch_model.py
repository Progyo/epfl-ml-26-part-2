"""Sliding-window training loop shared by the neural forecasting models."""

from __future__ import annotations

import copy
import time
from abc import abstractmethod

import numpy as np

from ntf.model.base import ForecastingModel
from ntf.model.utils import SeriesScaler, default_device, evenly_spaced

LOSSES = ("mse", "huber", "mae", "pinball")


class TorchForecastingModel(ForecastingModel):
    """
    Base class for forecasting models implemented in PyTorch. This base class handles much
    of the shared ML logic/code. Subclasses need to implement the `build_module` that returns a module that maps windows to scaled
    forecasts. As shapes: (B, L, *S) -> (B, steps, *S), where *S is (N, N) except for models that work on per-router totals.
    """

    def __init__(self, context_length: int, steps: int = 1, *, scaler: str = 'log_standard', loss: str = 'mse',
                 quantile: float = 0.9, lr: float = 1e-3, batch_size: int = 32, max_epochs: int = 100,
                 patience: int = 5, min_delta: float = 1e-5, max_steps: int | None = None,
                 max_steps_per_epoch: int | None = None, max_val_windows: int = 2048, weight_decay: float = 0.0,
                 grad_clip: float | None = 1.0, micro_batch_size: int | None = None,
                 eval_batch_size: int | None = None, device: str | None = None, seed: int = 42, verbose: bool = True,
                 max_minutes: float | None = None):
        super().__init__(context_length, steps)
        if loss not in LOSSES:
            raise ValueError(f'Unknown loss {loss!r}; use one of {LOSSES}.')
        if not 0 < quantile < 1:
            raise ValueError('quantile must be in (0, 1).')
        self.scaler = SeriesScaler(scaler)
        self.loss_name, self.quantile = loss, quantile
        self.lr, self.batch_size, self.weight_decay, self.grad_clip = lr, batch_size, weight_decay, grad_clip
        # Gradient accumulation: each batch runs as micro-batches with one optimizer step, so training is identical
        # to the full batch size but needs less memory.
        self.micro_batch_size = micro_batch_size or batch_size
        self.eval_batch_size = eval_batch_size or 4 * batch_size
        self.max_epochs, self.patience, self.min_delta = max_epochs, patience, min_delta
        self.max_steps, self.max_steps_per_epoch, self.max_val_windows = max_steps, max_steps_per_epoch, max_val_windows
        # Wall-clock budget for training: the epoch in progress stops when it runs out, is validated, and training
        # ends. Runs stopped this way are not bit-reproducible on other hardware; `global_step` records how many
        # optimizer steps they took, so the same training can be rerun with max_steps instead.
        self.max_minutes = max_minutes
        self.stopped_by: str | None = None  # 'patience', 'max_steps', 'max_minutes' or 'max_epochs'
        self.device = device or default_device()
        self.seed, self.verbose = seed, verbose
        self.module = None
        self.history: list[dict] = []
        self.train_seconds = 0.0
        self.global_step = 0  # optimizer steps so far
        self.memory_backoffs: list[dict] = []  # micro-batch / eval-batch halvings after running out of GPU memory
        self.mask: np.ndarray | None = None  # (N, N) link mask while training on a link matrix
        self._loss_weight = None  # the mask as a float tensor on the training device

    # ------------------------------------------------------------------------------------------- subclass hooks

    @abstractmethod
    def build_module(self, train: np.ndarray):
        """
        Return the torch module; ``train`` is the unscaled training data (T, *S) and `self.graph` is set.
        """

    def prepare(self, train: np.ndarray) -> None:
        """
        Optional hook run after the scaler is fit and before `build_module` (e.g. clustering, graph construction).
        """

    def compute_loss(self, x, y):
        """
        Loss of one batch of scaled windows; overridden by models with their own training objective.
        """
        return self.loss(self.module(x), y)

    # ------------------------------------ ForecastingModel API -------------------------------------------------

    def _train(self, train: np.ndarray, val: np.ndarray) -> None:
        self._fit_arrays(train, val, self.graph.link_mask)

    def _predict(self, context: np.ndarray) -> np.ndarray:
        return self._predict_arrays(context)

    # ------------------------------------------- losses -----------------------------------------------------

    def elementwise_loss(self, prediction, target):
        """
        Per-element loss (scaled space), before averaging.
        """
        import torch

        error = prediction - target
        if self.loss_name == 'mse':
            return error ** 2
        if self.loss_name == 'mae':
            return error.abs()
        if self.loss_name == 'huber':
            return torch.nn.functional.huber_loss(prediction, target, reduction='none')
        # pinball at self.quantile
        return torch.maximum(-self.quantile * error, (1 - self.quantile) * error)

    def reduce_loss(self, values):
        """
        Mean over all elements, or over the link cells of a link matrix (values: (B, steps, N, N)).
        """
        if self._loss_weight is None:
            return values.mean()
        repeats = values.numel() // self._loss_weight.numel()
        return (values * self._loss_weight).sum() / (self._loss_weight.sum() * repeats)

    def loss(self, prediction, target):
        return self.reduce_loss(self.elementwise_loss(prediction, target))

    # ------------------------------------------ training loop ---------------------------------------------

    def _fit_arrays(self, train: np.ndarray, val: np.ndarray | None, mask: np.ndarray | None) -> None:
        """
        Train on (T, *S) arrays; ``mask`` (N, N) restricts the loss to the link cells.
        """
        import torch

        # Prepare training data and model

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.mask = mask
        # Set values in scaler depending on training set
        self.scaler.fit(train)
        self.prepare(train)
        self.module = self.build_module(train).to(self.device)
        self._loss_weight = None if mask is None else torch.as_tensor(mask, dtype=torch.float32, device=self.device)
        self.global_step = 0
        self.history = []
        series = torch.as_tensor(self.scaler.transform(train), dtype=torch.float32, device=self.device)
        starts = np.arange(self.context_length, len(train) - self.steps + 1)
        val_series = val_starts = val_raw = None
        if val is not None:
            val_series = torch.as_tensor(self.scaler.transform(val), dtype=torch.float32, device=self.device)
            # Early stopping and the choice of the best state use the forecast error in the data's own units (MAE
            # over the full horizon, against the unscaled values), not the scaled training loss: a series nearly
            # constant in training but not in validation gets a tiny scale and would dominate a scaled loss (round 1:
            # GRU on SURF links had a flat validation loss of 2e6 while its training loss fell to 0.013).
            val_raw = torch.as_tensor(np.nan_to_num(val), dtype=torch.float32, device=self.device)
            self._inverse_parameters = self._inverse_tensors()
            all_val = np.arange(self.context_length, len(val) - self.steps + 1)
            val_starts = all_val[evenly_spaced(len(all_val), self.max_val_windows)]


        # Training loop

        optimizer = torch.optim.Adam(self.module.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best, best_state, stale, steps = np.inf, None, 0, 0
        started = time.perf_counter()
        deadline = started + self.max_minutes * 60 if self.max_minutes else np.inf
        out_of_time = False
        self.stopped_by = 'max_epochs'
        for epoch in range(self.max_epochs):
            self.module.train()
            order = rng.permutation(starts)
            if self.max_steps_per_epoch:
                order = order[: self.max_steps_per_epoch * self.batch_size]
            total, batches = 0.0, 0
            # Loop over batches
            for begin in range(0, len(order), self.batch_size):
                x, y = self._gather(series, order[begin: begin + self.batch_size])
                while True:  # a batch that runs out of GPU memory is redone in smaller micro-batches
                    out_of_memory = False
                    try:
                        optimizer.zero_grad(set_to_none=True)
                        batch_loss = 0.0
                        # Compute loss and gradient in micro batches
                        for m in range(0, len(x), self.micro_batch_size):
                            xm, ym = x[m: m + self.micro_batch_size], y[m: m + self.micro_batch_size]
                            # weighted to the full-batch mean
                            loss = self.compute_loss(xm, ym) * (len(xm) / len(x))
                            loss.backward()
                            batch_loss += loss.item()
                    except torch.cuda.OutOfMemoryError:
                        out_of_memory = True
                    loss = None
                    if not out_of_memory:
                        break
                    self._back_off('micro_batch_size')
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.module.parameters(), self.grad_clip)
                optimizer.step()
                total, batches, steps = total + batch_loss, batches + 1, steps + 1
                self.global_step = steps
                if self.max_steps and steps >= self.max_steps:
                    break
                if time.perf_counter() > deadline:
                    out_of_time = True
                    break
            record = {'epoch': epoch + 1, 'train_loss': total / max(batches, 1), 'steps': steps,
                      'seconds': round(time.perf_counter() - started, 1)}
            if val_series is not None:
                validation_started = time.perf_counter()
                record['val_loss'] = self._evaluate(val_series, val_starts, val_raw)  # MAE in data units
                record['val_seconds'] = round(time.perf_counter() - validation_started, 1)
                if record['val_loss'] < best - self.min_delta:
                    best, stale = record['val_loss'], 0
                    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.module.state_dict().items()})
                else:
                    stale += 1
            self.history.append(record)
            if self.verbose:
                val_text = f', val {record["val_loss"]:.4g}' if 'val_loss' in record else ''
                print(f'  [{type(self).__name__}] epoch {epoch + 1}: train {record["train_loss"]:.4g}{val_text} '
                      f'({steps} steps)')
            if val_series is not None and stale >= self.patience:
                self.stopped_by = 'patience'
                break
            if self.max_steps and steps >= self.max_steps:
                self.stopped_by = 'max_steps'
                break
            if out_of_time:
                self.stopped_by = 'max_minutes'
                break
        self._inverse_parameters = None  # device tensors, not needed in the saved model
        if best_state is not None:
            self.module.load_state_dict(best_state)
        self.module.eval()
        self.train_seconds = time.perf_counter() - started

    def _gather(self, series, starts):
        import torch

        index = torch.as_tensor(starts[:, None] + np.arange(-self.context_length, self.steps), device=series.device)
        # (B, L + steps, *S)
        block = series[index]
        return block[:, : self.context_length], block[:, self.context_length:]

    def _back_off(self, attribute: str) -> None:
        """
        Halves the micro-batch or evaluation batch size after running out of GPU memory, or re-raises at size 1.
        Gradient accumulation keeps the results; only the work per forward pass shrinks.
        """
        import gc

        import torch

        size = getattr(self, attribute)
        if size <= 1:
            raise torch.cuda.OutOfMemoryError(f'CUDA out of memory with {attribute} 1')
        setattr(self, attribute, size // 2)
        if not hasattr(self, 'memory_backoffs'):  # models saved before this attribute existed
            self.memory_backoffs = []
        self.memory_backoffs.append({attribute: size // 2, 'global_step': self.global_step})
        if self.verbose:
            print(f'  [{type(self).__name__}] out of GPU memory: {attribute} {size} -> {size // 2}', flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    def _inverse_tensors(self):
        """The scaler's inverse as tensors on the device (see `_inverse_torch`)."""
        import torch

        def tensor(values, dtype=torch.float32):
            return torch.as_tensor(np.asarray(values), dtype=dtype, device=self.device)

        constant = getattr(self.scaler, 'constant', None)
        return (tensor(self.scaler.scale), tensor(self.scaler.shift),
                None if constant is None else tensor(constant, torch.bool),
                None if constant is None else tensor(self.scaler.constant_value))

    def _inverse_torch(self, values):
        """SeriesScaler.inverse on the GPU, in float32 (log inverses capped at e^80 instead of e^700)."""
        import torch

        scale, shift, constant, constant_value = self._inverse_parameters
        base = values * scale + shift
        if self.scaler.method in ('log_standard', 'log'):
            base = torch.expm1(base.clamp(0.0, 80.0))
        return base if constant is None else torch.where(constant, constant_value, base)

    def _evaluate(self, series, starts, raw) -> float:
        """Mean absolute error in the data's own units of full-horizon forecasts (link cells only for a link
        matrix): `series` holds the scaled values the model reads, `raw` the unscaled ones it is scored on."""
        import torch

        self.module.eval()
        total, count, begin = 0.0, 0, 0
        with torch.no_grad():
            while begin < len(starts):
                out_of_memory = False
                try:
                    batch = starts[begin: begin + self.eval_batch_size]
                    x, _ = self._gather(series, batch)
                    _, y = self._gather(raw, batch)
                    error = (self._inverse_torch(self.module(x).float()) - y).abs()
                    total += self.reduce_loss(error).item() * len(x)
                    count += len(x)
                    begin += len(x)
                except torch.cuda.OutOfMemoryError:
                    out_of_memory = True
                x = y = error = None
                if out_of_memory:
                    self._back_off('eval_batch_size')
        return total / max(count, 1)

    def _predict_arrays(self, context: np.ndarray) -> np.ndarray:
        """
        (B, L, *S) -> (B, steps, *S) in original units.
        """
        import torch

        self.module.eval()
        scaled = self.scaler.transform(context)
        outputs, begin = [], 0
        with torch.no_grad():
            while begin < len(scaled):
                out_of_memory = False
                try:
                    x = torch.as_tensor(scaled[begin: begin + self.eval_batch_size], dtype=torch.float32,
                                        device=self.device)
                    outputs.append(self.module(x).float().cpu().numpy())
                    begin += len(x)
                except torch.cuda.OutOfMemoryError:
                    out_of_memory = True
                x = None
                if out_of_memory:
                    self._back_off('eval_batch_size')
        forecast = self.scaler.inverse(np.concatenate(outputs).astype(np.float64))
        return forecast if self.mask is None else forecast * self.mask

    def n_parameters(self) -> int:
        return 0 if self.module is None else sum(p.numel() for p in self.module.parameters())
