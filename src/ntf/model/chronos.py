import tempfile
import time
from pathlib import Path

import numpy as np

from ntf.model.base import ForecastingModel
from ntf.model.utils import default_device, evenly_spaced, scatter_rows, select_rows, series_index

MODEL_ID = "amazon/chronos-2"
# The Hugging Face revision of MODEL_ID every run of the study used (its main branch since 2026-06-05).
MODEL_REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
MODES = ("univariate", "origin_group", "destination_group")


def load_pipeline(path_or_id: str | Path = MODEL_ID, device: str | None = None):
    
    # Have import inside model so that it is not a fixed dependency
    from chronos import Chronos2Pipeline

    revision = {"revision": MODEL_REVISION} if str(path_or_id) == MODEL_ID else {}
    pipeline = Chronos2Pipeline.from_pretrained(str(path_or_id), device_map=device or default_device(), **revision)
    # Checkpoints written by fit() can come back in train mode, which keeps dropout active.
    pipeline.model.eval()
    return pipeline


def free_accelerator_memory() -> None:
    import gc
    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


class ChronosForecastingModel(ForecastingModel):
    """
    A forecasting model that uses the chronos-v2 timeseries foundation model
    from AWS. Huggingface: https://huggingface.co/amazon/chronos-2.
    This implementation uses the package: https://github.com/amazon-science/chronos-forecasting
    """

    def __init__(self, context_length: int = 512, steps: int = 1, *, mode: str = 'univariate',
                 finetune: str | None = None, checkpoint: str | Path | None = None, model_id: str = MODEL_ID,
                 quantile: float = 0.5, batch_size: int = 256, chunk_rows: int = 8192, lora_steps: int = 500,
                 lora_lr: float = 1e-5, lora_batch_size: int = 8, lora_validation_windows: int = 512,
                 output_dir: str | Path | None = None, device: str | None = None, seed: int = 42):
        super().__init__(context_length, steps)
        if mode not in MODES:
            raise ValueError(f'Unknown Chronos-2 mode {mode!r}; use one of {MODES}.')
        if finetune not in (None, 'lora'):
            raise ValueError("finetune must be None or 'lora'.")
        if not 0 < quantile < 1:
            raise ValueError('quantile must be in (0, 1).')
        
        self.mode, self.finetune, self.checkpoint, self.model_id = mode, finetune, checkpoint, model_id
        self.quantile, self.batch_size, self.chunk_rows = quantile, batch_size, chunk_rows
        self.lora_steps, self.lora_lr, self.lora_batch_size = lora_steps, lora_lr, lora_batch_size
        self.lora_validation_windows = lora_validation_windows
        self.output_dir = Path(output_dir) if output_dir else None
        self.device, self.seed = device, seed
        self.pipeline = None
        # univariate: flat indices of the forecast series
        self.index: np.ndarray | None = None
        self.train_seconds = 0.0

    # ----------------------------------------- training ----------------------------------------------------- 

    def _train(self, train: np.ndarray, val: np.ndarray) -> None:
        self.index = series_index(len(self.graph.nodes), self.graph.link_mask)
        self.pipeline = load_pipeline(self.checkpoint or self.model_id, device=self.device)
        if self.finetune != 'lora' or self.checkpoint:
            return
        started = time.perf_counter()
        # Transform in to shape (G, V, T) because no batching during training
        inputs = self._group(train[None])[0]  
        # Pick the validation windows first: materializing every one would take gigabytes on larger networks.
        starts = np.arange(self.context_length, len(val) - self.steps + 1)
        starts = starts[evenly_spaced(len(starts), max(1, self.lora_validation_windows // max(1, len(inputs))))]
        windows = np.stack([val[s - self.context_length: s + self.steps] for s in starts])  # (W, L + steps, N, N)
        val_inputs = self._group(windows)
        val_inputs = list(val_inputs.reshape(-1, *val_inputs.shape[-2:]).astype(np.float32))
        self.output_dir = self.output_dir or Path(tempfile.mkdtemp(prefix='chronos2_lora_'))
        interval = min(100, self.lora_steps)
        tuned = self.pipeline.fit(
            list(inputs.astype(np.float32)),
            prediction_length=self.steps,
            validation_inputs=val_inputs,
            finetune_mode='lora',
            context_length=self.context_length,
            min_past=self.context_length,
            learning_rate=self.lora_lr,
            num_steps=self.lora_steps,
            batch_size=self.lora_batch_size,
            output_dir=self.output_dir,
            save_steps=interval,
            eval_steps=interval,
            optim='adamw_torch',
            dataloader_pin_memory=False,
            dataloader_num_workers=0,
            seed=self.seed,
        )

        del tuned
        self.pipeline = None
        free_accelerator_memory()
        self.checkpoint = self.output_dir / 'finetuned-ckpt'
        self.pipeline = load_pipeline(self.checkpoint, device=self.device)
        self.train_seconds = time.perf_counter() - started

    # ---------------------------------------- prediction ---------------------------------------------------- 

    def _group(self, windows: np.ndarray) -> np.ndarray:
        """
        (B, T, N, N) -> (B, G, V, T): G multivariate series of V variates per window.
        """
        b, length = windows.shape[:2]
        if self.mode == 'univariate':
            return select_rows(windows, self.index).reshape(b, -1, 1, length)
        if self.mode == 'origin_group':
            # (B, source, destination, T)
            return windows.transpose(0, 2, 3, 1)
        # destination_group: (B, destination, source, T)
        return windows.transpose(0, 3, 2, 1)

    def _ungroup(self, forecasts: np.ndarray, batch: int) -> np.ndarray:
        """
        (B, G, V, H) -> (B, H, N, N), the inverse of `_group`.
        """
        if self.mode == 'univariate':
            return scatter_rows(forecasts.reshape(-1, self.steps), batch, self.index, len(self.graph.nodes))
        if self.mode == 'origin_group':
            return forecasts.transpose(0, 3, 1, 2)
        return forecasts.transpose(0, 3, 2, 1)

    def _predict(self, context: np.ndarray) -> np.ndarray:
        return self._predict_levels(context, [self.quantile])[0]

    def predict_quantiles(self, context: np.ndarray, levels) -> dict[float, np.ndarray]:
        """
        `predict` at several quantile levels from one pass of the model: {level: (B, steps, N, N)}. Chronos-2 emits
        all its quantiles at once, so an upper quantile (a forecast that under-predicts less often) costs nothing
        extra next to the median.
        """
        if context.shape[1] < self.context_length:
            raise ValueError(f"Need {self.context_length} steps of context, got {context.shape[1]}.")
        if self.graph is None:
            raise ValueError('Graph has not been set but trying to predict!')
        forecasts = self._predict_levels(context[:, -self.context_length:], list(levels))
        mask = self.graph.link_mask
        return {level: f if mask is None else f * mask for level, f in zip(levels, forecasts)}

    def _predict_levels(self, context: np.ndarray, levels: list[float]) -> list[np.ndarray]:
        import torch

        # Convert to (B, G, V, L)
        grouped = self._group(context)  
        b, g, v, length = grouped.shape
        items = grouped.reshape(b * g, v, length).astype(np.float32)
        per_chunk = max(1, self.chunk_rows // v)
        outputs = []
        for begin in range(0, len(items), per_chunk):
            quantiles, _ = self.pipeline.predict_quantiles(
                np.ascontiguousarray(items[begin: begin + per_chunk]),
                prediction_length=self.steps,
                quantile_levels=levels,
                batch_size=self.batch_size,
                context_length=self.context_length,
            )
            outputs.append(torch.stack(quantiles).float().cpu().numpy())  # (n, V, H, Q)
        forecasts = np.concatenate(outputs).astype(np.float64).reshape(b, g, v, self.steps, len(levels))
        if not np.isfinite(forecasts).all():
            raise ValueError('Chronos-2 returned a non-finite forecast.')
        return [self._ungroup(forecasts[..., k], b) for k in range(len(levels))]
