# Exploratory, target-only CPU adapters. These sit outside ZERO_SHOT and its automatic test families.
# Supply an offline directory containing the two pinned files. The caller sets process thread counts
# before building. The runner counts and sorts the crossings visible at the native API boundary.
import json
import logging
import os
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.snapshot import BUCKETS_PER_DAY, sha256_file
from benchmark.tasks import HORIZON, QUANTILE_LEVELS, STEP

logger = logging.getLogger(__name__)
HISTORY = 28 * BUCKETS_PER_DAY
Predict = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Adapter:
    model_id: str
    revision: str
    weight_sha256: str
    config_sha256: str
    library: str
    version: str
    source_commit: str | None
    load: Callable[[str], tuple[Predict, dict]]
    expected_history_steps: int = HISTORY
    internal_sort: bool = False

    # Verify both files and the installed release before calling any model library.
    def build(self, checkpoint: Path) -> tuple[Callable, dict]:
        path = _checkpoint(checkpoint, self)
        _verify_package(self)
        import torch

        predict, settings = self.load(str(path))
        params = dict(model_id=self.model_id, revision=self.revision, weights_sha256=self.weight_sha256,
                      config_sha256=self.config_sha256, library=self.library, version=self.version,
                      source_commit=self.source_commit, device="cpu", dtype="float32", point_only=False,
                      torch_version=str(torch.__version__), torch_threads=torch.get_num_threads(),
                      interop_threads=torch.get_num_interop_threads(), batch_size=1, seed_per_origin=0,
                      supplied_history_steps=HISTORY, expected_history_steps=self.expected_history_steps,
                      internal_sort=self.internal_sort, native_options=settings, cross_learning=False,
                      horizon=HORIZON, quantile_levels=list(QUANTILE_LEVELS), clipping=None)

        # A fresh input copy and RNG reset for each origin, including single-origin retries.
        def forecast(contexts: list[pd.Series], horizon: int, levels: tuple[float, ...],
                     seed: int) -> tuple[np.ndarray, list[str]]:
            if horizon != HORIZON or tuple(levels) != QUANTILE_LEVELS or seed != 0:
                raise ValueError("EXPECTED 96 STEPS, NINE DECILES AND SEED ZERO")
            out = np.empty((len(contexts), HORIZON, len(QUANTILE_LEVELS)), dtype=float)
            with torch.inference_mode():
                for i, series in enumerate(contexts):
                    if (len(series) != HISTORY or not isinstance(series.index, pd.DatetimeIndex)
                            or not (series.index[1:] - series.index[:-1] == STEP).all()):
                        raise ValueError("EXPECTED 28 DAYS OF CONSECUTIVE QUARTER-HOURS")
                    x = series.to_numpy(dtype=np.float32, copy=True)
                    if x.shape != (HISTORY,) or not np.isfinite(x).all():
                        raise ValueError("INVALID TARGET HISTORY")
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    out[i] = _array(predict(x), (HORIZON, len(QUANTILE_LEVELS)))
            return out, ["ok"] * len(contexts)

        return forecast, params


# Use dedicated local directories. A second weight format or an index could redirect a library loader.
def _checkpoint(folder: Path, spec: Adapter) -> Path:
    path = Path(folder)
    if os.environ.get("HF_HUB_OFFLINE") != "1" or not path.is_dir() or path.is_symlink():
        raise ValueError("REQUIRE HF_HUB_OFFLINE=1 AND A LOCAL CHECKPOINT DIRECTORY")
    path = path.resolve()
    expected = {"config.json": spec.config_sha256, "model.safetensors": spec.weight_sha256}
    allowed = set(expected) | {"README.md", "LICENSE", "NOTICE"}
    for entry in path.iterdir():
        if entry.name not in allowed or entry.is_symlink() or not entry.is_file():
            raise ValueError("UNEXPECTED CHECKPOINT ENTRY")
    for name, digest in expected.items():
        if not (path / name).is_file() or sha256_file(path / name) != digest:
            raise ValueError(f"INVALID CHECKPOINT FILE {name}")
    return path


# Source builds share their version with other commits. Check the revision recorded by pip as well.
def _verify_package(spec: Adapter) -> None:
    installed = distribution(spec.library)
    if installed.version != spec.version:
        raise ValueError(f"WRONG {spec.library} VERSION")
    if spec.source_commit:
        direct = json.loads(installed.read_text("direct_url.json") or "{}")
        if direct.get("vcs_info", {}).get("commit_id") != spec.source_commit:
            raise ValueError(f"WRONG {spec.library} SOURCE COMMIT")


# No interpolation. For larger heads select by level, never by approximate column position.
def _deciles(levels: Sequence[float], count: int) -> list[int]:
    trained = list(levels)
    if (len(trained) != count or len(set(trained)) != count or not set(QUANTILE_LEVELS).issubset(trained)
            or not all(0 < q < 1 for q in trained) or trained != sorted(trained)):
        raise ValueError("UNEXPECTED NATIVE QUANTILES")
    return [trained.index(q) for q in QUANTILE_LEVELS]


# Check the native axes before slicing off singleton dimensions. Reject missing or nonfinite output.
def _array(values, shape: tuple[int, ...]) -> np.ndarray:
    result = np.asarray(values)
    if result.shape != shape or result.dtype.kind != "f" or not np.isfinite(result).all():
        raise ValueError("INVALID NATIVE FORECAST")
    return result


# One 96-step block with causal patch scaling and refinement. Disable both augmentation and output caps.
def _timestral(path: str) -> tuple[Predict, dict]:
    from timestral import TimestralForecaster
    model = TimestralForecaster.from_pretrained(path, device="cpu", local_files_only=True,
                                               token=False, quantile_real_cap_k=0)
    model.model.eval()
    columns = _deciles(model.quantile_levels, 21)
    options = dict(prediction_length=HORIZON, symmetric_averaging=False, clip_nonnegative=False)

    # The model returns [batch, variate, horizon, knot].
    def predict(x: np.ndarray) -> np.ndarray:
        result = model.forecast(x[None, None, :], **options)
        if tuple(result.quantile_levels) != tuple(model.quantile_levels):
            raise ValueError("CHANGED TIMESTRAL QUANTILES")
        return _array(result.quantiles, (1, 1, HORIZON, 21))[0, 0][:, columns]

    return predict, dict(**options, quantile_real_cap_k=0, normalization="causal patch asinh", blocks=1)


# Six forecast patches fit one pass. Check all requested knots before predict_quantiles can interpolate.
def _chronos3(path: str) -> tuple[Predict, dict]:
    import torch
    from chronos import Chronos3Pipeline
    model = Chronos3Pipeline.from_pretrained(path, device_map="cpu", dtype=torch.float32,
                                            local_files_only=True, token=False)
    model.model.eval()
    _deciles(model.quantiles, 103)
    options = dict(prediction_length=HORIZON, quantile_levels=list(QUANTILE_LEVELS), batch_size=1,
                   context_length=HISTORY, cross_learning=False, symmetric_averaging=False,
                   context_upsampling=False, trend_differencing=False, clip_nonnegative=False,
                   snap_integers=False, nan_context_fallback=None)

    # Use the quantile tensor, not the second (point forecast) return value.
    def predict(x: np.ndarray) -> np.ndarray:
        forecasts, _ = model.predict_quantiles([x], **options)
        only, = forecasts
        return _array(only, (1, HORIZON, 9))[0]

    return predict, dict(**options, normalization="instance asinh", blocks=1)


# Retain the checkpoint's detrending, iterative RevIN and patch stitching. Report unsorted quantiles.
def _timesfm3(path: str) -> tuple[Predict, dict]:
    from timesfm3.torch import TimesFM3Forecaster
    model = TimesFM3Forecaster.from_pretrained(path, device="cpu", local_files_only=True,
                                              token=False, per_core_batch_size=1)
    model.model.eval()
    _deciles(model.config.quantiles, 9)
    options = dict(horizon=HORIZON, return_quantiles=True, use_symmetric_averaging=False,
                   make_positive=False, sort_quantiles=False, use_znorm=False, padding_mode="none")

    # The native model clamps extreme values at the checkpoint bound.
    def predict(x: np.ndarray) -> np.ndarray:
        if np.max(np.abs(x)) >= 1e20:
            raise ValueError("TIMESFM INPUT AT NUMERICAL LIMIT")
        y = _array(model.predict(x, **options).quantiles, (HORIZON, 9))
        if np.max(np.abs(y)) >= 1e20:
            raise ValueError("TIMESFM OUTPUT AT NUMERICAL LIMIT")
        return y

    return predict, dict(**options, normalization="iterative RevIN", stitching=True, value_clip=1e20)


# Pass all 2,688 observations. The pinned backbone keeps the last 2,048 and pads the future to 320.
def _tirex2(path: str) -> tuple[Predict, dict]:
    import torch
    from tirex2 import TimeseriesType, load_model
    model = load_model(path, device="cpu", compile=False, cuda_graphs=False)
    model.model.eval()
    if model.model.context_len != 2048:
        raise ValueError("UNEXPECTED TIREX CONTEXT LENGTH")
    if not np.array_equal(model.model.quantiles.numpy(), np.array(QUANTILE_LEVELS, dtype=np.float32)):
        raise ValueError("UNEXPECTED TIREX QUANTILES")
    options = dict(prediction_length=HORIZON, output_type="numpy", batch_size=1, tta_sign_flip=False,
                   tta_diff=False, pad_context=True)

    # The public API already sorts the levels within each forecast step.
    def predict(x: np.ndarray) -> np.ndarray:
        item = TimeseriesType(target=torch.from_numpy(x[None]), past_covariates=None, future_covariates=None)
        only, = model.forecast([item], **options)
        return _array(only, (1, 9, HORIZON))[0].T

    return predict, dict(**options, normalization="binary-aware arcsinh", future_padding=224, blocks=1)


# Native causal normalization, three future patches in a single block and no real-space cap.
def _toto2(path: str) -> tuple[Predict, dict]:
    import torch
    from toto2 import Toto2Model
    model = Toto2Model.from_pretrained(path, local_files_only=True, token=False, strict=True).float().eval()
    _deciles(model.output_head.knots, 9)
    options = dict(horizon=HORIZON, decode_block_size=768, has_missing_values=False,
                   scaler_fallback_min_obs=0, quantile_real_cap_k=0)

    # Native axes are [quantile, batch, variate, horizon]. The block is sorted inside forecast.
    def predict(x: np.ndarray) -> np.ndarray:
        target = torch.from_numpy(x[None, None])
        inputs = dict(target=target, target_mask=torch.ones_like(target, dtype=torch.bool),
                      series_ids=torch.zeros((1, 1), dtype=torch.long))
        return _array(model.forecast(inputs, **options), (9, 1, 1, HORIZON))[:, 0, 0, :].T

    return predict, dict(**options, normalization="patched causal asinh", blocks=1)


# Local identities and pinned implementations, independent of the primary model registry.
CONTEMPORARY = {
    "timestral": Adapter(
        "mistralai/Timestral-209M", "9874d252ab0aae16f7f7c999f98f98d6ad7d8365",
        "1456effb9927e3daa8c7234f10497e3424233869245a9c72b8ecebaf7ad2b7fa",
        "1764139bb6d37ee5ff543f470495c086cfa6c373f7134fc61c7e3d844538bfd8",
        "timestral", "1.0.0", "a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff", _timestral),
    "chronos3": Adapter(
        "amazon/chronos-3-small", "970fce788f2d59b637d65c748afc6e6ee580a14c",
        "db823149c223b1c164acac77a93ad1878589a5ba95d89d74ca56c6f2e97dd6d4",
        "a250272645e33769f07cd73f9c4abd369c95abad4f6dc07f1481bf0f6ea8dd5b",
        "chronos-forecasting", "3.0.0", None, _chronos3),
    "timesfm3": Adapter(
        "google/timesfm-3.0-pytorch", "297aa8f81ab7e152fa70c00de64e2da596d50572",
        "a7592b0a8432baee54483254e5647856911ce69e09d09a9bb65904b2d98f17da",
        "ff17bbc07b792c5a904cca265b8468579d736a4fe84981da25eb871b0a125bc6",
        "timesfm", "3.0.2", "ea457bd17a31c7df4d392ceef30bcb170ae1272a", _timesfm3),
    "tirex2": Adapter(
        "NX-AI/TiRex-2", "352636173653592b6dceb3fbeee9224ca97952a9",
        "17760e4eee4c14e0d8bad8b9d9ce6f5076aaeeb9d956a88b8e95cf1493a1c176",
        "e591152ebc5bd7245b5258cd26a52b57c1f6cfe60d6743111856ab0b12f7425e",
        "tirex-2", "0.5.0", None, _tirex2, expected_history_steps=2048, internal_sort=True),
    "toto2": Adapter(
        "Datadog/Toto-2.0-313m", "a7bab288f5e95f8606f8306f86659357e1c001ef",
        "5ee6066497963cb904bf1324ab850661c3201bbb3406052459f1f792386aa2f9",
        "9cd42ebab5167752f4382f9304a26c05a44e20eb13b71eea8810f729fed0ffd7",
        "toto-2", "2.0.0", None, _toto2, internal_sort=True),
}
