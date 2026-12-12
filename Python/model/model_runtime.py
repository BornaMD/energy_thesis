"""Explicit estimator backend and exact-fit cache utilities.

Importing defines helpers only. The notebooks choose workers, dtype, device,
cache directory/namespace and storage policy. Legacy cache-key ingredients and
CPU inference behaviour are preserved. Returned events document reuse/refitting.
"""
from __future__ import annotations
from pathlib import Path
import os, json, platform, importlib.metadata, warnings
import numpy as np
import joblib
import xgboost
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from threadpoolctl import threadpool_limits

def resolve_repository_root() -> Path:
    """Find the repository from the kernel directory or ENERGY_THESIS_ROOT."""
    import os

    override = os.environ.get('ENERGY_THESIS_ROOT')
    start = Path(override).expanduser().resolve() if override else Path.cwd().resolve()
    for candidate in (start, *start.parents):
        if (candidate / 'Python' / 'thesis_paths.py').is_file():
            return candidate
    raise FileNotFoundError('Start the kernel in the repository or set ENERGY_THESIS_ROOT.')

def package_versions() -> dict[str, str]:
    """Return the actual package versions used in this kernel."""
    result = {'python': platform.python_version()}
    for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'statsmodels',
                 'xgboost', 'matplotlib', 'pyarrow'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = 'not installed'
    return result

def detect_xgboost_cuda(*, device_supported, random_state):
    """Verify usable CUDA rather than assuming an installed GPU is accessible."""
    if not device_supported:
        return False
    try:
        build = xgboost.build_info()
        if not build.get('USE_CUDA', False):
            return False
        probe_x = np.arange(32, dtype=np.float32).reshape(16, 2)
        probe_y = np.arange(16, dtype=np.float32)
        # XGBoost may fall back to CPU without raising an exception.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            probe = XGBRegressor(n_estimators=1, max_depth=1,
                                     tree_method='hist', device='cuda',
                                     n_jobs=1, random_state=random_state,
                                     verbosity=0).fit(probe_x, probe_y)
        device = json.loads(probe.get_booster().save_config())['learner']['generic_param']['device']
        return str(device).startswith('cuda')
    except (xgboost.core.XGBoostError, OSError, RuntimeError, MemoryError,
            KeyError, ValueError, AttributeError):
        return False

def estimator_backend(estimator, *, xgb_types, device_supported, use_gpu):
    if isinstance(estimator, xgb_types) and device_supported:
        return 'cuda' if use_gpu else 'cpu'
    return 'cpu'

def set_estimator_backend(estimator, backend, *, xgb_types, device_supported, n_jobs):
    if isinstance(estimator, xgb_types):
        if device_supported:
            estimator.set_params(device=backend, tree_method='hist', n_jobs=n_jobs)
        else:
            estimator.set_params(n_jobs=n_jobs)
    return estimator

def fit_cached_model(estimator, X_train, y_train, *, cache_dir, cache_namespace, feature_dtype, cache_results, output_storage_mode, xgb_types, device_supported, use_gpu, n_jobs):
    """Cache exact training inputs; retry on CPU if a CUDA training attempt fails.

    The caller supplies its original cache namespace/directory and estimator
    types, retaining the primary/supplementary differences. Feature casting,
    version checks and cache-key calculation follow the original notebook.
    Return (estimator, usable_gpu_flag, event); the event reports reuse or fit.
    Neither scientific model parameters nor random seeds are chosen here.
    """
    if isinstance(estimator, (RandomForestRegressor, *xgb_types)):
        X_train = X_train.astype(feature_dtype, copy=False)
    # Cache lives in the project's own results folder, never in the input data.
    versions = package_versions()
    def cache_path(backend):
        # Include the target, timestamps, feature order, values, library versions and parameters.
        key = joblib.hash((cache_namespace, versions, backend,
                           estimator.get_params(deep=True), X_train, y_train))
        return cache_dir / f'{key}.joblib'
    backend = estimator_backend(estimator, xgb_types=xgb_types, device_supported=device_supported, use_gpu=use_gpu)
    while True:
        set_estimator_backend(estimator, backend, xgb_types=xgb_types, device_supported=device_supported, n_jobs=n_jobs)
        destination = cache_path(backend) if cache_results else None
        if destination is not None and destination.is_file():
            try:
                fitted = joblib.load(destination)
                fitted._thesis_fit_backend = backend
                return fitted, use_gpu, {'action': 'reused', 'backend': backend, 'cache': str(destination)}
            except (OSError, EOFError, ValueError, TypeError, ImportError, AttributeError):
                # An incomplete or incompatible local cache is replaced by a fresh fit.
                pass
        try:
            # Tree estimators use their configured parallel workers; do not nest BLAS workers.
            if isinstance(estimator, (RandomForestRegressor, *xgb_types)):
                with threadpool_limits(limits=1, user_api='blas'):
                    estimator.fit(X_train, y_train)
            else:
                estimator.fit(X_train, y_train)
        except (xgboost.core.XGBoostError, MemoryError, OSError, RuntimeError) as exc:
            if backend != 'cuda':
                raise
            use_gpu = False
            backend = 'cpu'
            print('CUDA fit unavailable; continuing with CPU XGBoost.')
            estimator = clone(estimator)
            continue
        if backend == 'cuda':
            actual_device = json.loads(estimator.get_booster().save_config())['learner']['generic_param']['device']
            if not str(actual_device).startswith('cuda'):
                use_gpu = False
                backend = 'cpu'
                set_estimator_backend(estimator, backend, xgb_types=xgb_types, device_supported=device_supported, n_jobs=n_jobs)
                destination = cache_path(backend) if cache_results else None
        # All scenario inputs are CPU-resident pandas frames. Keep inference on CPU
        # to avoid repeated host-to-device transfers for short hourly batches.
        if isinstance(estimator, xgb_types) and device_supported:
            estimator.set_params(device='cpu')
        estimator._thesis_fit_backend = backend
        if destination is not None and output_storage_mode == 'full' and not destination.exists():
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = destination.with_suffix(f'.{os.getpid()}.tmp')
                try:
                    joblib.dump(estimator, tmp, compress=0)
                    # Atomically publish without overwriting an existing cache.
                    os.link(tmp, destination)
                finally:
                    tmp.unlink(missing_ok=True)
            except OSError as exc:
                print(f'Model cache write skipped: {exc}')
        return estimator, use_gpu, {'action': 'fitted', 'backend': backend, 'cache': str(destination) if destination else None}
