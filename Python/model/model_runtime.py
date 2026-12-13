"""Explicit estimator backend and exact-fit cache utilities.

Importing defines helpers only. The notebooks choose workers, dtype, device,
cache directory/namespace and storage policy. CPU inference behaviour is
preserved. Returned events document device selection and cache use.
"""
from __future__ import annotations
from pathlib import Path
import os, json, platform, importlib.metadata, warnings
import csv
import hashlib
import shutil
import subprocess
import numpy as np
import joblib
import xgboost
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from threadpoolctl import threadpool_info, threadpool_limits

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
                 'xgboost', 'matplotlib', 'pyarrow', 'joblib', 'threadpoolctl', 'shap'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = 'not installed'
    return result

def execution_environment(*, inspect_gpu):
    """Capture numerical libraries and hardware without host identifiers or paths."""
    libraries = [{k: entry[k] for k in ('internal_api', 'user_api', 'version',
                                        'threading_layer', 'architecture', 'num_threads') if k in entry}
                 for entry in threadpool_info()]
    gpu = []
    if inspect_gpu:
        command = shutil.which('nvidia-smi')
        wsl_command = Path('/usr/lib/wsl/lib/nvidia-smi')
        if command is None and wsl_command.is_file():
            command = str(wsl_command)
        if command:
            try:
                report = subprocess.run(
                    [command, '--query-gpu=index,name,driver_version', '--format=csv,noheader,nounits'],
                    capture_output=True, text=True, timeout=5, check=True)
                gpu = [{'index': i, 'model': model, 'driver_version': driver}
                       for i, model, driver in csv.reader(report.stdout.splitlines(), skipinitialspace=True)]
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    build = xgboost.build_info()
    library = build.pop('libxgboost', None)
    if library:
        try:
            with open(library, 'rb') as stream:
                build['library_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
        except OSError:
            build['library_sha256'] = None
    return {'os': platform.system(), 'os_release': platform.release(),
            'machine': platform.machine(), 'processor': platform.processor(),
            'versions': package_versions(), 'xgboost_build': build,
            'numerical_libraries': libraries, 'gpus': gpu}


def xgboost_device(estimator):
    """Read the fitted XGBoost estimator's device from its booster configuration."""
    return json.loads(estimator.get_booster().save_config())['learner']['generic_param']['device']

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
        return xgboost_device(probe).startswith('cuda')
    except (xgboost.core.XGBoostError, OSError, RuntimeError, MemoryError,
            KeyError, ValueError, AttributeError):
        return False

def estimator_backend(estimator, *, xgb_types, device_supported, use_gpu):
    """Choose CUDA for a supported XGBoost estimator when GPU use is enabled.

    `xgb_types` defines the estimator families handled by the notebook.
    `device_supported` indicates support for explicit device settings and
    `use_gpu` indicates whether CUDA is available for this run.
    """
    if isinstance(estimator, xgb_types) and device_supported:
        return 'cuda' if use_gpu else 'cpu'
    return 'cpu'

def set_estimator_backend(estimator, backend, *, xgb_types, device_supported, n_jobs):
    """Set device and worker options on the XGBoost estimators handled by this notebook.

    `xgb_types` identifies those estimators. With explicit device support, use
    `backend` and the histogram tree method. Set `n_jobs` for those estimators
    even when the installed library lacks the device option.
    """
    if isinstance(estimator, xgb_types):
        if device_supported:
            estimator.set_params(device=backend, tree_method='hist', n_jobs=n_jobs)
        else:
            estimator.set_params(n_jobs=n_jobs)
    return estimator

def fit_cached_model(estimator, X_train, y_train, *, cache_dir, cache_namespace, feature_dtype, cache_results, output_storage_mode, xgb_types, device_supported, use_gpu, n_jobs, gpu_requested=None, environment=None):
    """Reuse an exact cached fit or fit the estimator, with CPU fallback for CUDA errors.

    `X_train` and `y_train` are the training data used to check cache identity.
    `cache_dir` and `cache_namespace` locate and separate caches. The
    `cache_results` and `output_storage_mode` settings control cache use and
    whether a new fit is saved. Use `feature_dtype` for tree model inputs.

    `xgb_types` selects which XGBoost estimators get explicit device settings.
    `device_supported`, `use_gpu` and `n_jobs` configure fitting.
    `gpu_requested` records the request separately from GPU availability.
    `environment` supplies version and hardware metadata for the cache key.

    Return the fitted estimator, the current CUDA availability flag, and a
    record of the actual fitting device, prediction device, and cache action.
    """
    if isinstance(estimator, (RandomForestRegressor, *xgb_types)):
        X_train = X_train.astype(feature_dtype, copy=False)
    # Cache lives in the project's own results folder, never in the input data.
    if environment is None:
        environment = execution_environment(inspect_gpu=use_gpu)
    if gpu_requested is None:
        gpu_requested = use_gpu
    is_xgb = isinstance(estimator, xgb_types)
    requested = 'cuda' if gpu_requested and is_xgb and device_supported else 'cpu'
    base_profile = {k: v for k, v in environment.items() if k != 'gpus'}

    def cache_path(backend):
        """Build the cache filename for `backend` from the exact fit and environment.

        Return None when caching is disabled or CUDA hardware metadata is missing.
        """
        if not cache_results or (backend == 'cuda' and not environment['gpus']):
            return None
        gpu_profile = (environment['gpus'], os.environ.get('CUDA_VISIBLE_DEVICES'),
                       os.environ.get('CUDA_DEVICE_ORDER')) if backend == 'cuda' else None
        # Include the target, timestamps, feature order, values, library versions and parameters.
        key = joblib.hash(('execution-profile-v2', cache_namespace, base_profile, gpu_profile,
                           feature_dtype, n_jobs, backend,
                           estimator.get_params(deep=True), X_train, y_train))
        return cache_dir / f'{key}.joblib'

    def event(action, fitted, backend, destination, fallback_reason):
        """Record a fit or cache hit with the actual training and prediction devices.

        Include the saved cache `destination` when present and the fallback reason
        when the fit had to use CPU.
        """
        prediction_device = xgboost_device(fitted) if is_xgb else 'cpu'
        return {'action': action, 'backend': backend, 'requested_backend': requested,
                'prediction_backend': 'cuda' if prediction_device.startswith('cuda') else 'cpu',
                'prediction_device': prediction_device,
                'cpu_fallback': requested == 'cuda' and backend == 'cpu',
                'fallback_reason': fallback_reason,
                'cache': str(destination) if destination else None,
                'cache_key': destination.stem if destination else None,
                'parameters': fitted.get_params(deep=False)}

    backend = estimator_backend(estimator, xgb_types=xgb_types, device_supported=device_supported, use_gpu=use_gpu)
    fallback_reason = 'CUDA probe unavailable or previous fit fell back' if requested != backend else None
    while True:
        set_estimator_backend(estimator, backend, xgb_types=xgb_types, device_supported=device_supported, n_jobs=n_jobs)
        destination = cache_path(backend)
        if destination is not None and destination.is_file():
            try:
                fitted = joblib.load(destination)
                if (getattr(fitted, '_thesis_fit_backend', None) == backend
                        and getattr(fitted, '_thesis_fit_cache_key', None) == destination.stem):
                    return fitted, use_gpu, event('reused', fitted, backend, destination, fallback_reason)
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
            fallback_reason = 'CUDA fit raised an error'
            print('CUDA fit unavailable; continuing with CPU XGBoost.')
            estimator = clone(estimator)
            continue
        if backend == 'cuda':
            if not xgboost_device(estimator).startswith('cuda'):
                use_gpu = False
                backend = 'cpu'
                fallback_reason = 'XGBoost reported CPU after requesting CUDA'
                set_estimator_backend(estimator, backend, xgb_types=xgb_types, device_supported=device_supported, n_jobs=n_jobs)
                # This fit began with CUDA parameters. Avoid publishing under a CPU cache key.
                destination = None
        # All scenario inputs are CPU-resident pandas frames. Keep inference on CPU
        # to avoid repeated host-to-device transfers for short hourly batches.
        if isinstance(estimator, xgb_types) and device_supported:
            estimator.set_params(device='cpu')
        estimator._thesis_fit_backend = backend
        if destination is not None and output_storage_mode == 'full' and not destination.exists():
            try:
                estimator._thesis_fit_cache_key = destination.stem
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = destination.with_suffix(f'.{os.getpid()}.tmp')
                try:
                    joblib.dump(estimator, tmp, compress=0)
                    # Atomically publish without overwriting an existing cache.
                    if os.name == 'nt':
                        os.rename(tmp, destination)
                    else:
                        os.link(tmp, destination)
                finally:
                    tmp.unlink(missing_ok=True)
            except OSError as exc:
                print(f'Model cache write skipped: {exc}')
        return estimator, use_gpu, event('fitted', estimator, backend, destination, fallback_reason)
