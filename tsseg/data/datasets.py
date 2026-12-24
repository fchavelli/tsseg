# SPDX-License-Identifier: AGPL-3.0-only
"""Dataset loaders of tsseg.

``load_mocap`` loads the MoCap trials bundled with the package. The remote
registry of ``fetch_dataset`` never held a dataset: it is deprecated, and pooch
is no longer imported by ``import tsseg``.
"""

import os
import warnings
from importlib.resources import files
from typing import Any, Literal, NoReturn, overload

import numpy as np
import pandas as pd

_REMOTE_DEPRECATION = (
    "is deprecated and will be removed in a future release: its remote "
    "registry never held a dataset. Load your data as (X, y) arrays; "
    "load_mocap loads the bundled MoCap trials."
)


def __getattr__(name: str) -> Any:
    # Module constants of the former pooch registry (PEP 562), built on access
    # so that importing this module does not need pooch.
    if name in ("CACHE_PATH", "VERSION", "GOODBOY"):
        warnings.warn(
            f"tsseg.data.datasets.{name} {_REMOTE_DEPRECATION}",
            FutureWarning,
            stacklevel=2,
        )
        if name == "VERSION":
            return "v1"
        import pooch

        cache_path = pooch.os_cache("tsseg")
        if name == "CACHE_PATH":
            return cache_path
        goodboy = pooch.create(
            path=cache_path,
            base_url="https://raw.githubusercontent.com/your_username/your_data_repo/main/",
            version="v1",
            version_dev="main",
            env="TSSEG_DATA_DIR",
        )
        goodboy.registry = {}
        return goodboy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# --- Internal utility functions ---


def _get_data_path() -> Any:
    """Returns the path to the data directory within the package."""
    return files("tsseg.data")


# --- Public API ---


def fetch_dataset(filename: str, unzip: bool = False) -> NoReturn:
    """
    Download a dataset of the remote registry (deprecated).

    The registry never held a dataset, so this function has always raised
    ``ValueError``. It emits a ``FutureWarning`` and will be removed in a
    future release. Load your data as ``(X, y)`` arrays; :func:`load_mocap`
    loads the bundled MoCap trials.

    Parameters
    ----------
    filename : str
        The name of the file to download.
    unzip : bool
        Unused.

    Raises
    ------
    ValueError
        Always: no dataset is registered.
    """
    warnings.warn(f"fetch_dataset {_REMOTE_DEPRECATION}", FutureWarning, stacklevel=2)
    raise ValueError(f"Dataset '{filename}' is not known. Available files: []")


def load_local_dataset(filename: str) -> pd.DataFrame:
    """
    Loads a small dataset included directly with the library.

    Parameters
    ----------
    filename : str
        The name of the file (e.g., 'my_data.csv') located in the `data` directory,
        including any subdirectories (e.g., 'mocap/86_01.csv').

    Returns
    -------
    data : pandas.DataFrame
        The loaded dataset.
    """
    data_path = _get_data_path()
    file_path = data_path.joinpath(filename)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Data file '{filename}' not found in the package data directory '{data_path}'. "
            "Verify the file path and your package installation."
        )
    return pd.read_csv(file_path, header=None)


# --- MoCap Dataset Loader ---
MOCAP_TRIALS = [
    f"86_{id}.csv" for id in ["01", "02", "03", "07", "08", "09", "10", "11", "14"]
]
MOCAP_COLUMN_NAMES = ["rhumerus_0", "lhumerus_0", "rfemur_0", "lfemur_0", "label"]


@overload
def load_mocap(
    trial: int | str = 0, return_X_y: Literal[True] = True
) -> tuple[np.ndarray, np.ndarray]: ...
@overload
def load_mocap(trial: int | str = 0, *, return_X_y: Literal[False]) -> pd.DataFrame: ...
@overload
def load_mocap(trial: int | str, return_X_y: Literal[False]) -> pd.DataFrame: ...
@overload
def load_mocap(
    trial: int | str = 0, return_X_y: bool = True
) -> tuple[np.ndarray, np.ndarray] | pd.DataFrame: ...
def load_mocap(
    trial: int | str = 0, return_X_y: bool = True
) -> tuple[np.ndarray, np.ndarray] | pd.DataFrame:
    """
    Loads a trial from the MoCap dataset and returns (X, y) arrays compatible with aeon/sklearn.

    Parameters
    ----------
    trial : int or str, default=0
        The identifier for the trial to load.
        - If int, it's the index in the list of available trials.
        - If str, it's the trial ID (e.g., '01', '07').
    return_X_y : bool, default=True
        If True, returns (X, y) arrays. If False, returns the full DataFrame.

    Returns
    -------
    X : np.ndarray, shape (n_timestamps, n_channels)
        The time series data (features only).
    y : np.ndarray, shape (n_timestamps,)
        The state labels for each timestamp.
    """
    if isinstance(trial, int):
        try:
            filename = MOCAP_TRIALS[trial]
        except IndexError:
            raise ValueError(
                f"Invalid trial index: {trial}. "
                f"Must be between 0 and {len(MOCAP_TRIALS) - 1}."
            ) from None
    elif isinstance(trial, str):
        trial_id = f"86_{trial}.csv"
        if trial_id not in MOCAP_TRIALS:
            raise ValueError(
                f"Invalid trial ID: '{trial}'. "
                f"Available trials: {[t.split('_')[1].split('.')[0] for t in MOCAP_TRIALS]}"
            )
        filename = trial_id
    else:
        raise TypeError(f"Type of 'trial' must be int or str, not {type(trial)}")

    # Prepend the subdirectory for mocap data
    full_path = os.path.join("mocap", filename)
    data = load_local_dataset(full_path)
    data.columns = MOCAP_COLUMN_NAMES

    if return_X_y:
        X = data.drop(columns=["label"]).to_numpy()
        y = data["label"].to_numpy()
        return X, y
    else:
        return data
