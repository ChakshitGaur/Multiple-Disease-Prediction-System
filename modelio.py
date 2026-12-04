"""Save and load models in the skops format instead of pickle.

Unpickling a file can run arbitrary code, so a tampered model file would take over the app. skops files are loaded
without executing anything, and only types on the allowlist below are accepted.
"""
from pathlib import Path

import skops.io as sio

# types a scikit-learn pipeline of ours legitimately stores (everything else in the file is scikit-learn / numpy
# types that skops already trusts)
ALLOWED_TYPES = {"numpy.dtype"}


def save_model(model, path):
    sio.dump(model, Path(path))


def load_model(path):
    path = Path(path)
    unknown = set(sio.get_untrusted_types(file=path)) - ALLOWED_TYPES
    if unknown:
        raise ValueError(f"{path.name} contains unexpected types: {', '.join(sorted(unknown))}")
    return sio.load(path, trusted=sorted(ALLOWED_TYPES))
