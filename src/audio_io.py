"""
Audio loading helpers.

TorchAudio 2.9+ routes ``torchaudio.load`` through TorchCodec, which requires the
separate ``torchcodec`` package. To keep the prototype runnable without that
dependency (especially on Windows), we load files with **librosa** and resample
to the model's target sample rate.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import NDArray


def load_mono_float32(path: str, target_sr: int) -> NDArray[np.float32]:
    """
    Load audio as mono float32 at ``target_sr`` (1D array).

    Avoids ``torchaudio.load`` on TorchAudio 2.9+, which requires ``torchcodec``.
    """
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError(
            "Loading audio requires librosa. Install with: pip install librosa"
        ) from exc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        y, _ = librosa.load(path, sr=target_sr, mono=True)
    return y.astype(np.float32)
