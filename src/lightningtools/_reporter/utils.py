from pathlib import Path

import numpy as np


def get_file_under_current_path(path, extension):
    return sorted(list(Path(path).rglob("*." + extension)))


def save_figure_to_numpy(fig, spectrogram=False):
    # save it to a numpy array.
    fig.canvas.draw()
    data = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    if spectrogram:
        return data
    data = np.transpose(data, (2, 0, 1))
    return data
