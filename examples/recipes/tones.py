"""Loads a dataset in small steps, as one would with audio files."""

import math

import torch
from models import SIZE


def list_tones(count):
    """One row for each sample, such as the path of a file and its label."""
    return [{"pitch": i % SIZE + 1, "label": i % SIZE} for i in range(count)]


def load_wave(pitch, length=32):
    time = torch.arange(length) / length
    return {"wave": torch.sin(2 * math.pi * pitch * time)}


def add_noise(wave, level):
    return {"wave": wave + torch.randn_like(wave) * level}


def spectrum(wave):
    bands = torch.fft.rfft(wave).abs()[1 : SIZE + 1]
    return {"bands": bands, "energy": bands.pow(2).mean()}
