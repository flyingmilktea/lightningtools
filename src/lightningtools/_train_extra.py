"""Imported before any training library, to explain how to install them."""

from lightningtools._notes import add_note

try:
    import hydra  # noqa: F401
    import lightning  # noqa: F401
    import loguru  # noqa: F401
    import munch  # noqa: F401
except ModuleNotFoundError as error:
    add_note(error, "Training needs more packages, install lightningtools[train].")
    raise
