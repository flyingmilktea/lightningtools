"""Imported before any training library, to explain how to install them."""

try:
    import hydra  # noqa: F401
    import lightning  # noqa: F401
    import loguru  # noqa: F401
    import munch  # noqa: F401
except ModuleNotFoundError as error:
    error.add_note("Training needs more packages, install lightningtools[train].")
    raise
