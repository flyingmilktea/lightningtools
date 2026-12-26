from lightningtools._reporter import Reporter, WandbWriter, Writer

reporter = Reporter()

__all__ = ["ReporterCallback", "WandbWriter", "Writer", "reporter"]


def __getattr__(name):
    # only on first use, so that lightningtools.runtime and model code can be imported
    # without any training dependency
    if name == "ReporterCallback":
        from lightningtools._reporter.callback import ReporterCallback

        return ReporterCallback
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
