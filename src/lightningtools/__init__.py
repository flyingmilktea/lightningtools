def __getattr__(name):
    # created on first use, so that lightningtools.runtime can be imported without
    # any training dependency
    if name == "reporter":
        from lightningtools._reporter import Reporter

        globals()["reporter"] = Reporter()
        return globals()["reporter"]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
