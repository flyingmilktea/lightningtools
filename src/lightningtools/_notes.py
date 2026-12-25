def add_note(error, note):
    """error.add_note, which only exists since python 3.11."""
    if hasattr(error, "add_note"):
        error.add_note(note)
    else:
        error.args = ("\n".join([*map(str, error.args), note]),)
