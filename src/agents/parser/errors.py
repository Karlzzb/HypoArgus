"""Parser integrity errors that must fail a job instead of entering stage fallback."""


class ArgumentLocationError(ValueError):
    """An Argument is missing a verified canonical source-paragraph binding."""
