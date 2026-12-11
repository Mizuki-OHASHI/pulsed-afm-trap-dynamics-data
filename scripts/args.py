"""Small parser for boolean flags and string key=value arguments."""

from collections.abc import Sequence


def parse_args(args: Sequence[str], bool_keys: Sequence[str]) -> dict[str, bool | str]:
    """Omitted bool keys are False; other keys require a string value."""
    options: dict[str, bool | str] = dict.fromkeys(bool_keys, False)
    seen = set()
    for arg in args:
        key, separator, value = arg.partition("=")
        if not key or key in seen:
            raise ValueError(f"Empty or repeated argument: {key!r}")
        if key in bool_keys:
            if not separator:
                value = "1"
            if value not in ("0", "1"):
                raise ValueError(f"Expected {key}=0 or {key}=1, got {arg!r}")
            options[key] = value == "1"
        else:
            if not separator:
                raise ValueError(f"Non-boolean argument requires key=value: {key}")
            options[key] = value
        seen.add(key)
    return options
