"""
Helpers for pulling fields out of a batch without assuming its structure.

DataModules in this repo emit different batch structures (dicts such as
``{"forcing", "solution"}``, tuples such as ``(input, target)``, or nested
tuples such as ``((p, x, t, u), v)``). Tasks and callbacks use a *field spec*
to say where their data lives instead of hard-coding one structure.

A field spec is one of:

* a key or index, e.g. ``"forcing"`` or ``0`` -> ``batch["forcing"]``, ``batch[0]``
* a path, e.g. ``[0, 3]`` -> ``batch[0][3]``
* a list of paths, e.g. ``[[0, 0], [0, 3]]`` -> ``(batch[0][0], batch[0][3])``

All forms can be written directly in a LightningCLI yaml.
"""

from typing import Any, List, Union

Key = Union[int, str]  # int first so jsonargparse reads `0` as an index, not "0"
FieldSpec = Union[Key, List[Key], List[List[Key]]]


def _describe(obj: Any) -> str:
    if isinstance(obj, dict):
        return f"a dict with keys {list(obj.keys())}"
    if isinstance(obj, (list, tuple)):
        return f"a {type(obj).__name__} of length {len(obj)}"
    shape = getattr(obj, "shape", None)
    if shape is not None:
        return f"a {type(obj).__name__} of shape {tuple(shape)}"
    return f"a {type(obj).__name__}"


def select(batch: Any, spec: FieldSpec) -> Any:
    """Return the field(s) of ``batch`` described by ``spec`` (see module docstring)."""
    if isinstance(spec, (list, tuple)) and spec and isinstance(spec[0], (list, tuple)):
        return tuple(select(batch, s) for s in spec)

    path = list(spec) if isinstance(spec, (list, tuple)) else [spec]
    if not path:
        raise ValueError("Field spec must not be empty")

    obj = batch
    for depth, key in enumerate(path):
        try:
            obj = obj[key]
        except (KeyError, IndexError, TypeError) as err:
            where = "batch" if depth == 0 else f"batch{''.join(f'[{k!r}]' for k in path[:depth])}"
            raise KeyError(
                f"Field spec {spec!r}: cannot index {where} with {key!r}; "
                f"{where} is {_describe(obj)}"
            ) from err
    return obj
