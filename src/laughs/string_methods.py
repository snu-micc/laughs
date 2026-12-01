from __future__ import annotations

import ctypes
from typing import Callable


_PATCHED = False


class _MappingProxyObject(ctypes.Structure):
    _fields_ = [
        ("ob_refcnt", ctypes.c_ssize_t),
        ("ob_type", ctypes.c_void_p),
        ("mapping", ctypes.py_object),
    ]


def _add_method(cls: type, name: str, func: Callable) -> None:
    proxy = _MappingProxyObject.from_address(id(cls.__dict__))
    proxy.mapping[name] = func
    ctypes.pythonapi.PyType_Modified(ctypes.py_object(cls))


def _encode_smiles_method(self: str) -> str:
    from .encoder import LaughsEncoder

    return LaughsEncoder().to_laughs(str(self))


def _decode_laughs_method(self: str) -> str:
    from .decoder import LaughsDecoder

    return LaughsDecoder().to_smiles(str(self))


def install_string_methods() -> None:
    global _PATCHED
    if _PATCHED:
        return

    if not hasattr(str, "encode_smiles"):
        _add_method(str, "encode_smiles", _encode_smiles_method)
    if not hasattr(str, "decode_laughs"):
        _add_method(str, "decode_laughs", _decode_laughs_method)

    _PATCHED = True
