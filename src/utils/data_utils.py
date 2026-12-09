
import dataclasses
import json
import math
import os
import tempfile
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar, Union, get_args, get_origin

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

T = TypeVar("T")

_REPLACE_RETRY_DELAYS = (0.05, 0.1, 0.2, 0.4, 0.8)


def get_last_valid_value(
    arr: NDArray | Any | None,
    default: float | None = None
) -> float | None:

    if arr is None:
        return default

    if isinstance(arr, (int, float)):
        return float(arr) if not math.isnan(arr) else default

    if len(arr) == 0:
        return default

    if arr.dtype == object:
        try:
            arr = arr.astype(float)
        except (ValueError, TypeError):
            return default

    n = len(arr)  # type: ignore
    for idx in range(n - 1, -1, -1):
        val = arr[idx]  # type: ignore
        if not math.isnan(val):
            return float(val)

    return default


def last_or_scalar(value: Any) -> Any:

    if isinstance(value, (int, float)):
        return value
    try:
        return value[-1] if len(value) > 0 else value
    except TypeError:
        return value


def get_last_n_valid(arr: NDArray | Any | None, n: int) -> NDArray:

    if arr is None or len(arr) == 0 or n <= 0:
        return np.array([], dtype=float)

    if arr.dtype == object:
        try:
            arr = arr.astype(float)
        except (ValueError, TypeError):
            return np.array([], dtype=float)

    valid_vals = []
    for idx in range(len(arr) - 1, -1, -1):  # type: ignore
        val = arr[idx]  # type: ignore
        if not math.isnan(val):
            valid_vals.append(val)
            if len(valid_vals) == n:
                break

    if not valid_vals:
        return np.array([], dtype=float)

    valid_vals.reverse()
    return np.array(valid_vals, dtype=arr.dtype)  # type: ignore


def get_indicator_value(td: dict, key: str) -> float | str:

    try:
        value = td.get(key)
        match value:
            case bool():
                return "N/A"
            case int() | float() as val if not (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
                return float(val)
            case [single]:
                return float(single)
            case [*_, last]:
                return float(last)
            case _:
                return "N/A"
    except (TypeError, ValueError, IndexError):
        return "N/A"


_PRIMITIVE_TYPES = {str, int, bool, type(None)}
_PRIMITIVE_DEFAULTS = {float: 0.0, int: 0, str: "", bool: False}


@dataclasses.dataclass(slots=True)
class _DataclassFieldMeta:
    target_type: Any
    unwrapped_type: Any
    is_optional: bool
    is_primitive: bool


class SerializableMixin:
    @staticmethod
    @lru_cache(maxsize=128)
    def _get_dataclass_field_meta(dataclass_type: type) -> dict[str, _DataclassFieldMeta]:
        if not dataclasses.is_dataclass(dataclass_type):
            raise TypeError(f"{dataclass_type.__name__} must be a dataclass to use SerializableMixin")

        meta = {}
        for f in dataclasses.fields(dataclass_type):
            target = f.type
            origin = get_origin(target)
            args = get_args(target)

            is_opt = False
            unwrapped = target

            if origin is Union and None.__class__ in args:
                is_opt = True
                non_none = [a for a in args if a is not None.__class__]
                if len(non_none) == 1:
                    unwrapped = non_none[0]

            is_prim = (unwrapped in _PRIMITIVE_TYPES or unwrapped is float)
            meta[f.name] = _DataclassFieldMeta(
                target_type=target,
                unwrapped_type=unwrapped,
                is_optional=is_opt,
                is_primitive=is_prim,
            )
        return meta

    @staticmethod
    def _dataclass_dict_factory(data: list[tuple[str, Any]]) -> dict[str, Any]:
        return {
            key: value.isoformat() if isinstance(value, datetime) else value
            for key, value in data
        }

    def to_dict(self) -> dict[str, Any]:

        return dataclasses.asdict(self, dict_factory=self._dataclass_dict_factory)  # type: ignore

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:

        fields_meta = cls._get_dataclass_field_meta(cls)
        init_args = {}

        for key, value in data.items():
            meta = fields_meta.get(key)
            if meta is not None:
                init_args[key] = cls._convert_value_fast(value, meta)

        return cls(**init_args)

    @classmethod
    def _convert_value_fast(cls, value: Any, meta: _DataclassFieldMeta) -> Any:
        if value is None:
            if not meta.is_optional and meta.unwrapped_type in _PRIMITIVE_DEFAULTS:
                return _PRIMITIVE_DEFAULTS[meta.unwrapped_type]
            return None

        val_type = type(value)
        if meta.is_primitive and val_type is meta.unwrapped_type:
            return value

        return cls._convert_value(value, meta.target_type)

    @staticmethod
    def _convert_value(value: Any, target_type: type) -> Any:

        if value is None:
            origin = get_origin(target_type)
            if origin is not Union and target_type in _PRIMITIVE_DEFAULTS:
                return _PRIMITIVE_DEFAULTS[target_type]
            return None

        origin = get_origin(target_type)
        args = get_args(target_type)

        if origin is Union and None.__class__ in args:
            non_none_args = [arg for arg in args if arg is not None.__class__]
            if len(non_none_args) == 1:
                return SerializableMixin._convert_value(value, non_none_args[0])

        if (origin is list or target_type is list) and isinstance(value, list):
            if args:
                item_type = args[0]
                return [SerializableMixin._convert_value(item, item_type) for item in value]
            return value

        if (origin is tuple or target_type is tuple) and isinstance(value, (list, tuple)):
            if len(args) == 2 and args[1] is Ellipsis:
                return tuple(SerializableMixin._convert_value(item, args[0]) for item in value)
            if args:
                return tuple(
                    SerializableMixin._convert_value(item, args[index]) if index < len(args) else item
                    for index, item in enumerate(value)
                )
            return tuple(
                tuple(item) if isinstance(item, (list, tuple)) else item
                for item in value
            )

        if target_type is datetime and isinstance(value, str):
            try:
                value = datetime.fromisoformat(value)
            except ValueError:
                raise ValueError(
                    f"Cannot convert {value!r} to datetime for field of type {target_type}"
                ) from None

        if dataclasses.is_dataclass(target_type) and isinstance(value, dict):
            return target_type.from_dict(value) if issubclass(target_type, SerializableMixin) else target_type(**value)

        return value


def serialize_for_json(obj: Any) -> Any:

    obj_type = type(obj)
    if obj_type in _PRIMITIVE_TYPES:
        return obj
    if obj_type is float:
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: serialize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [serialize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if obj_type is datetime or isinstance(obj, datetime):
        return obj.isoformat()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        if hasattr(obj, "to_dict"):
            return serialize_for_json(obj.to_dict())  # type: ignore[reportAttributeAccessIssue]
        return serialize_for_json(dataclasses.asdict(obj))
    if isinstance(obj, np.generic):
        val = obj.item()
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        return val
    return str(obj)


def atomic_update_json(
    path: str | Path,
    updater,
    *,
    ensure_ascii: bool = True,
    fsync: bool = False,
) -> Any:

    target = Path(os.path.abspath(path))
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_name = ""
    try:
        current = None
        if target.exists():
            try:
                with target.open(encoding="utf-8") as stream:
                    current = json.load(stream)
            except ValueError:
                current = None
        data = updater(current)
        with tempfile.NamedTemporaryFile(
            delete=False, mode="w", encoding="utf-8", dir=str(target.parent), suffix=".tmp"
        ) as stream:
            temp_name = stream.name
            json.dump(data, stream, indent=2, ensure_ascii=ensure_ascii)
            if fsync:
                stream.flush()
                os.fsync(stream.fileno())
        attempts = len(_REPLACE_RETRY_DELAYS) + 1
        for attempt in range(attempts):
            try:
                os.replace(temp_name, target)
                break
            except PermissionError:
                if attempt == attempts - 1:
                    raise
                time.sleep(_REPLACE_RETRY_DELAYS[attempt])
        return data
    except Exception:
        if temp_name:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
        raise


def atomic_write_json(
    path: str | Path,
    data: Any,
    *,
    ensure_ascii: bool = True,
    fsync: bool = False,
) -> None:

    atomic_update_json(path, lambda _current: data, ensure_ascii=ensure_ascii, fsync=fsync)

