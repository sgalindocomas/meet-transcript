from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import sys
import types
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, get_args, get_origin, get_type_hints


def _make_pydantic_shim() -> types.ModuleType:
    mod = types.ModuleType("pydantic")

    @dataclass
    class _FieldInfo:
        default: Any = ...
        default_factory: Optional[Callable[[], Any]] = None
        ge: Optional[float] = None
        le: Optional[float] = None

    def Field(
        default: Any = ...,
        *,
        default_factory: Optional[Callable[[], Any]] = None,
        ge: Optional[float] = None,
        le: Optional[float] = None,
        **_extra: Any,
    ) -> Any:
        return _FieldInfo(default=default, default_factory=default_factory, ge=ge, le=le)

    class BaseModel:
        def __init__(self, **kwargs: Any) -> None:
            cls = type(self)
            hints: Dict[str, Any] = {}
            for base in reversed(cls.__mro__):
                if base is BaseModel or base is object:
                    continue
                try:
                    hints.update(get_type_hints(base))
                except Exception:
                    hints.update(getattr(base, "__annotations__", {}))

            field_defs: Dict[str, Any] = {}
            for base in reversed(cls.__mro__):
                if base is BaseModel or base is object:
                    continue
                for name in getattr(base, "__annotations__", {}):
                    if name in base.__dict__:
                        field_defs[name] = base.__dict__[name]

            extra_keys = set(kwargs.keys()) - set(hints.keys())
            if extra_keys:
                pass  # match Pydantic v2 default extra='ignore'

            for name, ann in hints.items():
                default_val = field_defs.get(name, ...)
                if name in kwargs:
                    val = kwargs[name]
                elif isinstance(default_val, _FieldInfo):
                    if default_val.default_factory is not None:
                        val = default_val.default_factory()
                    elif default_val.default is not ...:
                        val = default_val.default
                    else:
                        raise ValueError(f"Missing required field: {name}")
                elif default_val is not ...:
                    val = default_val
                else:
                    raise ValueError(f"Missing required field: {name}")

                val = _validate_field(name, val, ann, default_val if isinstance(default_val, _FieldInfo) else None)
                setattr(self, name, val)

        def model_dump(self, exclude: Optional[set[str]] = None) -> Dict[str, Any]:
            excl = exclude or set()
            out: Dict[str, Any] = {}
            for base in reversed(type(self).__mro__):
                if base is BaseModel or base is object:
                    continue
                for name in getattr(base, "__annotations__", {}):
                    if name not in excl and hasattr(self, name):
                        out[name] = getattr(self, name)
            return out

        def model_dump_json(self, indent: Optional[int] = None) -> str:
            return json.dumps(self.model_dump(), indent=indent)

    def _validate_literal(name: str, val: Any, ann: Any) -> Any:
        origin = get_origin(ann)
        if origin is None:
            return val
        args = get_args(ann)
        # Handle Optional[Literal[...]] / Union[..., None]
        if type(None) in args:
            if val is None:
                return None
            non_none = [a for a in args if a is not type(None)]
            for sub in non_none:
                if str(get_origin(sub)).endswith("Literal"):
                    allowed = get_args(sub)
                    if val not in allowed:
                        raise ValueError(f"Invalid value {val!r} for {name}; expected {allowed}")
            return val
        if str(origin).endswith("Literal"):
            if val not in args:
                raise ValueError(f"Invalid value {val!r} for {name}; expected {args}")
        return val

    def _validate_field(name: str, val: Any, ann: Any, finfo: Optional[_FieldInfo]) -> Any:
        val = _validate_literal(name, val, ann)
        if finfo is not None and val is not None:
            if finfo.ge is not None and val < finfo.ge:
                raise ValueError(f"{name}={val} < ge={finfo.ge}")
            if finfo.le is not None and val > finfo.le:
                raise ValueError(f"{name}={val} > le={finfo.le}")
        return val

    mod.BaseModel = BaseModel  # type: ignore[attr-defined]
    mod.Field = Field  # type: ignore[attr-defined]
    return mod


def _make_pandas_shim() -> types.ModuleType:
    mod = types.ModuleType("pandas")

    class DataFrame:
        def __init__(self, data: Any = None, columns: Optional[List[str]] = None) -> None:
            self.columns = list(columns) if columns is not None else []
            if data is None:
                self._rows: List[Dict[str, Any]] = []
            elif isinstance(data, list):
                self._rows = [dict(r) for r in data]
                if not self.columns and self._rows:
                    self.columns = list(self._rows[0].keys())
            else:
                self._rows = []

        def __len__(self) -> int:
            return len(self._rows)

        @property
        def empty(self) -> bool:
            return len(self._rows) == 0

        def iterrows(self):
            for idx, row in enumerate(self._rows):
                yield idx, row

        def to_dict(self, orient: str = "records") -> List[Dict[str, Any]]:
            return [dict(r) for r in self._rows]

    mod.DataFrame = DataFrame  # type: ignore[attr-defined]
    return mod


def _make_fastapi_shims() -> Dict[str, types.ModuleType]:
    fastapi_mod = types.ModuleType("fastapi")
    cors_mod = types.ModuleType("fastapi.middleware.cors")
    mw_mod = types.ModuleType("fastapi.middleware")
    resp_mod = types.ModuleType("fastapi.responses")

    class HTTPException(Exception):
        def __init__(self, status_code: int, detail: Any = None) -> None:
            super().__init__(str(detail))
            self.status_code = status_code
            self.detail = detail

    class Request:
        def __init__(self, method: str, path: str, headers: Optional[Dict[str, str]] = None, query_params: Optional[Dict[str, str]] = None) -> None:
            self.method = method
            self.url = types.SimpleNamespace(path=path)
            self.headers = headers or {}
            self.query_params = query_params or {}

    class WebSocketDisconnect(Exception):
        pass

    class WebSocket:
        pass

    class FastAPI:
        def __init__(self, title: str = "", lifespan: Any = None) -> None:
            self.title = title
            self.lifespan = lifespan
            self.routes: Dict[tuple[str, str], Callable[..., Any]] = {}
            self.ws_routes: Dict[str, Callable[..., Any]] = {}

        def _register(self, method: str, path: str):
            def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
                self.routes[(method, path)] = fn
                return fn
            return _dec

        def get(self, path: str):
            return self._register("GET", path)

        def post(self, path: str):
            return self._register("POST", path)

        def put(self, path: str):
            return self._register("PUT", path)

        def patch(self, path: str):
            return self._register("PATCH", path)

        def delete(self, path: str):
            return self._register("DELETE", path)

        def websocket(self, path: str):
            def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
                self.ws_routes[path] = fn
                return fn
            return _dec

        def middleware(self, _kind: str):
            def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
                return fn
            return _dec

        def add_middleware(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    class CORSMiddleware:
        pass

    class JSONResponse:
        def __init__(self, status_code: int = 200, content: Any = None) -> None:
            self.status_code = status_code
            self.content = content

    class PlainTextResponse(str):
        pass

    class FileResponse:
        def __init__(self, path: str) -> None:
            self.path = path

    fastapi_mod.FastAPI = FastAPI  # type: ignore[attr-defined]
    fastapi_mod.HTTPException = HTTPException  # type: ignore[attr-defined]
    fastapi_mod.Request = Request  # type: ignore[attr-defined]
    fastapi_mod.WebSocket = WebSocket  # type: ignore[attr-defined]
    fastapi_mod.WebSocketDisconnect = WebSocketDisconnect  # type: ignore[attr-defined]
    cors_mod.CORSMiddleware = CORSMiddleware  # type: ignore[attr-defined]
    resp_mod.FileResponse = FileResponse  # type: ignore[attr-defined]
    resp_mod.JSONResponse = JSONResponse  # type: ignore[attr-defined]
    resp_mod.PlainTextResponse = PlainTextResponse  # type: ignore[attr-defined]

    return {
        "fastapi": fastapi_mod,
        "fastapi.middleware": mw_mod,
        "fastapi.middleware.cors": cors_mod,
        "fastapi.responses": resp_mod,
    }


def _make_watchdog_shims() -> Dict[str, types.ModuleType]:
    wd = types.ModuleType("watchdog")
    wd_events = types.ModuleType("watchdog.events")
    wd_observers = types.ModuleType("watchdog.observers")

    class FileSystemEventHandler:
        pass

    class Observer:
        def schedule(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def join(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    wd_events.FileSystemEventHandler = FileSystemEventHandler  # type: ignore[attr-defined]
    wd_observers.Observer = Observer  # type: ignore[attr-defined]
    return {
        "watchdog": wd,
        "watchdog.events": wd_events,
        "watchdog.observers": wd_observers,
    }


def install_missing_shims(names: List[str]) -> Dict[str, Any]:
    """Install lightweight shims ONLY for missing packages and return saved sys.modules entries."""
    saved: Dict[str, Any] = {}
    to_install: Dict[str, types.ModuleType] = {}

    for name in names:
        try:
            spec_exists = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            spec_exists = False
        if spec_exists or name in sys.modules:
            continue
        if name == "pydantic":
            to_install["pydantic"] = _make_pydantic_shim()
        elif name == "pandas":
            to_install["pandas"] = _make_pandas_shim()
        elif name == "fastapi":
            to_install.update(_make_fastapi_shims())
        elif name == "watchdog":
            to_install.update(_make_watchdog_shims())

    for key, mod in to_install.items():
        saved[key] = sys.modules.get(key)
        sys.modules[key] = mod
    return saved


def restore_shims(saved: Dict[str, Any]) -> None:
    for key, prev in saved.items():
        if prev is None:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = prev


def call_fastapi_route(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    if inspect.iscoroutinefunction(fn):
        return asyncio.run(fn(*args, **kwargs))
    return fn(*args, **kwargs)
