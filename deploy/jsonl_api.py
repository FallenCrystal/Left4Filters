#!/usr/bin/env python3
"""
Stdin/stdout JSONL API and stdout-to-stderr stream isolation for Left4FiltersModel.

All non-API output (logs, startup banners, third-party prints, and native C/C++ stdout)
is redirected to stderr so stdout remains strictly reserved for API output.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, TextIO

if TYPE_CHECKING:
    from l4filter import Left4Filter

_active_api_stream: TextIO | None = None


def _reject_non_json_constant(value: str) -> Any:
    raise ValueError(f"Invalid JSON constant: {value}")


def _parse_str_list(req: dict[str, Any], field: str, *, allow_empty: bool = True) -> list[str] | None:
    value = req.get(field)
    if value is None:
        return None
    if not isinstance(value, list) or any(
        not isinstance(item, str) or (not allow_empty and not item) for item in value
    ):
        kind = "non-empty strings" if not allow_empty else "strings"
        raise ValueError(f"{field} must be an array of {kind}")
    return value


def parse_predict_request(req: dict[str, Any], *, allow_paths: bool = True) -> dict[str, Any]:
    """Validate a JSON predict payload and convert it to Left4Filter.predict kwargs."""
    title = req.get("title")
    if title is not None and not isinstance(title, str):
        raise ValueError("title must be a string")
    description = req.get("description")
    if description is not None and not isinstance(description, str):
        raise ValueError("description must be a string")
    tags = _parse_str_list(req, "tags")
    texts = _parse_str_list(req, "texts")
    explain = req.get("explain", False)
    if not isinstance(explain, bool):
        raise ValueError("explain must be a boolean")

    image_b64 = req.get("image_base64")
    if image_b64 is not None and not isinstance(image_b64, str):
        raise ValueError("image_base64 must be a string")
    images_b64 = _parse_str_list(req, "images_base64", allow_empty=False)

    image_path = req.get("image")
    image_paths = _parse_str_list(req, "images", allow_empty=False)
    if allow_paths:
        if image_path is not None and not isinstance(image_path, str):
            raise ValueError("image must be a string")
        if image_path and image_b64:
            raise ValueError("specify at most one of image and image_base64")
        if image_paths and images_b64:
            raise ValueError("specify at most one of images and images_base64")
        image = image_path or (base64.b64decode(image_b64) if image_b64 else None)
        images = image_paths or ([base64.b64decode(value) for value in images_b64] if images_b64 else None)
    else:
        if image_path or image_paths:
            raise ValueError("local image paths are not supported over HTTP; use image_base64 or images_base64")
        image = base64.b64decode(image_b64) if image_b64 else None
        images = [base64.b64decode(value) for value in images_b64] if images_b64 else None

    return {
        "title": title or "",
        "description": description or "",
        "tags": tags or None,
        "image": image,
        "images": images,
        "texts": texts,
        "explain": explain,
    }


@contextmanager
def api_stdout_channel() -> Iterator[TextIO]:
    """Reserve original stdout for API output and route all other stdout writes to stderr."""
    global _active_api_stream
    if _active_api_stream is not None:
        yield _active_api_stream
        return

    orig_py_stdout = sys.stdout
    py_stderr = sys.stderr
    if orig_py_stdout is None or py_stderr is None:
        fallback = orig_py_stdout if orig_py_stdout is not None else py_stderr
        if fallback is None:
            with open(os.devnull, "w", encoding="utf-8") as devnull:
                _active_api_stream = devnull
                try:
                    yield devnull
                finally:
                    _active_api_stream = None
        else:
            _active_api_stream = fallback
            try:
                yield fallback
            finally:
                _active_api_stream = None
        return

    try:
        stdout_fd = orig_py_stdout.fileno()
        stderr_fd = py_stderr.fileno()
    except (AttributeError, io.UnsupportedOperation, ValueError):
        sys.stdout = py_stderr
        _active_api_stream = orig_py_stdout
        try:
            yield orig_py_stdout
        finally:
            _active_api_stream = None
            sys.stdout = orig_py_stdout
        return

    orig_py_stdout.flush()
    py_stderr.flush()
    saved_stdout_fd = os.dup(stdout_fd)
    try:
        api_stream = os.fdopen(saved_stdout_fd, "w", encoding="utf-8", errors="replace", buffering=1)
    except Exception:
        os.close(saved_stdout_fd)
        raise

    try:
        os.dup2(stderr_fd, stdout_fd)
        sys.stdout = py_stderr
        _active_api_stream = api_stream
        yield api_stream
    finally:
        _active_api_stream = None
        try:
            api_stream.flush()
        except (BrokenPipeError, OSError):
            pass
        try:
            sys.stdout.flush()
        except (BrokenPipeError, OSError):
            pass
        os.dup2(saved_stdout_fd, stdout_fd)
        sys.stdout = orig_py_stdout
        try:
            api_stream.close()
        except (BrokenPipeError, OSError):
            pass


@contextmanager
def redirect_stdout_to_stderr() -> Iterator[None]:
    """Redirect Python and OS-level stdout writes to stderr."""
    with api_stdout_channel():
        yield


def write_api_line(stream: TextIO, line: str) -> bool:
    """Write one API line and flush immediately; return False on broken pipe."""
    try:
        stream.write(line + "\n")
        stream.flush()
        return True
    except BrokenPipeError:
        return False


def _model_metadata(clf: Left4Filter) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "model": clf.config.get("model_name", "Left4FiltersModel"),
        "vision_provider": clf.vision_provider,
    }
    if "version" in clf.config:
        meta["version"] = clf.config["version"]
    return meta


def handle_jsonl_request(clf: Left4Filter, req: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Execute one parsed JSONL request object and return (response_dict, should_exit)."""
    op = req.get("op") if "op" in req else "predict"
    if op is None:
        op = "predict"
    if not isinstance(op, str):
        raise ValueError("op must be a string")
    if op == "predict":
        return clf.predict(**parse_predict_request(req, allow_paths=True)), False
    if op == "health":
        return {"status": "ok", **_model_metadata(clf)}, False
    if op == "shutdown":
        return {"status": "shutting_down"}, True
    raise ValueError(f"unknown op: {op!r}")


def _readline_utf8(stdin: TextIO) -> tuple[str | None, UnicodeDecodeError | None]:
    buf = getattr(stdin, "buffer", None)
    if buf is not None:
        raw = buf.readline()
        if not raw:
            return None, None
        try:
            return raw.decode("utf-8"), None
        except UnicodeDecodeError as exc:
            return "", exc
    line = stdin.readline()
    if line == "":
        return None, None
    return line, None


def serve_jsonl(
    clf: Left4Filter,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> None:
    """Serve line-delimited JSON requests over stdin and stdout."""
    with ExitStack() as stack:
        api_out = stdout if stdout is not None else stack.enter_context(api_stdout_channel())
        in_stream = sys.stdin if stdin is None else stdin
        ready_line = json.dumps({"event": "ready", **_model_metadata(clf)}, ensure_ascii=False, allow_nan=False)
        if not write_api_line(api_out, ready_line):
            return
        if in_stream is None:
            return
        while True:
            try:
                line, decode_err = _readline_utf8(in_stream)
            except KeyboardInterrupt:
                return
            if line is None:
                return
            if decode_err is not None:
                err_line = json.dumps({"error": str(decode_err)}, ensure_ascii=False, allow_nan=False)
                if not write_api_line(api_out, err_line):
                    return
                continue
            stripped = line.strip()
            if not stripped:
                continue

            req_id: Any = None
            should_exit = False
            try:
                req = json.loads(stripped, parse_constant=_reject_non_json_constant)
                if not isinstance(req, dict):
                    raise ValueError("request must be a JSON object")
                req_id = req.get("id")
                res, should_exit = handle_jsonl_request(clf, req)
                if req_id is not None:
                    res = {**res, "id": req_id}
                out_line = json.dumps(res, ensure_ascii=False, allow_nan=False)
            except Exception as exc:
                err_res: dict[str, Any] = {"error": str(exc)}
                if req_id is not None:
                    err_res["id"] = req_id
                out_line = json.dumps(err_res, ensure_ascii=False, allow_nan=False)
                should_exit = False

            if not write_api_line(api_out, out_line):
                return
            if should_exit:
                return


def main() -> None:
    try:
        from l4filter import (
            DEFAULT_VISION_CACHE_SIZE,
            VISION_PROVIDER_ENV,
            VISION_PROVIDERS,
            Left4Filter,
            VisionProviderError,
        )
    except ImportError:
        from deploy.l4filter import (
            DEFAULT_VISION_CACHE_SIZE,
            VISION_PROVIDER_ENV,
            VISION_PROVIDERS,
            Left4Filter,
            VisionProviderError,
        )

    ap = argparse.ArgumentParser(description="Left4FiltersModel stdin/stdout JSONL server")
    ap.add_argument("--model-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument(
        "--vision-provider", choices=VISION_PROVIDERS,
        help=f"Vision encoder provider. Defaults to {VISION_PROVIDER_ENV} or cpu.",
    )
    ap.add_argument(
        "--vision-cache-size", type=int, default=DEFAULT_VISION_CACHE_SIZE,
        help="Maximum cached image batches per process. Defaults to %(default)s. Use 0 to disable caching.",
    )
    args = ap.parse_args()

    with api_stdout_channel() as api_out:
        try:
            clf = Left4Filter(
                args.model_dir,
                num_threads=args.threads,
                vision_cache_size=args.vision_cache_size,
                vision_provider=args.vision_provider,
            )
        except (VisionProviderError, ValueError, OSError) as exc:
            ap.error(str(exc))
        serve_jsonl(clf, stdout=api_out)


if __name__ == "__main__":
    main()
