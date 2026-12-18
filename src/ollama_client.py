"""Minimal, reproducible local Ollama HTTP API client (Phase 2).

Enforces local loopback endpoints only, stateless single-turn requests, explicit
generation parameters, reference-summary isolation, and structured preservation
of raw responses, timings, and failure conditions (no silent retries).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from src.config import (
    ALLOWED_LOCAL_HOSTS,
    ConfigValidationError,
    PROVISIONAL_OLLAMA_ENDPOINT,
)


class OllamaClientError(RuntimeError):
    """Base error for local Ollama client failures."""


class ReferenceLeakageError(ValueError):
    """Raised when an evaluation reference path or text is detected in generation input."""


@dataclass(frozen=True)
class GenerationOptions:
    """Explicit Ollama generation options for a single stateless request."""

    num_ctx: int
    temperature: float
    seed: int
    num_predict: int
    think: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.num_ctx, bool) or not isinstance(self.num_ctx, int) or self.num_ctx < 128:
            raise ConfigValidationError("num_ctx must be an integer >= 128.")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not (0.0 <= float(self.temperature) <= 2.0)
        ):
            raise ConfigValidationError("temperature must be between 0.0 and 2.0.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ConfigValidationError("seed must be a non-negative integer.")
        if (
            isinstance(self.num_predict, bool)
            or not isinstance(self.num_predict, int)
            or self.num_predict <= 0
        ):
            raise ConfigValidationError("num_predict must be a positive integer.")
        if self.num_predict >= self.num_ctx:
            raise ConfigValidationError("num_predict must be strictly less than num_ctx.")
        if not isinstance(self.think, bool):
            raise ConfigValidationError("think must be a boolean.")

    def to_ollama_options(self) -> dict[str, Any]:
        return {
            "num_ctx": self.num_ctx,
            "temperature": self.temperature,
            "seed": self.seed,
            "num_predict": self.num_predict,
        }


@dataclass(frozen=True)
class OllamaResponseRecord:
    """Structured record of an Ollama /api/chat response, preserving raw payload."""

    ok: bool
    status: str
    model_tag: str
    content: str
    thinking: str
    done: bool
    done_reason: str | None
    prompt_eval_count: int | None
    prompt_eval_duration_ns: int | None
    eval_count: int | None
    eval_duration_ns: int | None
    load_duration_ns: int | None
    total_duration_ns: int | None
    cached_tokens: int | None
    prompt_tokens_per_sec: float | None
    eval_tokens_per_sec: float | None
    error: str | None
    warnings: tuple[str, ...]
    raw_response: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "model_tag": self.model_tag,
            "content": self.content,
            "thinking": self.thinking,
            "done": self.done,
            "done_reason": self.done_reason,
            "prompt_eval_count": self.prompt_eval_count,
            "prompt_eval_duration_ns": self.prompt_eval_duration_ns,
            "eval_count": self.eval_count,
            "eval_duration_ns": self.eval_duration_ns,
            "load_duration_ns": self.load_duration_ns,
            "total_duration_ns": self.total_duration_ns,
            "cached_tokens": self.cached_tokens,
            "prompt_tokens_per_sec": self.prompt_tokens_per_sec,
            "eval_tokens_per_sec": self.eval_tokens_per_sec,
            "error": self.error,
            "warnings": list(self.warnings),
            "raw_response": self.raw_response,
        }


def validate_local_endpoint(endpoint: str) -> str:
    """Ensure endpoint uses http/https on a local loopback host only."""
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ConfigValidationError("endpoint must be a non-empty URL string.")
    parsed = urlparse(endpoint)
    if parsed.scheme not in {"http", "https"}:
        raise ConfigValidationError(
            f"endpoint must use http or https scheme, got {parsed.scheme!r}."
        )
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_LOCAL_HOSTS:
        raise ConfigValidationError(
            f"Only local loopback Ollama endpoints are permitted ({sorted(ALLOWED_LOCAL_HOSTS)}); "
            f"got host {host!r}."
        )
    return endpoint.rstrip("/")


def ensure_not_reference_path(path: Path) -> None:
    """Reject any path inside data/references/ from entering generation inputs."""
    parts = [part.lower() for part in path.parts]
    if "references" in parts:
        raise ReferenceLeakageError(
            f"Evaluation reference path {str(path)!r} is strictly prohibited as a generation input."
        )


def compute_rate_tokens_per_sec(token_count: int | None, duration_ns: int | None) -> float | None:
    """Compute tokens/second from token count and nanosecond duration."""
    if token_count is None or duration_ns is None or duration_ns <= 0:
        return None
    return round(token_count / (duration_ns / 1e9), 4)


def parse_chat_response(
    raw: dict[str, Any],
    *,
    requested_model: str,
    think_expected: bool,
) -> OllamaResponseRecord:
    """Parse and validate a raw Ollama /api/chat JSON response."""
    if not isinstance(raw, dict):
        return OllamaResponseRecord(
            ok=False,
            status="malformed_response",
            model_tag=requested_model,
            content="",
            thinking="",
            done=False,
            done_reason=None,
            prompt_eval_count=None,
            prompt_eval_duration_ns=None,
            eval_count=None,
            eval_duration_ns=None,
            load_duration_ns=None,
            total_duration_ns=None,
            cached_tokens=None,
            prompt_tokens_per_sec=None,
            eval_tokens_per_sec=None,
            error="Response payload is not a JSON object.",
            warnings=(),
            raw_response=None,
        )

    if "error" in raw and raw["error"]:
        return OllamaResponseRecord(
            ok=False,
            status="api_error",
            model_tag=str(raw.get("model") or requested_model),
            content="",
            thinking="",
            done=bool(raw.get("done", False)),
            done_reason=raw.get("done_reason"),
            prompt_eval_count=raw.get("prompt_eval_count"),
            prompt_eval_duration_ns=raw.get("prompt_eval_duration"),
            eval_count=raw.get("eval_count"),
            eval_duration_ns=raw.get("eval_duration"),
            load_duration_ns=raw.get("load_duration"),
            total_duration_ns=raw.get("total_duration"),
            cached_tokens=raw.get("prompt_cache_hit_tokens") or raw.get("cached_tokens"),
            prompt_tokens_per_sec=None,
            eval_tokens_per_sec=None,
            error=str(raw["error"]),
            warnings=(),
            raw_response=raw,
        )

    message = raw.get("message")
    if not isinstance(message, dict):
        return OllamaResponseRecord(
            ok=False,
            status="malformed_response",
            model_tag=str(raw.get("model") or requested_model),
            content="",
            thinking="",
            done=bool(raw.get("done", False)),
            done_reason=raw.get("done_reason"),
            prompt_eval_count=raw.get("prompt_eval_count"),
            prompt_eval_duration_ns=raw.get("prompt_eval_duration"),
            eval_count=raw.get("eval_count"),
            eval_duration_ns=raw.get("eval_duration"),
            load_duration_ns=raw.get("load_duration"),
            total_duration_ns=raw.get("total_duration"),
            cached_tokens=raw.get("prompt_cache_hit_tokens") or raw.get("cached_tokens"),
            prompt_tokens_per_sec=None,
            eval_tokens_per_sec=None,
            error="Missing or malformed 'message' object in Ollama response.",
            warnings=(),
            raw_response=raw,
        )

    content = message.get("content")
    content_str = content if isinstance(content, str) else ""
    thinking = message.get("thinking")
    thinking_str = thinking if isinstance(thinking, str) else ""

    done = bool(raw.get("done", False))
    done_reason = raw.get("done_reason")
    prompt_eval_count = raw.get("prompt_eval_count")
    prompt_eval_duration_ns = raw.get("prompt_eval_duration")
    eval_count = raw.get("eval_count")
    eval_duration_ns = raw.get("eval_duration")
    load_duration_ns = raw.get("load_duration")
    total_duration_ns = raw.get("total_duration")
    cached_tokens = raw.get("prompt_cache_hit_tokens")
    if cached_tokens is None:
        cached_tokens = raw.get("cached_tokens")

    warnings: list[str] = []
    if not think_expected:
        if thinking_str.strip():
            warnings.append("Unexpected non-empty 'message.thinking' output when think=false.")
        if "<think>" in content_str or "</think>" in content_str:
            warnings.append("Unexpected '<think>' tag found inside response content when think=false.")

    status = "completed"
    ok = True
    error: str | None = None

    if not done:
        ok = False
        status = "incomplete_generation"
        error = f"Generation did not finish (done=False, done_reason={done_reason!r})."
    elif not content_str.strip():
        ok = False
        status = "empty_response"
        error = "Model returned empty content."
    elif done_reason == "length":
        status = "truncated_by_num_predict"
        warnings.append("Generation stopped due to num_predict limit (done_reason='length').")
    elif warnings:
        status = "completed_with_warnings"

    return OllamaResponseRecord(
        ok=ok,
        status=status,
        model_tag=str(raw.get("model") or requested_model),
        content=content_str,
        thinking=thinking_str,
        done=done,
        done_reason=done_reason,
        prompt_eval_count=prompt_eval_count if isinstance(prompt_eval_count, int) else None,
        prompt_eval_duration_ns=prompt_eval_duration_ns if isinstance(prompt_eval_duration_ns, int) else None,
        eval_count=eval_count if isinstance(eval_count, int) else None,
        eval_duration_ns=eval_duration_ns if isinstance(eval_duration_ns, int) else None,
        load_duration_ns=load_duration_ns if isinstance(load_duration_ns, int) else None,
        total_duration_ns=total_duration_ns if isinstance(total_duration_ns, int) else None,
        cached_tokens=cached_tokens if isinstance(cached_tokens, int) else None,
        prompt_tokens_per_sec=compute_rate_tokens_per_sec(prompt_eval_count, prompt_eval_duration_ns),
        eval_tokens_per_sec=compute_rate_tokens_per_sec(eval_count, eval_duration_ns),
        error=error,
        warnings=tuple(warnings),
        raw_response=raw,
    )


class LocalOllamaClient:
    """Minimal stateless HTTP client for a local Ollama server."""

    def __init__(
        self,
        endpoint: str = PROVISIONAL_OLLAMA_ENDPOINT,
        timeout_seconds: float = 300.0,
        forbidden_reference_substrings: tuple[str, ...] = (),
    ) -> None:
        self.endpoint = validate_local_endpoint(endpoint)
        if timeout_seconds <= 0:
            raise ConfigValidationError("timeout_seconds must be positive.")
        self.timeout_seconds = float(timeout_seconds)
        self._forbidden_reference_substrings = tuple(
            s for s in forbidden_reference_substrings if s and len(s) >= 40
        )

    def build_chat_payload(
        self,
        *,
        model_tag: str,
        user_prompt: str,
        options: GenerationOptions,
        system_prompt: str | None = None,
        keep_alive: str | int | None = None,
    ) -> dict[str, Any]:
        """Construct a stateless single-turn /api/chat payload with reference-leakage checks."""
        if not model_tag or not model_tag.strip():
            raise ConfigValidationError("model_tag must be a non-empty string.")
        if not user_prompt or not user_prompt.strip():
            raise ConfigValidationError("user_prompt must be a non-empty string.")

        combined = (system_prompt or "") + "\n" + user_prompt
        for snippet in self._forbidden_reference_substrings:
            if snippet in combined:
                raise ReferenceLeakageError(
                    "Detected evaluation reference text inside generation request payload."
                )

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload: dict[str, Any] = {
            "model": model_tag,
            "messages": messages,
            "stream": False,
            "think": options.think,
            "options": options.to_ollama_options(),
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        return payload

    def chat(
        self,
        *,
        model_tag: str,
        user_prompt: str,
        options: GenerationOptions,
        system_prompt: str | None = None,
        keep_alive: str | int | None = None,
    ) -> OllamaResponseRecord:
        """Execute a single stateless /api/chat request without silent retries."""
        payload = self.build_chat_payload(
            model_tag=model_tag,
            user_prompt=user_prompt,
            options=options,
            system_prompt=system_prompt,
            keep_alive=keep_alive,
        )
        url = f"{self.endpoint}/api/chat"
        req = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=self.timeout_seconds) as resp:
                body = resp.read().decode("utf-8")
        except HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            return OllamaResponseRecord(
                ok=False,
                status="http_error",
                model_tag=model_tag,
                content="",
                thinking="",
                done=False,
                done_reason=None,
                prompt_eval_count=None,
                prompt_eval_duration_ns=None,
                eval_count=None,
                eval_duration_ns=None,
                load_duration_ns=None,
                total_duration_ns=None,
                cached_tokens=None,
                prompt_tokens_per_sec=None,
                eval_tokens_per_sec=None,
                error=f"HTTP {exc.code}: {err_body or exc.reason}",
                warnings=(),
                raw_response=None,
            )
        except (URLError, TimeoutError, OSError) as exc:
            return OllamaResponseRecord(
                ok=False,
                status="connection_or_timeout_error",
                model_tag=model_tag,
                content="",
                thinking="",
                done=False,
                done_reason=None,
                prompt_eval_count=None,
                prompt_eval_duration_ns=None,
                eval_count=None,
                eval_duration_ns=None,
                load_duration_ns=None,
                total_duration_ns=None,
                cached_tokens=None,
                prompt_tokens_per_sec=None,
                eval_tokens_per_sec=None,
                error=f"Request failed: {exc}",
                warnings=(),
                raw_response=None,
            )

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            return OllamaResponseRecord(
                ok=False,
                status="malformed_json",
                model_tag=model_tag,
                content="",
                thinking="",
                done=False,
                done_reason=None,
                prompt_eval_count=None,
                prompt_eval_duration_ns=None,
                eval_count=None,
                eval_duration_ns=None,
                load_duration_ns=None,
                total_duration_ns=None,
                cached_tokens=None,
                prompt_tokens_per_sec=None,
                eval_tokens_per_sec=None,
                error=f"Malformed JSON response: {exc}",
                warnings=(),
                raw_response=None,
            )

        return parse_chat_response(
            parsed,
            requested_model=model_tag,
            think_expected=options.think,
        )

    def get_running_models(self) -> list[dict[str, Any]]:
        """Query /api/ps to inspect currently loaded models and VRAM/CPU split."""
        req = Request(f"{self.endpoint}/api/ps", method="GET")
        with urlopen(req, timeout=15.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("models", [])
        return models if isinstance(models, list) else []

    def unload_model(self, model_tag: str) -> None:
        """Unload a model from Ollama memory via keep_alive=0 (no inference)."""
        req = Request(
            f"{self.endpoint}/api/generate",
            data=json.dumps({"model": model_tag, "prompt": "", "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=30.0) as resp:
                resp.read()
        except (HTTPError, URLError, TimeoutError, OSError):
            pass
