"""Exact GGUF byte-level BPE tokenizer and context-window analysis (Phase 2).

Loads the embedded GGUF vocabulary, BPE merges, token types, and chat template
directly from local Ollama metadata (/api/tags and /api/show?verbose=true)
without requiring external tokenizer downloads or cloud services.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import re
import sys
from typing import Any
import unicodedata
from urllib.request import Request, urlopen

from src.config import ConfigValidationError, PROVISIONAL_OLLAMA_ENDPOINT


class TokenizerError(RuntimeError):
    """Raised when tokenizer loading, encoding, or budget validation fails."""


class ContextBudgetError(ValueError):
    """Raised when a formatted request + reserved output exceeds context limits."""


@lru_cache(maxsize=1)
def _bytes_to_unicode() -> dict[int, str]:
    """Return the standard GPT-2 byte-to-unicode reversible mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _build_unicode_class_ranges(prefixes: tuple[str, ...]) -> str:
    """Build a compact regex character-class body for Unicode general categories."""
    ranges: list[str] = []
    start: int | None = None
    prev: int | None = None

    def _escape_char(cp: int) -> str:
        ch = chr(cp)
        if ch in "\\-[]^":
            return "\\" + ch
        return ch

    for cp in range(sys.maxunicode + 1):
        cat = unicodedata.category(chr(cp))
        if cat and cat[0] in prefixes:
            if start is None:
                start = cp
                prev = cp
            elif cp == prev + 1:
                prev = cp
            else:
                if start == prev:
                    ranges.append(_escape_char(start))
                else:
                    ranges.append(f"{_escape_char(start)}-{_escape_char(prev)}")
                start = cp
                prev = cp

    if start is not None and prev is not None:
        if start == prev:
            ranges.append(_escape_char(start))
        else:
            ranges.append(f"{_escape_char(start)}-{_escape_char(prev)}")

    return "".join(ranges)


@lru_cache(maxsize=2)
def get_pretokenizer_regex(ggml_pre: str) -> re.Pattern[str]:
    r"""Compile the exact pre-tokenization regex for supported GGUF pre-tokenizers.

    Supported ``ggml_pre`` values:
    - ``qwen2``: Qwen2/Qwen3 pre-tokenizer with single-digit numbers (\p{N}).
    - ``granite-docling``: Classic GPT-2 pre-tokenizer regex used by IBM Granite 4.2.
    """
    letters = _build_unicode_class_ranges(("L",))
    numbers = _build_unicode_class_ranges(("N",))

    if ggml_pre == "qwen2":
        pattern = (
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
            rf"|[^\r\n{letters}{numbers}]?[{letters}]+"
            rf"|[{numbers}]"
            rf"| ?[^\s{letters}{numbers}]+[\r\n]*"
            r"|\s*[\r\n]+"
            r"|\s+(?!\S)"
            r"|\s+"
        )
        return re.compile(pattern)

    if ggml_pre == "granite-docling":
        pattern = (
            r"'s|'t|'re|'ve|'m|'ll|'d"
            rf"| ?[{letters}]+"
            rf"| ?[{numbers}]+"
            rf"| ?[^\s{letters}{numbers}]+"
            r"|\s+(?!\S)"
            r"|\s+"
        )
        return re.compile(pattern)

    raise TokenizerError(
        f"Unsupported tokenizer.ggml.pre={ggml_pre!r}; supported: 'qwen2', 'granite-docling'."
    )


def get_qwen2_pretokenizer_regex() -> re.Pattern[str]:
    """Backward-compatible helper returning the Qwen2/Qwen3 pre-tokenizer regex."""
    return get_pretokenizer_regex("qwen2")


@dataclass(frozen=True)
class TokenizerProvenance:
    """Provenance metadata for an instantiated GGUF tokenizer."""

    model_tag: str
    model_digest: str | None
    ggml_model: str
    ggml_pre: str
    vocab_size: int
    merges_count: int
    non_normal_token_count: int
    add_bos_token: bool
    bos_token_id: int | None
    eos_token_id: int | None
    tokens_sha256: str
    merges_sha256: str
    token_types_sha256: str
    reported_max_context_length: int | None
    implementation: str = "pure_python_gguf_bpe_qwen2"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_tag": self.model_tag,
            "model_digest": self.model_digest,
            "ggml_model": self.ggml_model,
            "ggml_pre": self.ggml_pre,
            "vocab_size": self.vocab_size,
            "merges_count": self.merges_count,
            "non_normal_token_count": self.non_normal_token_count,
            "add_bos_token": self.add_bos_token,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "tokens_sha256": self.tokens_sha256,
            "merges_sha256": self.merges_sha256,
            "token_types_sha256": self.token_types_sha256,
            "reported_max_context_length": self.reported_max_context_length,
            "implementation": self.implementation,
        }


class GGUFBPETokenizer:
    """Exact byte-level BPE tokenizer initialized from GGUF tokenizer arrays."""

    def __init__(
        self,
        *,
        tokens: list[str],
        merges: list[str],
        token_types: list[int] | None,
        provenance: TokenizerProvenance,
        template: str = "",
    ) -> None:
        if provenance.ggml_model != "gpt2":
            raise TokenizerError(
                f"Unsupported tokenizer.ggml.model={provenance.ggml_model!r}; expected 'gpt2'."
            )
        if provenance.ggml_pre not in {"qwen2", "granite-docling"}:
            raise TokenizerError(
                f"Unsupported tokenizer.ggml.pre={provenance.ggml_pre!r}; "
                "expected 'qwen2' or 'granite-docling'."
            )

        self.provenance = provenance
        self.template = template
        self._tokens = tokens
        self._token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(tokens)}
        self._bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, merge in enumerate(merges):
            parts = merge.split(" ")
            if len(parts) == 2:
                self._bpe_ranks[(parts[0], parts[1])] = rank

        self._byte_encoder = _bytes_to_unicode()
        self._pre_regex = get_pretokenizer_regex(provenance.ggml_pre)
        self._bpe_cache: dict[str, tuple[int, ...]] = {}

        # Special/control tokens (GGUF token_type != 1, e.g., 3=CONTROL, 4=USER_DEFINED)
        self._special_tokens: dict[str, int] = {}
        if token_types is not None and len(token_types) == len(tokens):
            for idx, (tok, ttype) in enumerate(zip(tokens, token_types)):
                if ttype != 1 and tok:
                    self._special_tokens[tok] = idx

        if self._special_tokens:
            # Longest-first alternation ensures exact matching for overlapping special tokens
            sorted_specials = sorted(self._special_tokens.keys(), key=len, reverse=True)
            self._special_regex: re.Pattern[str] | None = re.compile(
                "(" + "|".join(re.escape(tok) for tok in sorted_specials) + ")"
            )
        else:
            self._special_regex = None

    @classmethod
    def from_ollama(
        cls,
        model_tag: str,
        endpoint: str = PROVISIONAL_OLLAMA_ENDPOINT,
        timeout: float = 30.0,
    ) -> GGUFBPETokenizer:
        """Load the exact embedded GGUF tokenizer from a local Ollama server."""
        base = endpoint.rstrip("/")

        # Query /api/tags to obtain exact model digest
        tags_req = Request(f"{base}/api/tags", method="GET")
        digest: str | None = None
        with urlopen(tags_req, timeout=timeout) as resp:
            tags_data = json.loads(resp.read().decode("utf-8"))
        for item in tags_data.get("models", []):
            if item.get("name") == model_tag or item.get("model") == model_tag:
                digest = item.get("digest")
                break

        # Query /api/show with verbose=True to extract embedded GGUF tokenizer arrays
        show_req = Request(
            f"{base}/api/show",
            data=json.dumps({"name": model_tag, "verbose": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(show_req, timeout=timeout) as resp:
            show_data = json.loads(resp.read().decode("utf-8"))

        model_info = show_data.get("model_info", {}) or {}
        tokens = model_info.get("tokenizer.ggml.tokens")
        merges = model_info.get("tokenizer.ggml.merges")
        token_types = model_info.get("tokenizer.ggml.token_type")
        ggml_model = model_info.get("tokenizer.ggml.model")
        ggml_pre = model_info.get("tokenizer.ggml.pre")

        if not isinstance(tokens, list) or not isinstance(merges, list):
            raise TokenizerError(
                f"Model {model_tag!r} did not expose GGUF tokens/merges via /api/show?verbose=true."
            )

        max_ctx: int | None = None
        for key, value in model_info.items():
            if key.endswith(".context_length") and isinstance(value, int):
                max_ctx = value
                break

        non_normal = (
            sum(1 for t in token_types if t != 1)
            if isinstance(token_types, list)
            else 0
        )

        provenance = TokenizerProvenance(
            model_tag=model_tag,
            model_digest=digest,
            ggml_model=str(ggml_model),
            ggml_pre=str(ggml_pre),
            vocab_size=len(tokens),
            merges_count=len(merges),
            non_normal_token_count=non_normal,
            add_bos_token=bool(model_info.get("tokenizer.ggml.add_bos_token", False)),
            bos_token_id=model_info.get("tokenizer.ggml.bos_token_id"),
            eos_token_id=model_info.get("tokenizer.ggml.eos_token_id"),
            tokens_sha256=hashlib.sha256("\n".join(tokens).encode("utf-8")).hexdigest(),
            merges_sha256=hashlib.sha256("\n".join(merges).encode("utf-8")).hexdigest(),
            token_types_sha256=(
                hashlib.sha256(",".join(map(str, token_types)).encode("utf-8")).hexdigest()
                if isinstance(token_types, list)
                else ""
            ),
            reported_max_context_length=max_ctx,
            implementation=f"pure_python_gguf_bpe_{ggml_pre}",
        )

        return cls(
            tokens=tokens,
            merges=merges,
            token_types=token_types if isinstance(token_types, list) else None,
            provenance=provenance,
            template=show_data.get("template", "") or "",
        )

    def _bpe_encode_piece(self, piece: str) -> tuple[int, ...]:
        """Encode a single pre-tokenized piece via cached byte-level BPE."""
        cached = self._bpe_cache.get(piece)
        if cached is not None:
            return cached

        byte_mapped = "".join(self._byte_encoder[b] for b in piece.encode("utf-8"))
        if not byte_mapped:
            return ()

        word = list(byte_mapped)
        if len(word) == 1:
            token_id = self._token_to_id.get(word[0])
            if token_id is None:
                raise TokenizerError(f"Single-byte symbol {word[0]!r} missing from vocabulary.")
            result = (token_id,)
            self._bpe_cache[piece] = result
            return result

        ranks = self._bpe_ranks
        while len(word) > 1:
            best_pair: tuple[str, str] | None = None
            best_rank: int | None = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break

            first, second = best_pair
            new_word: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        ids: list[int] = []
        for sym in word:
            tid = self._token_to_id.get(sym)
            if tid is None:
                raise TokenizerError(f"Merged BPE symbol {sym!r} missing from vocabulary.")
            ids.append(tid)

        result = tuple(ids)
        self._bpe_cache[piece] = result
        return result

    def encode(
        self,
        text: str,
        *,
        allow_special_tokens: bool = False,
        add_bos: bool | None = None,
    ) -> list[int]:
        """Encode text into exact token IDs.

        Args:
            text: Input string.
            allow_special_tokens: If False (default for raw documents), special
                token strings like '<|im_start|>' are encoded as literal text.
                If True (for formatted chat requests), control tokens are parsed
                as single special token IDs.
            add_bos: Override whether BOS is prepended; defaults to GGUF's
                tokenizer.ggml.add_bos_token.
        """
        should_add_bos = self.provenance.add_bos_token if add_bos is None else add_bos
        ids: list[int] = []
        if should_add_bos and self.provenance.bos_token_id is not None:
            ids.append(self.provenance.bos_token_id)

        if not text:
            return ids

        if allow_special_tokens and self._special_regex is not None:
            segments = self._special_regex.split(text)
        else:
            segments = [text]

        for seg in segments:
            if not seg:
                continue
            if allow_special_tokens and seg in self._special_tokens:
                ids.append(self._special_tokens[seg])
            else:
                for match in self._pre_regex.finditer(seg):
                    ids.extend(self._bpe_encode_piece(match.group(0)))

        return ids

    def count_tokens(
        self,
        text: str,
        *,
        allow_special_tokens: bool = False,
        add_bos: bool | None = None,
    ) -> int:
        """Return exact token count for ``text``."""
        return len(
            self.encode(
                text,
                allow_special_tokens=allow_special_tokens,
                add_bos=add_bos,
            )
        )

    def format_chat_prompt(
        self,
        *,
        system_prompt: str | None,
        user_prompt: str,
        think: bool = False,
    ) -> str:
        """Render the exact chat prompt string matching this model's Ollama template.

        Distinguishes between:
        - Go template with IsThinkSet/Think (e.g., qwen3:8b-q4_K_M), which appends
          ' /no_think' and '<think>\\n\\n</think>\\n\\n' when think=False and uses
          '<|im_start|>system\\n\\n{system}<|im_end|>\\n'.
        - Granite 4.2 Jinja2 template with enable_thinking (e.g., granite4.2:8b-q4_K_M),
          which renders '<|im_start|>system\\n{system}<|im_end|>\\n' and
          '<|im_start|>assistant\\n<think></think>' when think=False.
        - Standard ChatML Jinja2 template (e.g., qwen3:4b-instruct-2507-q4_K_M),
          which renders '<|im_start|>system\\n{system}<|im_end|>\\n' and
          '<|im_start|>assistant\\n'.
        """
        uses_go_think_template = "$.IsThinkSet" in self.template and "/no_think" in self.template
        uses_granite_think_template = (
            "enable_thinking" in self.template and "<think></think>" in self.template
        )

        parts: list[str] = []
        if uses_go_think_template:
            if system_prompt:
                parts.append(f"<|im_start|>system\n\n{system_prompt}<|im_end|>\n")
            suffix = " /think" if think else " /no_think"
            parts.append(f"<|im_start|>user\n{user_prompt}{suffix}<|im_end|>\n")
            if think:
                parts.append("<|im_start|>assistant\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        elif uses_granite_think_template:
            if system_prompt:
                parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
            parts.append(f"<|im_start|>user\n{user_prompt}<|im_end|>\n")
            if think:
                parts.append("<|im_start|>assistant\n<think>\n")
            else:
                parts.append("<|im_start|>assistant\n<think></think>")
        else:
            if system_prompt:
                parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
            parts.append(f"<|im_start|>user\n{user_prompt}<|im_end|>\n")
            parts.append("<|im_start|>assistant\n")

        return "".join(parts)

    def count_chat_request_tokens(
        self,
        *,
        system_prompt: str | None,
        user_prompt: str,
        think: bool = False,
    ) -> dict[str, Any]:
        """Count exact tokens for a formatted chat request and its components."""
        formatted = self.format_chat_prompt(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            think=think,
        )
        formatted_tokens = self.count_tokens(formatted, allow_special_tokens=True)
        system_raw_tokens = self.count_tokens(system_prompt or "", allow_special_tokens=False)
        user_raw_tokens = self.count_tokens(user_prompt, allow_special_tokens=False)
        template_overhead = formatted_tokens - system_raw_tokens - user_raw_tokens
        return {
            "formatted_prompt_tokens": formatted_tokens,
            "system_raw_tokens": system_raw_tokens,
            "user_raw_tokens": user_raw_tokens,
            "template_and_special_overhead_tokens": template_overhead,
            "think": think,
        }


def validate_context_budget(
    *,
    formatted_prompt_tokens: int,
    reserved_output_tokens: int,
    configured_num_ctx: int,
    model_max_context_length: int | None = None,
) -> dict[str, Any]:
    """Validate that a complete request plus reserved output fits inside context limits."""
    if formatted_prompt_tokens < 0 or reserved_output_tokens <= 0 or configured_num_ctx <= 0:
        raise ConfigValidationError(
            "formatted_prompt_tokens must be >= 0; reserved_output_tokens and configured_num_ctx must be > 0."
        )

    if model_max_context_length is not None and configured_num_ctx > model_max_context_length:
        raise ContextBudgetError(
            f"configured_num_ctx ({configured_num_ctx}) exceeds model_max_context_length "
            f"({model_max_context_length})."
        )

    total_required = formatted_prompt_tokens + reserved_output_tokens
    headroom = configured_num_ctx - total_required
    if total_required > configured_num_ctx:
        raise ContextBudgetError(
            f"Request budget overflow: formatted_prompt_tokens ({formatted_prompt_tokens}) + "
            f"reserved_output_tokens ({reserved_output_tokens}) = {total_required} > "
            f"configured_num_ctx ({configured_num_ctx})."
        )

    return {
        "fits": True,
        "formatted_prompt_tokens": formatted_prompt_tokens,
        "reserved_output_tokens": reserved_output_tokens,
        "total_required_tokens": total_required,
        "configured_num_ctx": configured_num_ctx,
        "model_max_context_length": model_max_context_length,
        "remaining_headroom_tokens": headroom,
        "utilization_ratio": round(total_required / configured_num_ctx, 4),
    }


def analyze_document_context(
    *,
    document_tokens: int,
    configured_num_ctx: int,
    model_max_context_length: int,
) -> dict[str, Any]:
    """Compute exact exceedance ratios of a document against configured and max context."""
    if document_tokens < 0 or configured_num_ctx <= 0 or model_max_context_length <= 0:
        raise ConfigValidationError("Token counts and context lengths must be positive.")

    return {
        "document_tokens": document_tokens,
        "configured_num_ctx": configured_num_ctx,
        "model_max_context_length": model_max_context_length,
        "exceeds_configured_ctx": document_tokens > configured_num_ctx,
        "exceeds_model_max_ctx": document_tokens > model_max_context_length,
        "ratio_to_configured_ctx": round(document_tokens / configured_num_ctx, 4),
        "ratio_to_model_max_ctx": round(document_tokens / model_max_context_length, 4),
    }
