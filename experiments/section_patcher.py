"""Partial-section atomic patcher with immutable spans & preprocessor guards.

Designed for M3 `binary_fuse_filter` optimization starting from `best_t0.h`
(or any derived archive parent):
  - Exposes ONLY 4 editable sections: `helpers8`, `binary_fuse8_populate`,
    `helpers16`, `binary_fuse16_populate`.
  - Keeps structs, `allocate`, `contain`, `hash_batch`, `serialize`,
    `deserialize`, `pack`, `unpack` byte-for-byte immutable.
  - Enforces explicit `parent_sha256` verification before patching.
  - Rejects unknown fields, empty patches, and preprocessor/macro overrides
    that could shadow immutable symbols or include external headers.
  - Refuses any `judge/reference` path fail-closed.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

ALLOWED_PATCH_FIELDS = frozenset(
    {"helpers8", "binary_fuse8_populate", "helpers16", "binary_fuse16_populate", "hypothesis"}
)
CODE_FIELDS = ("helpers8", "binary_fuse8_populate", "helpers16", "binary_fuse16_populate")

_FUSE8_ANCHOR_BEFORE = "many duplicated keys.\n"
_FUSE16_DIVIDER = "\n\n//////////////////\n// fuse16\n//////////////////"
_FUSE16_ANCHOR_AFTER = "\n\nstatic inline size_t binary_fuse16_serialization_bytes("

# Immutable identifiers / allocation hooks that editable sections must never
# redefine or shadow via preprocessor directives.
_PROTECTED_SYMBOLS = frozenset(
    {
        "binary_fuse8_t",
        "binary_fuse16_t",
        "binary_fuse8_s",
        "binary_fuse16_s",
        "binary_hashes_t",
        "binary_fuse8_allocate",
        "binary_fuse16_allocate",
        "binary_fuse8_contain",
        "binary_fuse16_contain",
        "binary_fuse8_free",
        "binary_fuse16_free",
        "binary_fuse8_size_in_bytes",
        "binary_fuse16_size_in_bytes",
        "binary_fuse8_hash_batch",
        "binary_fuse16_hash_batch",
        "binary_fuse8_hash",
        "binary_fuse16_hash",
        "binary_fuse8_fingerprint",
        "binary_fuse16_fingerprint",
        "binary_fuse_mix_split",
        "binary_fuse_murmur64",
        "binary_fuse_rng_splitmix64",
        "binary_fuse_mulhi",
        "binary_fuse_mod3",
        "binary_fuse_sort_and_remove_dup",
        "binary_fuse_calculate_segment_length",
        "binary_fuse_calculate_size_factor",
        "malloc",
        "calloc",
        "realloc",
        "free",
        "memcpy",
        "memset",
        "printf",
        "fprintf",
        "puts",
        "putchar",
        "stdout",
        "stderr",
        "static",
        "inline",
        "bool",
        "uint8_t",
        "uint16_t",
        "uint32_t",
        "uint64_t",
    }
)

_PP_LINE_RE = re.compile(r"^\s*#\s*(\w+)(.*)$")
_C_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_TOKEN_PASTE_RE = re.compile(r"##")
_DISALLOWED_DIRECTIVES = frozenset(
    {"include", "include_next", "pragma", "define", "undef", "line", "error", "warning"}
)
_STDIO_CALL_RE = re.compile(r"\b(?:printf|fprintf|puts|putchar|fwrite|fflush)\s*\(")

SUBMIT_PATCH_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_filter_patch",
        "description": (
            "Submit a targeted partial-section C99 patch against the current parent header. "
            "Omitted sections stay identical to the parent. Provide at least one code section. "
            "Do NOT include preprocessor directives (#define/#include/#pragma/#undef) or modify "
            "structs/allocate/contain/serialize/pack."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "hypothesis": {
                    "type": "string",
                    "description": "One-sentence description of the single optimization or bugfix being tested.",
                },
                "helpers8": {
                    "type": "string",
                    "description": "Optional replacement static inline C99 helpers placed right before binary_fuse8_populate (no binary_fuse16_t here).",
                },
                "binary_fuse8_populate": {
                    "type": "string",
                    "description": "Optional replacement full definition of `static inline bool binary_fuse8_populate(uint64_t *keys, uint32_t size, binary_fuse8_t *filter) { ... }`.",
                },
                "helpers16": {
                    "type": "string",
                    "description": "Optional replacement static inline C99 helpers placed right before binary_fuse16_populate.",
                },
                "binary_fuse16_populate": {
                    "type": "string",
                    "description": "Optional replacement full definition of `static inline bool binary_fuse16_populate(uint64_t *keys, uint32_t size, binary_fuse16_t *filter) { ... }`.",
                },
            },
            "additionalProperties": False,
        },
    },
}


class ReferenceLeakError(ValueError):
    """Raised if any loader is pointed at `judge/reference/`."""


def guard_not_reference_path(path: Path | str) -> None:
    norm = str(path).replace("\\", "/").lower()
    if "judge/reference" in norm or "/reference/include/" in norm:
        raise ReferenceLeakError(f"Refusing to read judge/reference path: {path}")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def strip_c_comments(text: str) -> str:
    return _C_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n") if "\n" in m.group(0) else " ", text)


def normalized_code_sha256(text: str) -> str:
    """SHA-256 of comment-stripped, whitespace-collapsed C code (blocks formatting-only no-ops)."""
    stripped = strip_c_comments(text)
    collapsed = re.sub(r"\s+", " ", stripped).strip()
    return sha256_text(collapsed)


def _split_helpers_and_populate(body: str, fn_name: str) -> tuple[str, str]:
    pattern = re.compile(rf"static\s+inline\s+bool\s+{re.escape(fn_name)}\s*\(")
    matches = list(pattern.finditer(body))
    if len(matches) != 1:
        raise ValueError(f"expected exactly 1 definition of {fn_name}, found {len(matches)}")
    idx = matches[0].start()
    return body[:idx].strip(), body[idx:].strip()


@dataclass(frozen=True)
class HeaderSections:
    prefix: str
    helpers8: str
    pop8: str
    middle: str
    helpers16: str
    pop16: str
    suffix: str

    def render(self) -> str:
        s8 = f"{self.helpers8.strip()}\n\n{self.pop8.strip()}" if self.helpers8.strip() else self.pop8.strip()
        s16 = f"{self.helpers16.strip()}\n\n{self.pop16.strip()}" if self.helpers16.strip() else self.pop16.strip()
        return f"{self.prefix}{s8}{self.middle}{s16}{self.suffix}"

    @property
    def sha256(self) -> str:
        return sha256_text(self.render())


@dataclass(frozen=True)
class PatchResult:
    ok: bool
    header_text: str | None
    header_sha256: str
    sections: HeaderSections | None
    changed_fields: tuple[str, ...]
    hypothesis: str
    error: str = ""


def parse_header_sections(header_text: str) -> HeaderSections:
    """Split a working `binaryfusefilter.h` into immutable spans + 4 editable sections."""
    div_idx = header_text.find(_FUSE16_DIVIDER)
    if div_idx < 0 or header_text.find(_FUSE16_DIVIDER, div_idx + 1) >= 0:
        raise ValueError("expected exactly 1 fuse16 divider marker")

    before_div = header_text[:div_idx]
    anchor8_pos = before_div.rfind(_FUSE8_ANCHOR_BEFORE)
    if anchor8_pos < 0:
        raise ValueError("missing fuse8 anchor comment before binary_fuse8_populate")
    prefix = before_div[: anchor8_pos + len(_FUSE8_ANCHOR_BEFORE)]
    sec8_raw = before_div[anchor8_pos + len(_FUSE8_ANCHOR_BEFORE) :]
    helpers8, pop8 = _split_helpers_and_populate(sec8_raw, "binary_fuse8_populate")

    after_div = header_text[div_idx:]
    suf_idx = after_div.find(_FUSE16_ANCHOR_AFTER)
    if suf_idx < 0 or after_div.find(_FUSE16_ANCHOR_AFTER, suf_idx + 1) >= 0:
        raise ValueError("expected exactly 1 binary_fuse16_serialization_bytes anchor")
    before_suf = after_div[:suf_idx]
    suffix = after_div[suf_idx:]

    anchor16_pos = before_suf.rfind(_FUSE8_ANCHOR_BEFORE)
    if anchor16_pos < 0:
        raise ValueError("missing fuse16 anchor comment before binary_fuse16_populate")
    middle = before_suf[: anchor16_pos + len(_FUSE8_ANCHOR_BEFORE)]
    sec16_raw = before_suf[anchor16_pos + len(_FUSE8_ANCHOR_BEFORE) :]
    helpers16, pop16 = _split_helpers_and_populate(sec16_raw, "binary_fuse16_populate")

    parsed = HeaderSections(
        prefix=prefix,
        helpers8=helpers8,
        pop8=pop8,
        middle=middle,
        helpers16=helpers16,
        pop16=pop16,
        suffix=suffix,
    )
    # Sanity check exact round-trip up to trivial trailing/inter-section blank lines.
    if parsed.prefix != prefix or parsed.middle != middle or parsed.suffix != suffix:
        raise ValueError("immutable span mismatch")
    return parsed


def load_parent_header(path: Path | str) -> tuple[str, HeaderSections]:
    guard_not_reference_path(path)
    text = Path(path).read_text(encoding="utf-8")
    sections = parse_header_sections(text)
    return sections.render(), sections


def _check_preprocessor_and_safety(field_name: str, code: str) -> str:
    """Block preprocessor directives, macro shadowing, token-pasting, and stdout calls."""
    if not code.strip():
        return ""
    stripped = strip_c_comments(code)
    for lineno, line in enumerate(stripped.splitlines(), 1):
        m = _PP_LINE_RE.match(line)
        if m:
            directive = m.group(1)
            rest = m.group(2).strip()
            if directive in _DISALLOWED_DIRECTIVES:
                # Provide crisp specific error for protected symbols.
                first_ident = rest.split("(")[0].split()[0] if rest else ""
                if directive in ("define", "undef") and first_ident in _PROTECTED_SYMBOLS:
                    return f"{field_name}:{lineno}: preprocessor #{directive} overrides protected symbol {first_ident!r}"
                return f"{field_name}:{lineno}: preprocessor directive #{directive} is disallowed inside editable sections"
            return f"{field_name}:{lineno}: preprocessor directive #{directive} is disallowed inside editable sections"
        if _TOKEN_PASTE_RE.search(line):
            return f"{field_name}:{lineno}: token-pasting operator '##' is disallowed inside editable sections"
    if _STDIO_CALL_RE.search(stripped):
        return f"{field_name}: stdio calls (printf/fprintf/puts/putchar/fwrite/fflush) are disallowed"
    return ""


def _has_single_expected_def(code: str, fn_name: str) -> str:
    stripped = strip_c_comments(code)
    pattern = re.compile(rf"static\s+inline\s+bool\s+{re.escape(fn_name)}\s*\(")
    cnt = len(pattern.findall(stripped))
    if cnt != 1:
        return f"{fn_name} section must contain exactly 1 `static inline bool {fn_name}(...)` definition (found {cnt})"
    return ""


def apply_partial_patch(
    parent_header: str,
    args: object,
    *,
    expected_parent_sha256: str,
) -> PatchResult:
    """Validate and apply a partial-section tool patch atomically against `parent_header`."""
    actual_sha = sha256_text(parent_header)
    if actual_sha != expected_parent_sha256:
        return PatchResult(
            False,
            None,
            actual_sha,
            None,
            (),
            "",
            f"parent_sha256 mismatch: expected {expected_parent_sha256[:16]}, got {actual_sha[:16]}",
        )
    if not isinstance(args, dict):
        return PatchResult(False, None, actual_sha, None, (), "", "tool arguments must be a JSON object")

    unknown = sorted(set(args.keys()) - ALLOWED_PATCH_FIELDS)
    if unknown:
        return PatchResult(False, None, actual_sha, None, (), "", f"unknown patch fields rejected: {unknown}")

    hypothesis = args.get("hypothesis", "")
    if hypothesis is None:
        hypothesis = ""
    if not isinstance(hypothesis, str):
        return PatchResult(False, None, actual_sha, None, (), "", "hypothesis must be a string")

    present_code = [k for k in CODE_FIELDS if k in args and args[k] is not None]
    if not present_code:
        return PatchResult(
            False,
            None,
            actual_sha,
            None,
            (),
            hypothesis.strip(),
            "patch must include at least one code section (helpers8, binary_fuse8_populate, helpers16, or binary_fuse16_populate)",
        )

    for k in present_code:
        val = args[k]
        if not isinstance(val, str):
            return PatchResult(False, None, actual_sha, None, (), hypothesis.strip(), f"{k} must be a string")
        if k in ("binary_fuse8_populate", "binary_fuse16_populate") and not val.strip():
            return PatchResult(False, None, actual_sha, None, (), hypothesis.strip(), f"{k} must be non-empty")
        err = _check_preprocessor_and_safety(k, val)
        if err:
            return PatchResult(False, None, actual_sha, None, (), hypothesis.strip(), err)

    if "binary_fuse8_populate" in present_code:
        err = _has_single_expected_def(args["binary_fuse8_populate"], "binary_fuse8_populate")
        if err:
            return PatchResult(False, None, actual_sha, None, (), hypothesis.strip(), err)
    if "binary_fuse16_populate" in present_code:
        err = _has_single_expected_def(args["binary_fuse16_populate"], "binary_fuse16_populate")
        if err:
            return PatchResult(False, None, actual_sha, None, (), hypothesis.strip(), err)

    try:
        base = parse_header_sections(parent_header)
    except ValueError as exc:
        return PatchResult(False, None, actual_sha, None, (), hypothesis.strip(), f"parent parse error: {exc}")

    new_sections = HeaderSections(
        prefix=base.prefix,
        helpers8=args["helpers8"].strip() if "helpers8" in present_code else base.helpers8,
        pop8=args["binary_fuse8_populate"].strip() if "binary_fuse8_populate" in present_code else base.pop8,
        middle=base.middle,
        helpers16=args["helpers16"].strip() if "helpers16" in present_code else base.helpers16,
        pop16=args["binary_fuse16_populate"].strip() if "binary_fuse16_populate" in present_code else base.pop16,
        suffix=base.suffix,
    )
    rendered = new_sections.render()

    if normalized_code_sha256(rendered) == normalized_code_sha256(parent_header):
        return PatchResult(
            False,
            None,
            actual_sha,
            None,
            (),
            hypothesis.strip(),
            "no semantic code change (comment/whitespace-only edit rejected); make a real algorithmic or memory-access optimization",
        )

    # Byte-for-byte immutable span check on assembled output.
    if not rendered.startswith(base.prefix) or not rendered.endswith(base.suffix):
        return PatchResult(False, None, actual_sha, None, (), hypothesis.strip(), "immutable prefix/suffix corrupted")
    inner = rendered[len(base.prefix) : len(rendered) - len(base.suffix)]
    if base.middle not in inner:
        return PatchResult(False, None, actual_sha, None, (), hypothesis.strip(), "immutable middle span corrupted")

    return PatchResult(
        ok=True,
        header_text=rendered,
        header_sha256=sha256_text(rendered),
        sections=new_sections,
        changed_fields=tuple(present_code),
        hypothesis=hypothesis.strip(),
    )
