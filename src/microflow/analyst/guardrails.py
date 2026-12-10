"""Guardrails for the optional LLM Analyst.

(a) :data:`SYSTEM_PROMPT` forbids causal language, numbers that are not in the supplied JSON,
    and quoting or citing sources.
(b) :func:`check_output` re-checks the reply: every number must match a number of the input
    (after rounding to the precision shown, also as a percentage), banned causal phrases,
    citations, URLs and long quotations cause rejection, so the caller falls back to the
    deterministic narrative.
(c) A content-hash cache in ``<run_dir>/.analyst_cache/`` stores every reply with its verdict,
    so the same request never calls the API twice (no retry loops).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROMPT_VERSION = "microflow-analyst-v1"
CACHE_DIRNAME = ".analyst_cache"
MAX_WORDS = 400
MAX_QUOTE_WORDS = 15

BANNED_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bcaus(?:e|es|ed|ing)\b", "causes"),
    (r"\bleads? to\b|\bled to\b|\bleading to\b", "leads to"),
    (r"\bdriv(?:e|es|en|ing)\b|\bdriver(?:s)?\b", "drives"),
    (r"\bresult(?:s|ed|ing)? in\b", "results in"),
    (r"\bresponsible for\b", "responsible for"),
    (r"\btrigger(?:s|ed|ing)?\b", "triggers"),
    (r"\binduc(?:e|es|ed|ing)\b", "induces"),
)
_BANNED_RE = [(re.compile(p, re.IGNORECASE), w) for p, w in BANNED_PATTERNS]

SYSTEM_PROMPT = f"""You explain results of MicroFlow, a microbiome analysis tool, to biologists who are not statisticians.
You receive one JSON object describing one comparison (contrast). Write 2-3 short paragraphs (at most 220 words).

Strict rules:
1. Numbers: use ONLY numbers that appear in the JSON, copied exactly or rounded to fewer digits. Never compute new
   numbers (no sums, ratios, differences, fold changes, percentages of percentages) and never add years, counts or
   statistics that are not in the JSON. A fraction from the JSON may be written as a percentage (0.05 -> 5%).
2. Relative abundance: profiles are compositions. Say "higher/lower relative abundance"; never claim that a microbe
   grew, bloomed, was depleted in absolute terms, or that there are "more/fewer bacteria".
3. No causal language. These are associations. Do not use the words or phrases: causes, caused, leads to, drives,
   driven by, results in, responsible for, triggers, induces. Prefer "is associated with", "differs", "is higher in".
4. Do not quote, cite or name publications, authors, databases, URLs, PMIDs or DOIs, and do not add biological
   background knowledge about specific taxa; describe only what the JSON shows.
5. Whenever you name a clade or taxon, give its q-value (or p-value for taxa and modules) from the JSON.
6. End with one sentence of caveats: relative data, association not causation, and which covariates were or were
   not adjusted for.
Prompt version: {PROMPT_VERSION}."""

_NUM_RE = re.compile(
    r"(?<![A-Za-z_\d.])"  # not inside a word / identifier / number
    r"[-−+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?:\s?[eE][-−+]?\d+|\s?[x×]\s?10\^?[-−+]?\d+)?"
)
_ANY_NUM_RE = re.compile(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


# ------------------------------------------------------------------ numbers
@dataclass
class _Token:
    raw: str
    value: float
    half_ulp: float  # half a unit in the last shown digit


def _parse_token(raw: str) -> _Token | None:
    s = raw.replace("−", "-").replace(",", "").replace(" ", "")
    exp = 0
    m = re.match(r"^([-+]?\d+(?:\.\d+)?)(?:[eE]([-+]?\d+)|[x×]10\^?([-+]?\d+))?$", s)
    if not m:
        return None
    mant = m.group(1)
    if m.group(2) is not None:
        exp = int(m.group(2))
    elif m.group(3) is not None:
        exp = int(m.group(3))
    dec = len(mant.split(".")[1]) if "." in mant else 0
    try:
        value = float(mant) * (10.0**exp)
    except (OverflowError, ValueError):
        return None
    return _Token(raw, value, 0.5 * 10.0 ** (exp - dec))


def extract_numbers(text: str) -> list[_Token]:
    out = []
    for m in _NUM_RE.finditer(text):
        t = _parse_token(m.group(0))
        if t is not None:
            out.append(t)
    return out


def allowed_numbers(payload: Any) -> list[float]:
    """All numbers of the payload: numeric leaves plus numbers written inside its strings."""
    vals: list[float] = []

    def walk(o):
        if isinstance(o, bool) or o is None:
            return
        if isinstance(o, int | float):
            if math.isfinite(float(o)):
                vals.append(float(o))
        elif isinstance(o, str):
            s = o.replace("−", "-").replace(",", "")
            vals.extend(float(x) for x in _ANY_NUM_RE.findall(s))
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(k)
                walk(v)
        elif isinstance(o, list | tuple):
            for v in o:
                walk(v)

    walk(payload)
    return vals


def _supported(tok: _Token, allowed: list[float]) -> bool:
    t = abs(tok.value)
    tol = tok.half_ulp * (1 + 1e-9) + 1e-12
    for v in allowed:
        a = abs(v)
        if abs(a - t) <= tol or abs(100.0 * a - t) <= tol:
            return True
    return False


def _strip_names(text: str, names: list[str]) -> str:
    for n in sorted({x for x in names if x}, key=len, reverse=True):
        text = text.replace(n, " ")
    return text


def _names(payload: Any) -> list[str]:
    out: list[str] = []

    def walk(o, key=None):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, k)
        elif isinstance(o, list | tuple):
            for v in o:
                walk(v, key)
        elif isinstance(o, str) and key in {
            "clade",
            "clade_readable",
            "taxon",
            "taxon_readable",
            "module",
            "contrast",
            "variable",
            "covariates",
            "dropped_strata",
            "name",
        }:
            out.append(o)
            if "__" in o:
                out.append(o.split("__", 1)[1].split(" [")[0])

    walk(payload)
    return out


# ------------------------------------------------------------------ checks
@dataclass
class GuardrailResult:
    ok: bool
    violations: list[str] = field(default_factory=list)


def check_output(text: str, payload: Any) -> GuardrailResult:
    """Return ok=False with reasons if ``text`` breaks any rule (see module docstring)."""
    v: list[str] = []
    if not text or not text.strip():
        return GuardrailResult(False, ["empty reply"])
    for rx, word in _BANNED_RE:
        m = rx.search(text)
        if m:
            v.append(f"causal phrase '{m.group(0)}' (banned: {word})")
    if re.search(r"https?://|www\.", text, re.IGNORECASE):
        v.append("contains a URL")
    if re.search(r"\bet al\b|\bdoi\b|\bPMID\b|\bPMC\d|\[\d+\]", text, re.IGNORECASE):
        v.append("contains a citation")
    for q in re.findall(r"[\"“]([^\"”]+)[\"”]", text):
        if len(q.split()) > MAX_QUOTE_WORDS:
            v.append("contains a long quotation")
            break
    if len(text.split()) > MAX_WORDS:
        v.append(f"longer than {MAX_WORDS} words")
    allowed = allowed_numbers(payload)
    body = _strip_names(text, _names(payload))
    bad = [t.raw for t in extract_numbers(body) if not _supported(t, allowed)]
    if bad:
        v.append("numbers not in the input: " + ", ".join(dict.fromkeys(bad)))
    return GuardrailResult(not v, v)


# ------------------------------------------------------------------ cache
def cache_key(payload: Any, model: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    blob = json.dumps(
        {"version": PROMPT_VERSION, "model": model, "system": system_prompt, "payload": payload},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def cache_path(run_dir: str | Path, key: str) -> Path:
    return Path(run_dir) / CACHE_DIRNAME / f"{key}.json"


def cache_get(run_dir: str | Path, key: str) -> dict | None:
    p = cache_path(run_dir, key)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def cache_put(run_dir: str | Path, key: str, record: dict) -> Path:
    p = cache_path(run_dir, key)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **record}
    p.write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    return p
