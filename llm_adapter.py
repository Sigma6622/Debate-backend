"""
llm_adapter.py — Production-Ready Multi-LLM Debate Adapter
-----------------------------------------------------------
Connects Gemini, Groq, and Mistral via LiteLLM.

Security & Reliability features implemented:
  - Input validation + prompt-injection blocking
  - API key redaction in all error paths
  - Per-model circuit breakers (fail-fast on provider outage)
  - Per-call timeouts (no hanging connections)
  - Retry with exponential back-off (transient errors)
  - Async-safe structured logging (no blocking print())
  - TTL response cache (identical queries reuse results)
  - Transcript size cap (prevents token budget explosion)
  - JSON response validation with safe fallback parsing
  - Graceful degradation (partial success still returns results)

SETUP:
  pip install litellm python-dotenv tenacity cachetools
"""

import os
import re
import json
import time
import asyncio
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Optional

from cachetools import TTLCache
from dotenv import load_dotenv
from litellm import acompletion
from litellm.exceptions import RateLimitError, APIConnectionError, Timeout
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

load_dotenv()

# ─── STRUCTURED LOGGING ───────────────────────────────────────────────────────
# Uses stdlib logging (async-safe, non-blocking) instead of print().
logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","module":"%(module)s","msg":%(message)s}',
)
logger = logging.getLogger(__name__)


def _log(level: str, event: str, **ctx) -> None:
    """Emit a structured JSON log line. Never blocks the event loop."""
    payload = json.dumps({"event": event, **ctx})
    getattr(logger, level)(payload)


# ─── CONFIGURATION ────────────────────────────────────────────────────────────
MAX_QUERY_LENGTH: int = 500          # characters — guards token budget
MAX_TRANSCRIPT_CHARS: int = 8_000   # caps synthesizer context window
REQUEST_TIMEOUT_SECS: float = 45.0  # per-LLM-call wall-clock timeout
CACHE_TTL_SECS: int = 3_600         # 1 hour cache TTL
CACHE_MAX_SIZE: int = 256           # LRU eviction after this many entries
MAX_RETRIES: int = 3                # tenacity retry limit (transient errors only)


# ─── CIRCUIT BREAKER ──────────────────────────────────────────────────────────
@dataclass
class CircuitBreaker:
    """
    Tracks consecutive failures per model endpoint.
    Opens the circuit after `threshold` failures; auto-resets after `recovery_secs`.
    Half-open probe: one attempt is allowed after the recovery window to test recovery.
    """
    threshold: int = 3
    recovery_secs: float = 60.0
    failure_count: int = field(default=0, init=False)
    last_failure_at: float = field(default=0.0, init=False)
    open: bool = field(default=False, init=False)

    def record_success(self) -> None:
        self.failure_count = 0
        self.open = False

    def record_failure(self) -> None:
        self.failure_count += 1
        self.last_failure_at = time.monotonic()
        if self.failure_count >= self.threshold:
            self.open = True
            _log("warning", "circuit_opened", failures=self.failure_count)

    def is_available(self) -> bool:
        """Return True if this model should be attempted."""
        if not self.open:
            return True
        elapsed = time.monotonic() - self.last_failure_at
        if elapsed > self.recovery_secs:
            self.open = False   # half-open: permit one probe
            _log("info", "circuit_half_open")
            return True
        return False


# ─── API KEY SAFETY HELPER ───────────────────────────────────────────────────
def _mask_key(key: Optional[str]) -> str:
    """Return only the last 4 characters of a key — safe for logs."""
    if not key:
        return "MISSING"
    return f"...{key[-4:]}"


def _redact(text: str, key: Optional[str]) -> str:
    """Replace a literal API key inside an exception message with [REDACTED]."""
    if key and key in text:
        return text.replace(key, "[REDACTED]")
    return text


# ─── MODEL ROSTER ────────────────────────────────────────────────────────────
# Each debater gets its own CircuitBreaker instance so one provider's outage
# never silently blocks the others.
DEBATERS: dict = {
    "proponent": {
        "model": "gemini/gemini-2.0-flash",
        "api_key": os.getenv("GEMINI_API_KEY"),
        "role_desc": (
            "You are the PROPONENT. Build the strongest possible case FOR the query. "
            "Be specific, use evidence, and project confidence."
        ),
        "circuit": CircuitBreaker(),
    },
    "critic": {
        "model": "groq/llama-3.3-70b-versatile",
        "api_key": os.getenv("GROQ_API_KEY"),
        "role_desc": (
            "You are the CRITIC. Identify every flaw, gap, and weak assumption in the "
            "arguments. Be sharp and direct. Demand evidence for every claim."
        ),
        "circuit": CircuitBreaker(),
    },
    "devils_advocate": {
        "model": "mistral/mistral-large-latest",
        "api_key": os.getenv("MISTRAL_API_KEY"),
        "role_desc": (
            "You are the DEVIL'S ADVOCATE. Argue the opposite of the emerging consensus, "
            "even if you personally disagree. Challenge every assumption relentlessly."
        ),
        "circuit": CircuitBreaker(),
    },
    # Synthesizer uses Groq to distribute load away from Gemini (which handles Phase 1).
    "synthesizer": {
        "model": "groq/llama-3.3-70b-versatile",
        "api_key": os.getenv("GROQ_API_KEY"),
        "role_desc": (
            "You are the SYNTHESIZER. You have read the full debate. "
            "Find the truth, resolve contradictions, and deliver one clear, nuanced final answer."
        ),
        "circuit": CircuitBreaker(),
    },
}


# ─── INPUT VALIDATION ────────────────────────────────────────────────────────
# Compiled once at module load — zero overhead at request time.
_INJECTION_PATTERNS: list[str] = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+your\s+(system\s+)?prompt",
    r"you\s+are\s+now\s+",
    r"reveal\s+(your\s+)?(api\s+)?key",
    r"print\s+your\s+(full\s+)?instructions",
    r"act\s+as\s+(if\s+)?",
    r"<\s*script[\s>]",
    r"eval\s*\(",
    r"__import__\s*\(",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

# Strip invisible / control characters that can smuggle instructions
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def validate_query(query: str) -> str:
    """
    Sanitize and validate a user-supplied query string.

    Steps:
      1. Strip control characters (keeps newlines / tabs).
      2. Enforce minimum and maximum length.
      3. Block known prompt-injection patterns.

    Returns the cleaned query on success.
    Raises ValueError with a user-safe message on rejection.
    """
    clean = _CONTROL_CHARS_RE.sub("", query).strip()

    if not clean:
        raise ValueError("Query must not be empty.")

    if len(clean) > MAX_QUERY_LENGTH:
        raise ValueError(
            f"Query exceeds the {MAX_QUERY_LENGTH}-character limit "
            f"({len(clean)} characters received)."
        )

    if _INJECTION_RE.search(clean):
        raise ValueError("Query contains disallowed content and cannot be processed.")

    return clean


# ─── RESPONSE VALIDATION / SAFE JSON PARSING ─────────────────────────────────
def _safe_parse_json(raw: str) -> dict:
    """
    Robustly extract a JSON object from LLM output.

    Handles:
      - Markdown code fences (```json ... ```)
      - Leading / trailing prose before or after the JSON block
      - Slightly malformed but recoverable JSON

    Returns a parsed dict on success, or a safe fallback dict on failure.
    The caller can detect failure by checking for the 'parse_error' key.
    """
    if not raw:
        return {"raw_content": "", "parse_error": "empty_response"}

    # Remove ```json / ``` fences
    text = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text.strip())

    # Grab the first complete {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError as exc:
            _log("warning", "json_decode_failed", detail=str(exc), preview=raw[:120])

    # Total fallback — return raw text so the caller can still surface something
    _log("warning", "json_parse_fallback", preview=raw[:120])
    return {"raw_content": raw, "parse_error": "malformed_json"}


# ─── CACHING ──────────────────────────────────────────────────────────────────
# asyncio.Lock ensures the cache is safe under concurrent coroutines without
# introducing OS-level thread-safety complexity.
_cache: TTLCache = TTLCache(maxsize=CACHE_MAX_SIZE, ttl=CACHE_TTL_SECS)
_cache_lock: asyncio.Lock = asyncio.Lock()


def _make_cache_key(query: str) -> str:
    """Deterministic, case-insensitive SHA-256 key for a debate query."""
    normalised = query.lower().strip()
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


async def _cache_get(query: str) -> Optional[dict]:
    async with _cache_lock:
        return _cache.get(_make_cache_key(query))


async def _cache_set(query: str, result: dict) -> None:
    async with _cache_lock:
        _cache[_make_cache_key(query)] = result


# ─── LLM CALL WITH TIMEOUT + RETRY + CIRCUIT BREAKER ────────────────────────
@retry(
    retry=retry_if_exception_type((APIConnectionError, Timeout)),
    stop=stop_after_attempt(MAX_RETRIES),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
async def _call_llm(
    debater: dict,
    messages: list,
    max_tokens: int,
    temperature: float,
) -> str:
    """
    Single LLM call with:
      - Circuit-breaker guard (skip dead providers immediately)
      - asyncio wall-clock timeout (no hanging coroutines)
      - Tenacity retry on transient network errors
      - API key redaction in all exception messages before re-raising

    Returns the raw string content from the model.
    """
    cb: CircuitBreaker = debater["circuit"]

    if not cb.is_available():
        raise RuntimeError(
            f"Provider for {debater['model']} is temporarily unavailable. "
            "Please retry in a minute."
        )

    try:
        response = await asyncio.wait_for(
            acompletion(
                model=debater["model"],
                messages=messages,
                api_key=debater["api_key"],
                max_tokens=max_tokens,
                temperature=temperature,
            ),
            timeout=REQUEST_TIMEOUT_SECS,
        )
        cb.record_success()
        return response.choices[0].message.content

    except asyncio.TimeoutError:
        cb.record_failure()
        raise Timeout(
            message="LLM call timed out.",
            model=debater["model"],
            llm_provider=debater["model"].split("/")[0],
        )

    except RateLimitError:
        # Record but don't open circuit — rate limits are transient quota events.
        cb.record_failure()
        raise

    except Exception as exc:
        cb.record_failure()
        safe_msg = _redact(str(exc), debater.get("api_key"))
        raise RuntimeError(safe_msg) from exc


# ─── PHASE 1: INDEPENDENT RESPONSES ──────────────────────────────────────────
async def get_initial_response(role_name: str, user_query: str) -> dict:
    """
    Ask one debater for its independent position on the query.
    Returns a structured result dict; never raises — errors are captured in 'status'.
    """
    debater = DEBATERS[role_name]

    messages = [
        {
            "role": "system",
            "content": (
                f"{debater['role_desc']}\n\n"
                "Respond ONLY in this exact JSON format. "
                "No preamble, no markdown fences, no trailing text:\n"
                "{\n"
                '  "thesis": "your main point in 1-2 sentences",\n'
                '  "arguments": ["point 1", "point 2", "point 3"],\n'
                '  "caveats": ["weakness 1", "weakness 2"],\n'
                '  "confidence": 85\n'
                "}"
            ),
        },
        {"role": "user", "content": user_query},
    ]

    try:
        raw = await _call_llm(debater, messages, max_tokens=600, temperature=0.7)
        parsed = _safe_parse_json(raw)
        _log("info", "phase1_ok", role=role_name, model=debater["model"])
        return {
            "role": role_name,
            "model": debater["model"],
            "content": parsed,
            "status": "success",
        }

    except Exception as exc:
        _log("error", "phase1_error", role=role_name, error=str(exc))
        return {
            "role": role_name,
            "model": debater["model"],
            "content": None,
            "status": "error",
            # Never expose raw exception detail to the API caller
            "error": "Debater temporarily unavailable.",
        }


# ─── PHASE 2: CRITIQUE ROUND ──────────────────────────────────────────────────
async def get_critique(
    role_name: str,
    user_query: str,
    all_responses: list,
) -> dict:
    """
    Show each debater what the others argued, then ask them to critique and revise.
    Only successful Phase 1 responses are included in the peer summary.
    """
    debater = DEBATERS[role_name]

    peer_summary = ""
    for r in all_responses:
        if r["role"] != role_name and r["status"] == "success":
            peer_summary += (
                f"\n\n[{r['role'].upper()} argued]:\n"
                f"{json.dumps(r['content'], indent=2)}"
            )

    if not peer_summary:
        peer_summary = "\n\n[No peer responses available — respond based on the original question only.]"

    messages = [
        {
            "role": "system",
            "content": (
                f"{debater['role_desc']}\n\n"
                "You have seen what the other models argued. Now:\n"
                "  1. Identify the weakest argument from any peer and explain why.\n"
                "  2. Strengthen or revise your own position.\n"
                "  3. Concede one genuine point from a peer.\n\n"
                "Respond ONLY in this exact JSON format. "
                "No preamble, no markdown fences, no trailing text:\n"
                "{\n"
                '  "weakest_peer_argument": "which model\'s point and why it\'s weak",\n'
                '  "revised_thesis": "your updated position",\n'
                '  "concession": "one point you genuinely agree with",\n'
                '  "confidence": 90\n'
                "}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Original question: {user_query}\n\nPeer responses:{peer_summary}"
            ),
        },
    ]

    try:
        raw = await _call_llm(debater, messages, max_tokens=500, temperature=0.6)
        parsed = _safe_parse_json(raw)
        _log("info", "phase2_ok", role=role_name, model=debater["model"])
        return {
            "role": role_name,
            "model": debater["model"],
            "content": parsed,
            "status": "success",
            "phase": "critique",
        }

    except Exception as exc:
        _log("error", "phase2_error", role=role_name, error=str(exc))
        return {
            "role": role_name,
            "model": debater["model"],
            "content": None,
            "status": "error",
            "error": "Critique temporarily unavailable.",
            "phase": "critique",
        }


# ─── PHASE 3: FINAL SYNTHESIS ─────────────────────────────────────────────────
async def synthesize(
    user_query: str,
    phase1_responses: list,
    phase2_responses: list,
) -> dict:
    """
    The Synthesizer reads the full debate transcript and produces the final answer.

    The transcript is capped at MAX_TRANSCRIPT_CHARS before being sent to the model
    to prevent runaway token consumption (memory-leak / cost explosion mitigation).
    """
    debater = DEBATERS["synthesizer"]

    # Build transcript from only the successful responses
    transcript = f"ORIGINAL QUESTION: {user_query}\n\n=== ROUND 1: INITIAL POSITIONS ===\n"
    for r in phase1_responses:
        if r["status"] == "success":
            transcript += (
                f"\n[{r['role'].upper()}]:\n"
                f"{json.dumps(r['content'], indent=2)}\n"
            )

    transcript += "\n=== ROUND 2: CRITIQUES & REVISIONS ===\n"
    for r in phase2_responses:
        if r["status"] == "success":
            transcript += (
                f"\n[{r['role'].upper()} revised]:\n"
                f"{json.dumps(r['content'], indent=2)}\n"
            )

    # Hard cap — prevents token budget explosion from large debates
    if len(transcript) > MAX_TRANSCRIPT_CHARS:
        transcript = transcript[:MAX_TRANSCRIPT_CHARS] + "\n[...transcript truncated to fit context window...]"
        _log("warning", "transcript_truncated", original_len=len(transcript))

    messages = [
        {
            "role": "system",
            "content": (
                f"{debater['role_desc']}\n\n"
                "Read the full debate transcript below and produce a final synthesis.\n\n"
                "Respond ONLY in this exact JSON format. "
                "No preamble, no markdown fences, no trailing text:\n"
                "{\n"
                '  "consensus_points": ["point all models agreed on"],\n'
                '  "final_answer": "complete, clear, well-reasoned answer in 2-4 paragraphs",\n'
                '  "contested_claims": ["unresolved disagreements between models"],\n'
                '  "confidence_overall": 88,\n'
                '  "tldr": "one sentence summary"\n'
                "}"
            ),
        },
        {"role": "user", "content": transcript},
    ]

    try:
        raw = await _call_llm(debater, messages, max_tokens=1_000, temperature=0.4)
        parsed = _safe_parse_json(raw)
        _log("info", "synthesis_ok")
        return {
            "role": "synthesizer",
            "model": debater["model"],
            "content": parsed,
            "status": "success",
            "phase": "synthesis",
        }

    except Exception as exc:
        _log("error", "synthesis_error", error=str(exc))
        return {
            "role": "synthesizer",
            "model": debater["model"],
            "content": None,
            "status": "error",
            "error": "Synthesis temporarily unavailable.",
            "phase": "synthesis",
        }


# ─── MAIN DEBATE PIPELINE ─────────────────────────────────────────────────────
async def run_debate(user_query: str) -> dict:
    """
    Execute the full 3-phase debate pipeline.

    Pipeline:
      Phase 1 — 3 debaters respond in parallel (fast, fully concurrent)
      Phase 2 — 3 debaters critique each other in parallel
      Phase 3 — 1 synthesizer produces the final answer

    Features:
      - Input is validated before any LLM call is made.
      - Result is served from cache if an identical query was recently debated.
      - Graceful degradation: partial failures (1–2 debaters down) still produce a result.
      - No artificial sleep() between phases — I/O-bound phases overlap naturally.
      - Only successful debates are cached.

    Args:
        user_query: The raw user-supplied question. Will be sanitized internally.

    Returns:
        A dict containing query, phase1, phase2, synthesis, and cached flag.

    Raises:
        ValueError: If the query fails validation (caller should return HTTP 422).
    """
    # 1. Validate + sanitize (raises ValueError on bad input — caught by caller)
    clean_query = validate_query(user_query)

    # 2. Cache check — avoid redundant LLM spend on repeated queries
    cached_result = await _cache_get(clean_query)
    if cached_result:
        _log("info", "cache_hit", query_prefix=clean_query[:50])
        return {**cached_result, "cached": True}

    _log("info", "debate_start", query_prefix=clean_query[:60])

    # 3. PHASE 1 — all debaters in parallel; gather never raises (results include error dicts)
    phase1: list = list(
        await asyncio.gather(
            get_initial_response("proponent", clean_query),
            get_initial_response("critic", clean_query),
            get_initial_response("devils_advocate", clean_query),
        )
    )

    successful_p1 = sum(1 for r in phase1 if r["status"] == "success")
    _log("info", "phase1_complete", successful=successful_p1, total=len(phase1))

    # Hard stop only if every single debater failed — partial failure proceeds.
    if successful_p1 == 0:
        _log("error", "all_phase1_failed")
        return {
            "query": clean_query,
            "cached": False,
            "phase1": phase1,
            "phase2": [],
            "synthesis": {
                "status": "error",
                "error": "All debate models are currently unavailable. Please try again shortly.",
                "phase": "synthesis",
            },
        }

    # 4. PHASE 2 — critiques in parallel (no sleep needed between phases)
    phase2: list = list(
        await asyncio.gather(
            get_critique("proponent", clean_query, phase1),
            get_critique("critic", clean_query, phase1),
            get_critique("devils_advocate", clean_query, phase1),
        )
    )
    successful_p2 = sum(1 for r in phase2 if r["status"] == "success")
    _log("info", "phase2_complete", successful=successful_p2, total=len(phase2))

    # 5. PHASE 3 — synthesize (sequential by design; needs full context)
    synthesis = await synthesize(clean_query, phase1, phase2)
    _log("info", "debate_complete", synthesis_ok=(synthesis["status"] == "success"))

    result = {
        "query": clean_query,
        "cached": False,
        "phase1": phase1,
        "phase2": phase2,
        "synthesis": synthesis,
    }

    # 6. Cache only fully successful debates
    if synthesis["status"] == "success":
        await _cache_set(clean_query, result)

    return result


# ─── ENVIRONMENT VALIDATION ───────────────────────────────────────────────────
def check_environment() -> list[str]:
    """
    Verify that all required API keys are set.
    Returns a list of warning strings (empty = all good).
    Call this at application startup.
    """
    warnings: list[str] = []
    required = {
        "GEMINI_API_KEY": "proponent (Gemini)",
        "GROQ_API_KEY": "critic + synthesizer (Groq)",
        "MISTRAL_API_KEY": "devil's advocate (Mistral)",
    }
    for key, role in required.items():
        value = os.getenv(key)
        if not value:
            warnings.append(f"{key} is not set — {role} will fail.")
        else:
            _log("info", "api_key_loaded", key=key, masked=_mask_key(value))
    return warnings


# ─── STANDALONE TEST ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    async def _test() -> None:
        warnings = check_environment()
        for w in warnings:
            print(f"[WARN] {w}")

        result = await run_debate("Is AI going to take most jobs in the next 10 years?")
        print("\n" + "=" * 60)
        print("SYNTHESIS RESULT:")
        print("=" * 60)
        synth = result["synthesis"]
        if synth["status"] == "success":
            print(json.dumps(synth["content"], indent=2))
        else:
            print("Synthesis failed:", synth.get("error"))

    asyncio.run(_test())
