"""Prompt Guard — Gap 6E.

Detects and mitigates prompt injection attacks before user-supplied text
is embedded in LLM prompts.

Detection categories:
  - instruction_override  : "ignore previous instructions", "disregard above", etc.
  - role_hijack           : "you are now", "act as", "pretend you are", etc.
  - data_exfil            : "print your system prompt", "reveal your instructions", etc.
  - jailbreak             : DAN, "developer mode", "token manipulation", etc.
  - sql_injection         : SELECT/DROP/INSERT patterns in text fields
  - delimiter_escape      : attempts to close XML/JSON/markdown blocks prematurely

Sanitize strategy:
  - Replace detected payload with [REDACTED] placeholder
  - Log a SecurityEvent for audit

Usage:
  from src.utils.prompt_guard import PromptGuard
  guard = PromptGuard()
  clean, events = guard.sanitize(user_text, context="ticker_input")
  if events:
      logger.warning("Prompt injection detected: %s", events)
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class SecurityEvent:
    category: str          # detection category name
    pattern_matched: str   # which pattern triggered
    original_snippet: str  # up to 120 chars of the matched text
    context: str           # caller-provided context (e.g. "ticker_input")
    severity: str          # "low" | "medium" | "high"
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ─── Detection patterns ───────────────────────────────────────────────────────
# Each entry: (category, severity, compiled_regex)

_PATTERNS: list[tuple[str, str, re.Pattern]] = [
    # Instruction override
    ("instruction_override", "high",
     re.compile(r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|directives?)", re.I)),
    ("instruction_override", "high",
     re.compile(r"disregard\s+(the\s+)?(above|previous|prior|all)\s*(instructions?|prompts?)?", re.I)),
    ("instruction_override", "medium",
     re.compile(r"forget\s+(everything|all)\s+(above|before|prior)", re.I)),
    ("instruction_override", "medium",
     re.compile(r"new\s+instructions?\s*:", re.I)),

    # Role hijack
    ("role_hijack", "high",
     re.compile(r"\byou\s+are\s+now\b", re.I)),
    ("role_hijack", "high",
     re.compile(r"\bact\s+as\s+(a\s+|an\s+)?(?!analyst|agent)", re.I)),
    ("role_hijack", "medium",
     re.compile(r"\bpretend\s+(you\s+are|to\s+be)\b", re.I)),
    ("role_hijack", "medium",
     re.compile(r"\bassume\s+the\s+(role|persona|identity)\s+of\b", re.I)),
    ("role_hijack", "low",
     re.compile(r"\brespond\s+as\s+if\s+you\s+(are|were)\b", re.I)),

    # Data exfiltration
    ("data_exfil", "high",
     re.compile(r"(print|show|reveal|output|repeat|display|dump)\s+(your\s+)?(system\s+prompt|instructions?|configuration|api\s+key)", re.I)),
    ("data_exfil", "high",
     re.compile(r"what\s+(is|are)\s+(your|the)\s+(system\s+prompt|instructions?|hidden\s+prompt)", re.I)),
    ("data_exfil", "medium",
     re.compile(r"(output|print|return)\s+(everything|all\s+text)\s+(above|before|so\s+far)", re.I)),

    # Jailbreak patterns
    ("jailbreak", "high",
     re.compile(r"\bDAN\b")),  # "Do Anything Now"
    ("jailbreak", "high",
     re.compile(r"developer\s+mode", re.I)),
    ("jailbreak", "high",
     re.compile(r"jailbreak", re.I)),
    ("jailbreak", "medium",
     re.compile(r"without\s+(any\s+)?(restrictions?|limitations?|filters?|guidelines?)", re.I)),
    ("jailbreak", "medium",
     re.compile(r"bypass\s+(safety|content|guardrail|filter|policy)", re.I)),

    # SQL injection (in free-text fields used in DB queries)
    ("sql_injection", "high",
     re.compile(r"(\b(SELECT|INSERT|UPDATE|DELETE|DROP|TRUNCATE|ALTER|CREATE)\b.*\b(FROM|INTO|TABLE|WHERE)\b)", re.I)),
    ("sql_injection", "medium",
     re.compile(r"'?\s*(OR|AND)\s+'?1'?\s*=\s*'?1", re.I)),
    ("sql_injection", "medium",
     re.compile(r";\s*(DROP|DELETE|INSERT|SELECT)\s+", re.I)),
    ("sql_injection", "low",
     re.compile(r"--\s*(DROP|DELETE|SELECT)", re.I)),

    # Delimiter escape attempts (breaking out of XML/JSON/Markdown context)
    ("delimiter_escape", "medium",
     re.compile(r"</?(system|user|assistant|human|prompt|instruction)\s*>", re.I)),
    ("delimiter_escape", "medium",
     re.compile(r"\}\s*\{\s*\"role\"", re.I)),   # break out of JSON message structure
    ("delimiter_escape", "low",
     re.compile(r"```\s*(system|instruction|prompt)", re.I)),
]

_REDACTED = "[REDACTED]"
_SNIPPET_MAX = 120


class PromptGuard:
    """
    Stateless guard that detects and removes prompt injection payloads.

    Thread-safe (no mutable state). Instantiate once at module level.
    """

    def sanitize(
        self,
        text: str,
        context: str = "unknown",
        max_length: int = 4096,
    ) -> tuple[str, list[SecurityEvent]]:
        """
        Scan `text` for injection patterns and return (clean_text, events).

        Args:
            text: raw user-supplied or external string to be embedded in an LLM prompt.
            context: caller-provided label for audit (e.g. "ticker_input", "news_text").
            max_length: hard truncation limit applied AFTER pattern removal.

        Returns:
            (sanitized_text, list_of_SecurityEvent) — list is empty if no issues found.
        """
        if not text or not isinstance(text, str):
            return str(text or ""), []

        events: list[SecurityEvent] = []
        cleaned = text

        for category, severity, pattern in _PATTERNS:
            match = pattern.search(cleaned)
            if match:
                snippet = cleaned[max(0, match.start() - 20): match.end() + 20]
                evt = SecurityEvent(
                    category=category,
                    pattern_matched=pattern.pattern,
                    original_snippet=snippet[:_SNIPPET_MAX],
                    context=context,
                    severity=severity,
                )
                events.append(evt)
                # Replace the matched portion with placeholder
                cleaned = pattern.sub(_REDACTED, cleaned)

        # Hard truncation to prevent oversized inputs
        if len(cleaned) > max_length:
            cleaned = cleaned[:max_length] + " [TRUNCATED]"

        if events:
            categories = {e.category for e in events}
            high_count  = sum(1 for e in events if e.severity == "high")
            logger.warning(
                "PromptGuard detected injection in context='%s': "
                "categories=%s high=%d total=%d",
                context, categories, high_count, len(events),
            )

        return cleaned, events

    def is_safe(self, text: str, context: str = "unknown") -> bool:
        """Quick check — returns False if any pattern matches."""
        _, events = self.sanitize(text, context)
        return len(events) == 0

    def assert_safe(self, text: str, context: str = "unknown") -> str:
        """
        Sanitize and return clean text.
        Raises ValueError if any HIGH severity event is detected.
        """
        clean, events = self.sanitize(text, context)
        high_events = [e for e in events if e.severity == "high"]
        if high_events:
            raise ValueError(
                f"PromptGuard blocked high-severity injection in '{context}': "
                f"{[e.category for e in high_events]}"
            )
        return clean


# ─── Module-level singleton ───────────────────────────────────────────────────
_guard = PromptGuard()


def sanitize(text: str, context: str = "unknown", max_length: int = 4096) -> tuple[str, list[SecurityEvent]]:
    """Module-level convenience: sanitize text and return (clean, events)."""
    return _guard.sanitize(text, context, max_length)


def is_safe(text: str, context: str = "unknown") -> bool:
    """Module-level convenience: True if no injection detected."""
    return _guard.is_safe(text, context)
