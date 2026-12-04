"""
StudyAI Pro: a local-first study workspace and planner with a dark, space-themed interface.

Setup (once):
    python -m pip install -U "streamlit>=1.40" pypdf

Run:
    streamlit run StudyAI_Pro_5000.py

Run built-in test suite:
    python StudyAI_Pro_5000.py --test

Optional but recommended: put config.toml in a folder named .streamlit next to this file
(.streamlit/config.toml) so Streamlit's own slider, pop-ups and calendar match the dark theme.

What it does
    * Study setup: subject, exam date, daily study time, confidence, topics, priority, and review passes.
    * Library: import PDF / TXT notes and past papers, search text, extract candidate terms,
      and preview extracted pages or full text.
    * Roadmap: transparent, rule-based day-by-day schedule with weighted allocation,
      spaced-repetition review checkpoints, mastery logging, and CSV/Markdown/JSON export.
    * Practice: active recall self-check generator built from your topics & notes, study session logger,
      and per-topic confidence/mastery tracking.

Nothing is sent to an AI service. Files are read inside the running Streamlit session.

Notes for maintainers
    * Visual effects (starfield, 3D orb, liquid cursor) live in FX_JS and are mounted
      into the host page by inject_fx(). If you change FX_JS, bump FX_VERSION.
    * All user-provided text is escaped with esc() before it is placed inside HTML.
    * PDF support is optional (pypdf). TXT files always work.
"""

from __future__ import annotations

import collections
import csv
import datetime as dt
from datetime import date, datetime, timedelta
import hashlib
import html
import inspect
import io
import json
import math
import os
import re
import sys
import statistics
import time
import unittest
from typing import Any, Callable, Iterable, Iterator, Literal, TypedDict

import streamlit as st

try:
    from pypdf import PdfReader
except ImportError:  # PDF support is optional
    PdfReader = None  # type: ignore[assignment,misc]
# =====================================================================
# Configuration & Constants
# =====================================================================
APP_NAME = "StudyAI"
APP_VERSION = "2.1.0-pro"
MIN_STREAMLIT = (1, 40)

MAX_FILE_MB = 15
MAX_FILES = 10
MAX_PDF_PAGES = 200
MAX_CHARS_PER_FILE = 600_000
MAX_TOPICS = 80
PREVIEW_CHARS = 12_000
MAX_SESSIONS = 500
MAX_SEARCH_HITS = 120
DEFAULT_DAILY_MINUTES = 60
MIN_DAILY_MINUTES = 15
MAX_DAILY_MINUTES = 240
STEP_DAILY_MINUTES = 15
MIN_TOPIC_MINUTES = 15

NAV_PAGES = ["Overview", "Setup", "Library", "Roadmap", "Practice"]

# Share of each topic's time spent on practice questions, by confidence level.
CONFIDENCE_LEVELS: dict[str, float] = {
    "Low — I need help with the basics": 0.25,
    "Medium — I understand some topics": 0.45,
    "High — I mainly need practice": 0.65,
}
DEFAULT_CONFIDENCE = "Medium — I understand some topics"

# Relative study weight multipliers for priority tiers.
PRIORITY_WEIGHTS: dict[str, float] = {
    "Core / High-Yield": 1.35,
    "Standard": 1.00,
    "Light / Quick Review": 0.70,
}
DEFAULT_PRIORITY = "Standard"

# Spaced repetition intervals (in days) for mastery check-ins.
SPACED_INTERVALS_DAYS: tuple[int, ...] = (1, 3, 7, 14, 28)

CATEGORY_NOTES = "Study material"
CATEGORY_PAPER = "Question paper"

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
        "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
        "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
        "during", "each", "few", "for", "from", "further", "had", "hadn't", "has",
        "hasn't", "have", "haven't", "having", "he", "her", "here", "hers", "herself",
        "him", "himself", "his", "how", "i", "if", "in", "into", "is", "isn't", "it",
        "its", "itself", "just", "let's", "me", "might", "more", "most", "mustn't",
        "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or",
        "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "page",
        "pdf", "question", "questions", "same", "shan't", "she", "should", "shouldn't",
        "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
        "themselves", "then", "there", "these", "they", "this", "those", "through",
        "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "were",
        "weren't", "what", "when", "where", "which", "while", "who", "whom", "why",
        "will", "with", "won't", "would", "wouldn't", "you", "your", "yours",
        "yourself", "yourselves", "chapter", "unit", "section", "notes", "lecture",
        "exam", "test", "answer", "answers", "using", "used", "use", "also", "one",
        "two", "three", "four", "five", "first", "second", "third",
    }
)


# =====================================================================
# Types
# =====================================================================
class PageChunk(TypedDict):
    number: int | None
    text: str


class Document(TypedDict):
    name: str
    size: int
    text: str
    pages: list[PageChunk]
    error: str | None
    warnings: list[str]
    sha: str
    category: str


class Profile(TypedDict):
    subject: str
    exam_date: date
    minutes: int
    confidence: str
    topics_raw: str
    priority: str
    include_reviews: bool


class PlanItem(TypedDict):
    topic: str
    start: date
    end: date
    learn: int
    practice: int
    weight: float
    is_review: bool


class StudySession(TypedDict):
    id: str
    timestamp: str
    topic: str
    mode: Literal["Learn", "Practice", "Review"]
    minutes: int
    note: str


class TopicMastery(TypedDict):
    confidence: str
    completed_minutes: int
    sessions_count: int
    last_reviewed: str | None
    next_review: str | None
    interval_index: int


class SearchHit(TypedDict):
    doc_name: str
    doc_sha: str
    category: str
    page_number: int | None
    snippet: str
    line_no: int


class CandidateTerm(TypedDict):
    term: str
    score: int
    doc_count: int
    sample_docs: list[str]


class RecallPrompt(TypedDict):
    topic: str
    prompt_type: str
    question: str
    context_excerpt: str
    suggested_steps: list[str]
# =====================================================================
# Pure logic & Domain Engine (no Streamlit calls: easy to test)
# =====================================================================
def esc(value: object) -> str:
    """Escape text for safe use inside HTML that is rendered through Markdown."""
    return html.escape(str(value), quote=True).replace("$", "&#36;").replace("`", "&#96;")


def compact_html(markup: str) -> str:
    """Strip indentation and blank lines so Markdown keeps an HTML block in one piece."""
    return "".join(line.strip() for line in markup.strip().splitlines())


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|~<>$:&])")


def escape_markdown(text: str) -> str:
    """Backslash-escape Markdown syntax (for labels that are rendered as Markdown)."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def format_duration(minutes: int) -> str:
    """Format a minute count into a clean human-readable string."""
    mins = max(0, int(minutes))
    if mins < 60:
        return f"{mins} min"
    hours, rem = divmod(mins, 60)
    if rem == 0:
        return f"{hours}h"
    return f"{hours}h {rem}m"


def format_countdown(exam_day: date, today: date | None = None) -> tuple[int, str, str]:
    """Return (days_left, display_value, status_label) relative to today."""
    ref = today or date.today()
    days_left = (exam_day - ref).days
    if days_left > 1:
        return days_left, str(days_left), f"Due {exam_day.strftime('%d %b %Y')}"
    if days_left == 1:
        return 1, "1", "Tomorrow"
    if days_left == 0:
        return 0, "Today", "Exam day"
    return days_left, "Passed", f"Was {exam_day.strftime('%d %b %Y')}"


def _decode_text(raw: bytes) -> tuple[str, str | None]:
    """Decode a text file. Returns (text, optional warning). Raises UnicodeError."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), None
    try:
        return raw.decode("utf-8-sig"), None
    except UnicodeDecodeError:
        text = raw.decode("cp1252")  # common for files saved by Windows Notepad
        return text, "This file was not UTF-8, so it was read as Windows-1252. Check accents and symbols."


def extract_document(name: str, raw: bytes) -> Document:
    """Extract readable text from the bytes of an uploaded TXT or PDF file."""
    result: Document = {
        "name": name,
        "size": len(raw),
        "pages": [],
        "text": "",
        "error": None,
        "warnings": [],
        "sha": hashlib.sha256(raw).hexdigest()[:12],
        "category": "",
    }
    lowered = name.lower()

    if not raw:
        result["error"] = "The file is empty."
        return result
    if len(raw) > MAX_FILE_MB * 1024 * 1024:
        result["error"] = f"The file is larger than {MAX_FILE_MB} MB."
        return result

    if lowered.endswith(".txt"):
        try:
            text, warning = _decode_text(raw)
        except UnicodeError:
            result["error"] = "Could not decode this text file. Save it as UTF-8 and try again."
            return result
        if "\x00" in text:
            result["error"] = "This does not look like a supported plain-text file."
            return result
        text = text.strip()
        if len(text) > MAX_CHARS_PER_FILE:
            result["error"] = "This file contains too much text. Split it into smaller files."
            return result
        result["text"] = text
        result["pages"] = [{"number": None, "text": text}]
        if warning:
            result["warnings"].append(warning)
        if not text:
            result["warnings"].append("No readable text was found.")
        return result

    if not lowered.endswith(".pdf"):
        result["error"] = "Only PDF and TXT files are supported."
        return result
    if PdfReader is None:
        result["error"] = "PDF support is not installed. In your terminal run: python -m pip install pypdf"
        return result

    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            try:
                unlocked = bool(reader.decrypt(""))
            except Exception:
                unlocked = False
            if not unlocked:
                result["error"] = "This PDF is password-protected. Upload an unlocked copy you are authorized to use."
                return result
        if len(reader.pages) > MAX_PDF_PAGES:
            result["error"] = f"This PDF has more than {MAX_PDF_PAGES} pages. Split it into smaller PDFs."
            return result

        extracted: list[str] = []
        total = 0
        for number, page in enumerate(reader.pages, start=1):
            try:
                page_text = (page.extract_text() or "").strip()
            except Exception:
                page_text = ""
                result["warnings"].append(f"Page {number} could not be read.")
            total += len(page_text)
            if total > MAX_CHARS_PER_FILE:
                result["error"] = "This PDF contains too much text. Split it into smaller PDFs."
                result["pages"] = []
                return result
            result["pages"].append({"number": number, "text": page_text})
            if page_text:
                extracted.append(f"[PDF page {number}]\n{page_text}")

        result["text"] = "\n\n".join(extracted)
        if not result["text"]:
            result["warnings"].append(
                "No selectable text was found. This may be a scanned PDF; OCR is not included in this version."
            )
    except Exception:
        result["error"] = "The PDF could not be opened. Try exporting or downloading it again."
    return result


def clean_topic_lines(raw: str | None) -> list[str]:
    """Turn a comma, semicolon or newline separated list into unique, tidy topics."""
    seen: set[str] = set()
    topics: list[str] = []
    for piece in re.split(r"[,;\n]+", raw or ""):
        topic = re.sub(r"\s+", " ", piece).strip(" •-\t")
        key = topic.casefold()
        if topic and key not in seen:
            topics.append(topic)
            seen.add(key)
    return topics[:MAX_TOPICS]


def merge_topics(existing_raw: str | None, additions: Iterable[str]) -> str:
    """Append new topics without duplicating existing ones, preserving order."""
    current = clean_topic_lines(existing_raw)
    seen = {t.casefold() for t in current}
    for item in additions:
        cleaned = re.sub(r"\s+", " ", str(item)).strip(" •-\t")
        if not cleaned:
            continue
        k = cleaned.casefold()
        if k not in seen and len(current) < MAX_TOPICS:
            current.append(cleaned)
            seen.add(k)
    return "\n".join(current)


def _confidence_weight(confidence: str) -> float:
    """Higher weight for lower confidence so weak areas get slightly more room."""
    ratio = CONFIDENCE_LEVELS.get(confidence, CONFIDENCE_LEVELS[DEFAULT_CONFIDENCE])
    return round(1.50 - ratio, 2)


def build_plan(
    topics: list[str],
    exam_day: date,
    minutes_per_day: int,
    confidence: str,
    today: date | None = None,
    priority: str = DEFAULT_PRIORITY,
    include_reviews: bool = True,
    topic_confidences: dict[str, str] | None = None,
) -> list[PlanItem]:
    """Create a transparent rule-based plan with optional spaced-repetition review blocks."""
    ref_today = today or date.today()
    days_left = max(1, (exam_day - ref_today).days)
    base_practice_ratio = CONFIDENCE_LEVELS.get(confidence, CONFIDENCE_LEVELS[DEFAULT_CONFIDENCE])
    prio_mult = PRIORITY_WEIGHTS.get(priority, 1.0)
    per_topic_conf = topic_confidences or {}

    base_topics = list(topics) if topics else ["Review your notes", "Practice questions", "Revise key concepts"]
    count = len(base_topics)
    total_available_minutes = days_left * max(MIN_DAILY_MINUTES, int(minutes_per_day))

    review_pool = int(total_available_minutes * 0.15) if (include_reviews and days_left >= 3) else 0
    core_pool = max(count * MIN_TOPIC_MINUTES, total_available_minutes - review_pool)

    weights: list[float] = []
    for topic in base_topics:
        t_conf = per_topic_conf.get(topic, confidence)
        w = max(0.35, round(_confidence_weight(t_conf) * prio_mult, 2))
        weights.append(w)
    weight_sum = sum(weights) or float(count)

    plan: list[PlanItem] = []
    for index, (topic, w) in enumerate(zip(base_topics, weights)):
        start_day = min(days_left - 1, index * days_left // count)
        end_day = min(days_left, max(start_day + 1, (index + 1) * days_left // count))
        allocated = max(MIN_TOPIC_MINUTES, int(round(core_pool * (w / weight_sum))))
        t_conf = per_topic_conf.get(topic, confidence)
        p_ratio = CONFIDENCE_LEVELS.get(t_conf, base_practice_ratio)
        practice = int(round(allocated * p_ratio))
        learn = max(0, allocated - practice)
        plan.append(
            {
                "topic": topic,
                "start": ref_today + timedelta(days=start_day),
                "end": ref_today + timedelta(days=max(start_day, end_day - 1)),
                "learn": learn,
                "practice": practice,
                "weight": w,
                "is_review": False,
            }
        )

    if include_reviews and days_left >= 3 and review_pool >= MIN_TOPIC_MINUTES:
        review_targets = base_topics[: min(4, len(base_topics))]
        per_review = max(MIN_TOPIC_MINUTES, review_pool // max(1, len(review_targets)))
        for idx, topic in enumerate(review_targets):
            offset = min(days_left - 1, 2 + idx * 2)
            r_date = ref_today + timedelta(days=offset)
            r_practice = int(round(per_review * 0.7))
            r_learn = max(0, per_review - r_practice)
            plan.append(
                {
                    "topic": f"Spaced Review: {topic}",
                    "start": r_date,
                    "end": r_date,
                    "learn": r_learn,
                    "practice": r_practice,
                    "weight": 0.8,
                    "is_review": True,
                }
            )
        plan.sort(key=lambda item: (item["start"], 1 if item["is_review"] else 0, item["topic"]))

    return plan


def compute_next_review_date(interval_index: int, today: date | None = None) -> tuple[date, int]:
    """Advance spaced-repetition interval index and return (next_review_date, next_index)."""
    ref = today or date.today()
    clamped_idx = max(0, min(interval_index, len(SPACED_INTERVALS_DAYS) - 1))
    days = SPACED_INTERVALS_DAYS[clamped_idx]
    next_idx = min(len(SPACED_INTERVALS_DAYS) - 1, clamped_idx + 1)
    return ref + timedelta(days=days), next_idx


def search_documents(
    docs: list[Document],
    query: str,
    category_filter: str = "All",
    max_hits: int = MAX_SEARCH_HITS,
) -> list[SearchHit]:
    """Case-insensitive substring search across extracted document pages."""
    needle = (query or "").strip()
    if not needle:
        return []
    needle_cf = needle.casefold()
    hits: list[SearchHit] = []

    for doc in docs:
        if doc.get("error") or not doc.get("text"):
            continue
        if category_filter != "All" and doc.get("category") != category_filter:
            continue
        pages = doc.get("pages") or [{"number": None, "text": doc["text"]}]
        for page in pages:
            page_text = page.get("text") or ""
            lines = page_text.splitlines() or [page_text]
            for line_idx, line in enumerate(lines, start=1):
                pos = line.casefold().find(needle_cf)
                if pos != -1:
                    start = max(0, pos - 45)
                    end = min(len(line), pos + len(needle) + 45)
                    prefix = "…" if start > 0 else ""
                    suffix = "…" if end < len(line) else ""
                    snippet = f"{prefix}{line[start:end].strip()}{suffix}"
                    hits.append(
                        {
                            "doc_name": doc["name"],
                            "doc_sha": doc["sha"],
                            "category": doc.get("category") or CATEGORY_NOTES,
                            "page_number": page.get("number"),
                            "snippet": snippet,
                            "line_no": line_idx,
                        }
                    )
                    if len(hits) >= max_hits:
                        return hits
    return hits


def extract_candidate_terms(docs: list[Document], top_n: int = 18) -> list[CandidateTerm]:
    """Extract high-signal capitalized phrases and frequent terms from uploaded materials."""
    term_counts: collections.Counter[str] = collections.Counter()
    term_docs: dict[str, set[str]] = collections.defaultdict(set)

    phrase_re = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+(?:of|and|in|for|the)?\s*[A-Z][a-z]{2,}){0,2})\b")
    word_re = re.compile(r"\b[a-zA-Z]{4,}\b")

    for doc in docs:
        if doc.get("error") or not doc.get("text"):
            continue
        text = doc["text"][:200_000]
        doc_label = doc["name"]
        seen_in_doc: set[str] = set()

        for m in phrase_re.finditer(text):
            phrase = re.sub(r"\s+", " ", m.group(1)).strip()
            words = [w.lower() for w in re.findall(r"[A-Za-z]+", phrase)]
            if not words or all(w in STOPWORDS for w in words):
                continue
            if len(phrase) < 4 or len(phrase) > 48:
                continue
            key = phrase.casefold()
            term_counts[phrase] += 2
            if key not in seen_in_doc:
                term_docs[phrase].add(doc_label)
                seen_in_doc.add(key)

        for m in word_re.finditer(text):
            w = m.group(0).lower()
            if w in STOPWORDS:
                continue
            term_counts[w] += 1
            if w not in seen_in_doc:
                term_docs[w].add(doc_label)
                seen_in_doc.add(w)

    ranked = sorted(
        term_counts.items(),
        key=lambda kv: (len(term_docs[kv[0]]) * 10 + kv[1], kv[1]),
        reverse=True,
    )
    results: list[CandidateTerm] = []
    for term, score in ranked[: max(1, top_n)]:
        results.append(
            {
                "term": term.title() if term.islower() else term,
                "score": score,
                "doc_count": len(term_docs[term]),
                "sample_docs": sorted(term_docs[term])[:3],
            }
        )
    return results


def build_recall_prompts(topics: list[str], docs: list[Document]) -> list[RecallPrompt]:
    """Generate structured active-recall prompts grounded in user topics and uploaded text."""
    effective_topics = topics or ["Core Concepts", "Problem Solving", "Key Definitions"]
    prompts: list[RecallPrompt] = []

    for idx, topic in enumerate(effective_topics[:25]):
        hits = search_documents(docs, topic, max_hits=1)
        excerpt = hits[0]["snippet"] if hits else ""
        if idx % 3 == 0:
            ptype = "Concept Explanation"
            question = f"Explain '{topic}' from memory in 3–4 sentences without looking at your notes."
            steps = [
                "Define the core idea and when it applies.",
                "State any key formulas, rules, or edge cases.",
                "Check your explanation against your notes and mark gaps.",
            ]
        elif idx % 3 == 1:
            ptype = "Worked Application"
            question = f"Solve or outline a typical exam problem involving '{topic}' step by step."
            steps = [
                "Identify what is given and what the question asks.",
                "Select the relevant method or principle.",
                "Verify units, assumptions, and final sanity check.",
            ]
        else:
            ptype = "Contrast & Pitfalls"
            question = f"What are two common mistakes or misconceptions students make with '{topic}'?"
            steps = [
                "List two traps or similar concepts easily confused.",
                "Write how to distinguish them on an exam.",
                "Test yourself on one tricky example.",
            ]
        prompts.append(
            {
                "topic": topic,
                "prompt_type": ptype,
                "question": question,
                "context_excerpt": excerpt,
                "suggested_steps": steps,
            }
        )
    return prompts


def _csv_safe(value: str) -> str:
    """Neutralise spreadsheet formulas ("=...", "+...", "@...") in exported text."""
    return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


def roadmap_csv(plan: list[PlanItem]) -> bytes:
    """Serialise the plan as UTF-8 CSV (with BOM so Excel reads accents correctly)."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(["Topic", "Start date", "End date", "Learn minutes", "Practice minutes", "Weight", "Review"])
    for item in plan:
        writer.writerow(
            [
                _csv_safe(item["topic"]),
                item["start"].isoformat(),
                item["end"].isoformat(),
                item["learn"],
                item["practice"],
                item.get("weight", 1.0),
                "Yes" if item.get("is_review") else "No",
            ]
        )
    return ("\ufeff" + buffer.getvalue()).encode("utf-8")


def roadmap_markdown(profile: Profile, plan: list[PlanItem], sessions: list[StudySession]) -> str:
    """Render a clean Markdown study roadmap and session summary for export or notes."""
    lines: list[str] = [
        f"# {profile['subject']} — Study Roadmap",
        "",
        f"- **Exam Date:** {profile['exam_date'].isoformat()}",
        f"- **Daily Target:** {profile['minutes']} minutes",
        f"- **Confidence Level:** {profile['confidence']}",
        f"- **Priority Tier:** {profile.get('priority', DEFAULT_PRIORITY)}",
        f"- **Generated:** {date.today().isoformat()}",
        "",
        "## Schedule",
        "",
        "| Dates | Topic | Learn (min) | Practice (min) | Type |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for item in plan:
        date_str = item["start"].strftime("%d %b")
        if item["end"] != item["start"]:
            date_str += f" – {item['end'].strftime('%d %b')}"
        kind = "Spaced Review" if item.get("is_review") else "Topic Block"
        safe_topic = item["topic"].replace("|", "\\|")
        lines.append(f"| {date_str} | {safe_topic} | {item['learn']} | {item['practice']} | {kind} |")

    total_logged = sum(s["minutes"] for s in sessions)
    lines.extend(
        [
            "",
            "## Study Log Summary",
            "",
            f"- **Logged Sessions:** {len(sessions)}",
            f"- **Total Time Studied:** {format_duration(total_logged)}",
        ]
    )
    return "\n".join(lines) + "\n"


def export_bundle_json(
    profile: Profile | None,
    sessions: list[StudySession],
    mastery: dict[str, TopicMastery],
    doc_summaries: list[dict[str, Any]],
) -> str:
    """Export workspace state (excluding raw large document text) as JSON."""
    payload = {
        "app": APP_NAME,
        "version": APP_VERSION,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "profile": (
            {
                **profile,
                "exam_date": profile["exam_date"].isoformat(),
            }
            if profile
            else None
        ),
        "sessions": sessions,
        "mastery": mastery,
        "documents": doc_summaries,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
# =====================================================================
# Visual system
# =====================================================================
THEME_CSS = r'''@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@300;400;500;600&display=swap');

:root{
  --void:#05060b; --ink:#f2f4f8; --mist:#a3acbf; --dim:#6f7a90;
  --line:rgba(255,255,255,.10); --line-2:rgba(255,255,255,.22);
  --glass:rgba(255,255,255,.035); --glass-2:rgba(255,255,255,.07);
  --violet:#7c6cff; --cyan:#4fd2ff; --ok:#6ee7b7; --warn:#fbbf77; --err:#ff8f8f;
  --font:'Montserrat','Avenir Next','Segoe UI','Helvetica Neue',Arial,sans-serif;
  --ease:cubic-bezier(.2,.7,.2,1);
  color-scheme:dark;
}

/* ---------- base ---------- */
html{background:var(--void)!important}
body{background:transparent!important;font-family:var(--font)}
.stApp,[data-testid="stApp"],[data-testid="stAppViewContainer"],[data-testid="stMain"],.stMain,[data-testid="stBottom"]{background:transparent!important}
.stApp{color:var(--ink)!important;font-family:var(--font)!important}
.stApp p,.stApp li,.stApp label,.stApp summary,.stApp button,.stApp input,.stApp textarea,
.stApp [data-baseweb],.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stWidgetLabel"]{font-family:var(--font)!important}
.stApp [data-testid="stMarkdownContainer"] p{color:var(--mist)}
.stApp [data-testid="stCaptionContainer"],.stApp .stCaption{color:var(--dim)!important}
.stApp ::selection{background:rgba(124,108,255,.55);color:#fff}
[data-testid="stHeader"]{background:transparent!important}
[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stStatusWidget"],.stAppDeployButton,#MainMenu,footer{display:none!important}
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="collapsedControl"]{display:none!important}
.stApp .block-container,.stApp [data-testid="stMainBlockContainer"]{max-width:1180px;padding:1.6rem 2rem 3rem!important}
.stApp [data-testid="stHeaderActionElements"]{display:none!important}
.stApp a{color:var(--ink)}
:focus-visible{outline:2px solid rgba(170,160,255,.95)!important;outline-offset:3px!important}

/* hide the zero-height component iframe that mounts the effects */
.stApp [data-testid="stElementContainer"]:has(> iframe[height="0"]),
.stApp .stElementContainer:has(iframe[height="0"]),
.stApp [data-testid="stIFrame"][height="0"]{position:absolute!important;width:0!important;height:0!important;margin:0!important;padding:0!important;overflow:hidden!important;opacity:0;pointer-events:none}

/* ---------- top bar ---------- */
.stApp .st-key-topbar{margin-bottom:1.4rem;gap:0!important}
.brand{display:flex;align-items:center;gap:.8rem;color:var(--ink)}
.brand-mark{width:38px;height:38px;flex:0 0 auto}
.brand-name{font:500 .95rem/1 var(--font);letter-spacing:.14em}
.st-key-topbar [data-testid="stRadio"] [role="radiogroup"]{display:flex;flex-wrap:wrap;justify-content:flex-end;gap:.25rem}
.st-key-topbar [data-testid="stRadio"] label{margin:0!important;padding:.45rem 1.05rem;border-radius:999px;cursor:pointer;color:var(--mist);transition:color .2s,background .2s}
.st-key-topbar [data-testid="stRadio"] label>div:not([data-testid="stMarkdownContainer"]):not(:has([data-testid="stMarkdownContainer"])){display:none!important}
.st-key-topbar [data-testid="stRadio"] label input[type="radio"]{position:absolute!important;opacity:0!important;width:1px!important;height:1px!important;margin:0!important;pointer-events:none}
.st-key-topbar [data-testid="stRadio"] label p{margin:0!important;color:inherit!important;font:500 .86rem/1 var(--font)!important;letter-spacing:.04em}
.st-key-topbar [data-testid="stRadio"] label:hover{color:var(--ink)}
.st-key-topbar [data-testid="stRadio"] label:has(input:checked){color:var(--ink);background:var(--glass-2);box-shadow:inset 0 0 0 1px var(--line)}
.st-key-topbar [data-testid="stRadio"] label:has(input:focus-visible){outline:2px solid rgba(170,160,255,.95);outline-offset:2px}
@media (max-width:760px){.st-key-topbar [data-testid="stRadio"] [role="radiogroup"]{justify-content:flex-start;margin-top:.4rem}}

/* ---------- hero ---------- */
.stApp .st-key-hero{box-sizing:border-box;position:relative;overflow:hidden;min-height:clamp(480px,64vh,620px);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:0!important;padding:3rem 1.5rem;border:1px solid var(--line);border-radius:6px;background:linear-gradient(180deg,rgba(255,255,255,.02),rgba(255,255,255,0) 60%)}
.hero-copy{text-align:center}
.stApp h1.hero-title{font:300 clamp(2.3rem,8.2vw,5.4rem)/1 var(--font)!important;letter-spacing:.34em;padding:0 0 0 .34em!important;margin:0!important;text-transform:uppercase;color:var(--ink)!important;text-shadow:0 2px 44px rgba(0,0,0,.7);animation:saiRise 1.5s var(--ease) both}
.hero-rule{width:56px;height:1px;background:rgba(255,255,255,.42);margin:1.7rem auto 1.4rem}
.stApp p.hero-tag{font:500 .74rem/1.5 var(--font)!important;letter-spacing:.34em;text-transform:uppercase;color:var(--mist)!important;padding-left:.34em;margin:0!important;text-shadow:0 1px 20px rgba(0,0,0,.8)}
.stApp .st-key-hero_cta{margin-top:2.2rem;width:auto!important}
.stApp .st-key-hero_cta button{padding:.9rem 2.6rem!important;min-height:3rem!important;border-color:rgba(255,255,255,.6)!important;background:rgba(5,6,11,.35)!important;backdrop-filter:blur(6px)}
@keyframes saiRise{from{opacity:0;letter-spacing:.72em;filter:blur(10px)}to{opacity:1;letter-spacing:.34em;filter:blur(0)}}

/* ---------- page header ---------- */
.stApp h1.page-title{font:300 clamp(1.4rem,2.5vw,2rem)/1.15 var(--font)!important;letter-spacing:.3em;text-transform:uppercase;color:var(--ink)!important;margin:.6rem 0 0!important;padding:0!important}
.page-rule{width:44px;height:1px;background:var(--line-2);margin:1.2rem 0 1rem}
.stApp p.page-sub{color:var(--mist)!important;font-size:.95rem!important;line-height:1.75;max-width:62ch;margin:0 0 1.6rem!important}

/* ---------- stats ---------- */
.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-top:1px solid var(--line);border-bottom:1px solid var(--line);margin:1.6rem 0 1.4rem}
.stat{padding:1.15rem 1.3rem;border-left:1px solid var(--line)}
.stat:first-child{border-left:0;padding-left:.2rem}
.stat-label{font-size:.78rem;color:var(--mist);font-weight:500}
.stat-value{font:300 1.9rem/1.2 var(--font);letter-spacing:.02em;color:var(--ink);margin:.35rem 0 .15rem}
.stat-note{font-size:.74rem;color:var(--dim)}
@media (max-width:760px){.stats{grid-template-columns:repeat(2,minmax(0,1fr))}.stat:nth-child(odd){border-left:0;padding-left:.2rem}.stat:nth-child(n+3){border-top:1px solid var(--line)}}

/* ---------- panels ---------- */
.stApp [class*="st-key-box-"]{background:var(--glass);border:1px solid var(--line);border-radius:16px;padding:1.5rem 1.6rem!important;backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px)}
.stApp h3.box-title{font:500 1.02rem/1.3 var(--font)!important;letter-spacing:.01em;color:var(--ink)!important;margin:0 0 .25rem!important;padding:0!important}
.stApp p.box-sub{font-size:.86rem!important;color:var(--mist)!important;margin:0 0 .6rem!important;line-height:1.65}

/* ---------- workflow ---------- */
.flow{margin-top:.5rem}
.flow-row{display:flex;gap:1rem;align-items:center;padding:.95rem 0;border-top:1px solid var(--line)}
.flow-row:first-child{border-top:0}
.flow-num{flex:0 0 2rem;width:2rem;height:2rem;border:1px solid var(--line-2);border-radius:50%;display:grid;place-items:center;font-size:.76rem;font-weight:500;color:var(--mist)}
.flow-row.is-done .flow-num{background:var(--ink);border-color:var(--ink);color:var(--void)}
.flow-body{flex:1 1 auto;min-width:0}
.flow-title{font-weight:500;font-size:.95rem;color:var(--ink)}
.flow-detail{font-size:.84rem;color:var(--mist);margin-top:.1rem}
.flow-state{font-size:.78rem;color:var(--dim);white-space:nowrap}
.flow-row.is-done .flow-state{color:var(--ok)}

/* ---------- notices ---------- */
.notice{padding:.85rem 1.1rem;border:1px solid var(--line);border-left:2px solid var(--cyan);border-radius:10px;background:var(--glass);font-size:.9rem;color:var(--ink);line-height:1.6;margin:.2rem 0 1.1rem}
.notice-success{border-left-color:var(--ok)}.notice-warning{border-left-color:var(--warn)}.notice-error{border-left-color:var(--err)}
.stApp p.fineprint{font-size:.78rem!important;color:var(--dim)!important;line-height:1.7;margin:0!important}

/* ---------- roadmap ---------- */
.rm{border-top:1px solid var(--line)}
.rm-row{display:grid;grid-template-columns:minmax(120px,170px) minmax(0,1fr) 88px;gap:1.4rem;align-items:center;padding:1.1rem 1rem;border-bottom:1px solid var(--line)}
.rm-row.is-now{background:linear-gradient(90deg,rgba(124,108,255,.10),rgba(124,108,255,0));box-shadow:inset 2px 0 0 var(--violet)}
.rm-dates{font-weight:500;font-size:.9rem;color:var(--ink)}
.rm-span{font-size:.76rem;color:var(--dim);margin-top:.15rem}
.rm-topic{font-weight:500;font-size:.98rem;color:var(--ink);overflow-wrap:anywhere}
.rm-bar{display:flex;height:4px;border-radius:99px;overflow:hidden;background:var(--glass-2);margin:.65rem 0 .45rem}
.rm-learn{background:linear-gradient(90deg,var(--violet),#9a8dff)}
.rm-practice{background:var(--cyan)}
.rm-legend{font-size:.76rem;color:var(--mist)}
.rm-badge{justify-self:end;font-size:.72rem;font-weight:500;letter-spacing:.12em;text-transform:uppercase;color:var(--ink);border:1px solid var(--line-2);border-radius:999px;padding:.3rem .8rem}
@media (max-width:760px){.rm-row{grid-template-columns:1fr;gap:.5rem}}

/* ---------- inputs ---------- */
.stApp [data-testid="stWidgetLabel"],.stApp [data-testid="stWidgetLabel"] p,.stApp label p{color:var(--mist)!important;font-size:.84rem!important;font-weight:500!important}
.stApp [data-baseweb="input"],.stApp [data-baseweb="base-input"],.stApp [data-baseweb="textarea"]{background:rgba(255,255,255,.04)!important;border-radius:10px!important;border-color:var(--line)!important}
.stApp [data-baseweb="input"],.stApp [data-baseweb="textarea"]{border:1px solid var(--line)!important}
.stApp [data-baseweb="input"] input,.stApp [data-baseweb="textarea"] textarea,.stApp textarea,.stApp input[type="text"]{color:var(--ink)!important;-webkit-text-fill-color:var(--ink)!important;caret-color:#fff;background:transparent!important}
.stApp textarea:disabled{-webkit-text-fill-color:var(--mist)!important;color:var(--mist)!important;opacity:1!important}
.stApp ::placeholder{color:var(--dim)!important;-webkit-text-fill-color:var(--dim)!important;opacity:1!important}
.stApp [data-baseweb="input"]:focus-within,.stApp [data-baseweb="textarea"]:focus-within{border-color:rgba(170,160,255,.8)!important;box-shadow:0 0 0 3px rgba(124,108,255,.22)!important}
.stApp [data-baseweb="select"]>div{background:rgba(255,255,255,.04)!important;border:1px solid var(--line)!important;border-radius:10px!important;color:var(--ink)!important}
.stApp [data-baseweb="select"]>div *{color:var(--ink)!important;-webkit-text-fill-color:var(--ink)!important}
.stApp [data-baseweb="select"] svg{fill:var(--mist)!important}
.stApp [data-baseweb="select"]>div:focus-within{border-color:rgba(170,160,255,.8)!important;box-shadow:0 0 0 3px rgba(124,108,255,.22)!important}
.stApp [data-testid="stSlider"] [role="slider"]{background:var(--ink)!important;box-shadow:0 0 0 4px rgba(124,108,255,.35)!important}
.stApp [data-testid="stSliderThumbValue"],.stApp [data-testid="stSliderThumbValue"] *{color:var(--ink)!important;background:transparent!important}
.stApp [data-testid="stTickBarMin"],.stApp [data-testid="stTickBarMax"]{color:var(--dim)!important}
.stApp [data-testid="stForm"]{border:0!important;padding:0!important;background:transparent!important}

/* ---------- buttons ---------- */
.stApp .stButton>button,.stApp .stDownloadButton>button,.stApp .stFormSubmitButton>button,
.stApp [data-testid="stFormSubmitButton"]>button,.stApp [data-testid="stFileUploaderDropzone"] button{
  background:transparent!important;color:var(--ink)!important;border:1px solid rgba(255,255,255,.5)!important;border-radius:999px!important;
  padding:.62rem 1.6rem!important;min-height:2.7rem;font:500 .72rem/1 var(--font)!important;letter-spacing:.22em!important;text-transform:uppercase;
  box-shadow:none!important;transition:background .25s var(--ease),color .25s var(--ease),border-color .25s var(--ease),transform .2s var(--ease)}
.stApp .stButton>button:hover,.stApp .stDownloadButton>button:hover,.stApp .stFormSubmitButton>button:hover,
.stApp [data-testid="stFormSubmitButton"]>button:hover,.stApp [data-testid="stFileUploaderDropzone"] button:hover{background:var(--ink)!important;color:var(--void)!important;border-color:var(--ink)!important}
.stApp .stButton>button:active,.stApp .stDownloadButton>button:active,.stApp [data-testid="stFormSubmitButton"]>button:active{transform:scale(.98)}
.stApp .stButton>button p,.stApp .stDownloadButton>button p,.stApp .stFormSubmitButton>button p,.stApp [data-testid="stFormSubmitButton"]>button p,.stApp [data-testid="stFileUploaderDropzone"] button p,
.stApp .stButton>button div,.stApp .stDownloadButton>button div,.stApp [data-testid="stFormSubmitButton"]>button div{color:inherit!important;font:inherit!important;letter-spacing:inherit!important;margin:0!important}

/* ---------- uploader, expander, misc ---------- */
.stApp [data-testid="stFileUploaderDropzone"]{background:rgba(255,255,255,.03)!important;border:1px dashed var(--line-2)!important;border-radius:14px!important}
.stApp [data-testid="stFileUploaderDropzone"] *{color:var(--mist)!important}
.stApp [data-testid="stFileUploaderDropzone"] button,.stApp [data-testid="stFileUploaderDropzone"] button *{color:var(--ink)!important}
.stApp [data-testid="stFileUploaderDropzone"] button:hover,.stApp [data-testid="stFileUploaderDropzone"] button:hover *{color:var(--void)!important}
.stApp [data-testid="stFileUploaderFile"] *{color:var(--mist)!important}
.stApp [data-testid="stExpander"],.stApp [data-testid="stExpander"] details{background:var(--glass)!important;border:1px solid var(--line)!important;border-radius:12px!important}
.stApp [data-testid="stExpander"] summary,.stApp [data-testid="stExpander"] summary *{color:var(--ink)!important}
.stApp [data-testid="stExpander"] summary:hover{background:var(--glass-2)!important}
.stApp [data-testid="stSpinner"] *{color:var(--mist)!important}
.stApp hr{border-color:var(--line)!important}
.foot{margin-top:2.4rem;padding-top:1.4rem;border-top:1px solid var(--line)}

@media (max-width:760px){
  .stApp .block-container,.stApp [data-testid="stMainBlockContainer"]{padding:1rem 1rem 2.5rem!important}
  .stApp [class*="st-key-box-"]{padding:1.2rem 1.1rem!important}
  .stApp .st-key-hero{min-height:480px;padding:2.5rem 1rem}
}
@media (prefers-reduced-motion:reduce){
  .stApp *,.stApp *::before,.stApp *::after{animation:none!important;transition:none!important}
}
.stApp .stButton>button:disabled,.stApp .stButton>button:disabled:hover{opacity:.35;cursor:not-allowed;background:transparent!important;color:var(--ink)!important;border-color:rgba(255,255,255,.5)!important}
.stat-value.is-text{font-size:1.2rem;font-weight:400;line-height:1.5;overflow-wrap:anywhere}
'''

FX_VERSION = "1.0.1"
FX_JS = r'''/* StudyAI FX engine: starfield, 3D orb, liquid cursor reveal. Runs in the host page. */
(function () {
  "use strict";
  var VERSION = "__VERSION__";
  var w = window;
  if (w.__studyaiFx && w.__studyaiFx.version === VERSION) return;
  if (w.__studyaiFx && w.__studyaiFx.destroy) { try { w.__studyaiFx.destroy(); } catch (e) {} }

  var doc = document;
  var reduced = w.matchMedia && w.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var finePointer = w.matchMedia && w.matchMedia("(hover: hover) and (pointer: fine)").matches;
  var disposers = [];
  var rafId = 0;
  var alive = true;

  function on(target, type, fn, opts) {
    target.addEventListener(type, fn, opts);
    disposers.push(function () { target.removeEventListener(type, fn, opts); });
  }
  function clamp(v, a, b) { return Math.min(b, Math.max(a, v)); }
  function guard(fn) {
    try { return fn(); } catch (e) { if (w.console) console.warn("[StudyAI] effect disabled:", e && e.message); return null; }
  }

  function makeCanvas(id, css) {
    var c = doc.createElement("canvas");
    c.id = id;
    c.setAttribute("aria-hidden", "true");
    c.style.cssText = css;
    return c;
  }
  function getGL(canvas, opts) {
    try {
      return canvas.getContext("webgl", opts) || canvas.getContext("experimental-webgl", opts);
    } catch (e) { return null; }
  }
  function compile(gl, type, src) {
    var s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      var log = gl.getShaderInfoLog(s);
      gl.deleteShader(s);
      throw new Error("shader: " + log);
    }
    return s;
  }
  function program(gl, vs, fs) {
    var p = gl.createProgram();
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error("link: " + gl.getProgramInfoLog(p));
    return p;
  }

  /* ---------------------------------------------------------------- stars */
  var stars = guard(function () {
    var canvas = makeCanvas("sai-stars",
      "position:fixed;inset:0;width:100vw;height:100vh;z-index:-2;pointer-events:none;display:block;background:radial-gradient(120% 90% at 50% 12%,rgba(46,40,96,.32) 0%,rgba(12,12,26,.12) 55%,rgba(5,6,11,0) 100%);");
    doc.body.insertBefore(canvas, doc.body.firstChild);
    disposers.push(function () { canvas.remove(); });
    var ctx = canvas.getContext("2d");
    var list = [], W = 0, H = 0, dpr = 1;
    var seed = 20241;
    function rnd() { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; }
    function resize() {
      dpr = Math.min(w.devicePixelRatio || 1, 2);
      W = w.innerWidth; H = w.innerHeight;
      canvas.width = Math.floor(W * dpr); canvas.height = Math.floor(H * dpr);
      seed = 20241; list = [];
      var n = Math.round(clamp(W * H / 5200, 90, 380));
      for (var i = 0; i < n; i++) {
        list.push({
          x: rnd(), y: rnd(),
          r: 0.35 + Math.pow(rnd(), 3) * 1.5,
          a: 0.25 + rnd() * 0.65,
          tw: 0.4 + rnd() * 1.6, ph: rnd() * 6.283,
          z: 0.15 + rnd() * 0.85
        });
      }
    }
    resize();
    on(w, "resize", resize);
    var mx = 0, my = 0, sx = 0, sy = 0;
    on(w, "pointermove", function (e) { mx = e.clientX / w.innerWidth - 0.5; my = e.clientY / w.innerHeight - 0.5; }, { passive: true });
    var lastDraw = -1e9;
    function draw(t) {
      if (t - lastDraw < 32 && lastDraw > 0) return;
      lastDraw = t;
      sx += (mx - sx) * 0.08; sy += (my - sy) * 0.08;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      for (var i = 0; i < list.length; i++) {
        var s = list[i];
        var tw = reduced ? 1 : 0.65 + 0.35 * Math.sin(t * 0.001 * s.tw + s.ph);
        var x = ((s.x * W + sx * -26 * s.z) % W + W) % W;
        var y = ((s.y * H + sy * -26 * s.z) % H + H) % H;
        ctx.globalAlpha = s.a * tw;
        ctx.fillStyle = "#dfe6ff";
        ctx.beginPath(); ctx.arc(x, y, s.r, 0, 6.2832); ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
    return { draw: draw };
  });

  /* ------------------------------------------------------------------ orb */
  var NOISE = [
    "vec3 mod289(vec3 x){return x-floor(x*(1.0/289.0))*289.0;}",
    "vec4 mod289(vec4 x){return x-floor(x*(1.0/289.0))*289.0;}",
    "vec4 permute(vec4 x){return mod289(((x*34.0)+1.0)*x);}",
    "vec4 taylorInvSqrt(vec4 r){return 1.79284291400159-0.85373472095314*r;}",
    "float snoise(vec3 v){",
    " const vec2 C=vec2(1.0/6.0,1.0/3.0); const vec4 D=vec4(0.0,0.5,1.0,2.0);",
    " vec3 i=floor(v+dot(v,C.yyy)); vec3 x0=v-i+dot(i,C.xxx);",
    " vec3 g=step(x0.yzx,x0.xyz); vec3 l=1.0-g; vec3 i1=min(g.xyz,l.zxy); vec3 i2=max(g.xyz,l.zxy);",
    " vec3 x1=x0-i1+C.xxx; vec3 x2=x0-i2+C.yyy; vec3 x3=x0-D.yyy;",
    " i=mod289(i);",
    " vec4 p=permute(permute(permute(i.z+vec4(0.0,i1.z,i2.z,1.0))+i.y+vec4(0.0,i1.y,i2.y,1.0))+i.x+vec4(0.0,i1.x,i2.x,1.0));",
    " float n_=0.142857142857; vec3 ns=n_*D.wyz-D.xzx;",
    " vec4 j=p-49.0*floor(p*ns.z*ns.z); vec4 x_=floor(j*ns.z); vec4 y_=floor(j-7.0*x_);",
    " vec4 x=x_*ns.x+ns.yyyy; vec4 y=y_*ns.x+ns.yyyy; vec4 h=1.0-abs(x)-abs(y);",
    " vec4 b0=vec4(x.xy,y.xy); vec4 b1=vec4(x.zw,y.zw);",
    " vec4 s0=floor(b0)*2.0+1.0; vec4 s1=floor(b1)*2.0+1.0; vec4 sh=-step(h,vec4(0.0));",
    " vec4 a0=b0.xzyw+s0.xzyw*sh.xxyy; vec4 a1=b1.xzyw+s1.xzyw*sh.zzww;",
    " vec3 p0=vec3(a0.xy,h.x); vec3 p1=vec3(a0.zw,h.y); vec3 p2=vec3(a1.xy,h.z); vec3 p3=vec3(a1.zw,h.w);",
    " vec4 norm=taylorInvSqrt(vec4(dot(p0,p0),dot(p1,p1),dot(p2,p2),dot(p3,p3)));",
    " p0*=norm.x; p1*=norm.y; p2*=norm.z; p3*=norm.w;",
    " vec4 m=max(0.6-vec4(dot(x0,x0),dot(x1,x1),dot(x2,x2),dot(x3,x3)),0.0); m=m*m;",
    " return 42.0*dot(m*m,vec4(dot(p0,x0),dot(p1,x1),dot(p2,x2),dot(p3,x3)));",
    "}"
  ].join("\n");

  var ORB_VS = [
    "precision highp float;",
    "attribute vec3 position;",
    "uniform float uTime; uniform mat4 uProj; uniform mat4 uView; uniform float uAmp;",
    "varying vec3 vN; varying vec3 vP; varying float vH;",
    NOISE,
    "float field(vec3 p){",
    " vec3 q=p*0.95+vec3(0.0,uTime*0.04,uTime*0.025);",
    " float base=snoise(q)*0.42;",
    " float rn=snoise(q*1.7+7.3); float ridge=1.0-sqrt(rn*rn+0.03);",
    " ridge=ridge*ridge*0.26;",
    " float fold=sin(dot(p,vec3(1.1,3.4,0.8))*3.2+snoise(q*1.3)*2.0)*0.21;",
    " return (base+ridge+fold)*uAmp;",
    "}",
    "vec3 displaced(vec3 p){return p*(1.0+field(p)*0.34);}",
    "void main(){",
    " vec3 p=normalize(position);",
    " vec3 up=abs(p.y)>0.98?vec3(1.0,0.0,0.0):vec3(0.0,1.0,0.0);",
    " vec3 t1=normalize(cross(up,p)); vec3 t2=cross(p,t1);",
    " float e=0.02;",
    " vec3 a=displaced(p);",
    " vec3 b=displaced(normalize(p+t1*e));",
    " vec3 c=displaced(normalize(p+t2*e));",
    " vN=normalize(cross(b-a,c-a));",
    " if(dot(vN,p)<0.0) vN=-vN;",
    " vP=a; vH=field(p);",
    " vec4 vp=uView*vec4(a,1.0);",
    " gl_Position=uProj*vp;",
    "}"
  ].join("\n");

  var ORB_FS = [
    "precision highp float;",
    "varying vec3 vN; varying vec3 vP; varying float vH;",
    "uniform mat4 uView; uniform float uTime; uniform vec2 uMouse;",
    "void main(){",
    " vec3 n=normalize(mat3(uView)*vN);",
    " vec3 V=vec3(0.0,0.0,1.0);",
    " vec3 L1=normalize(vec3(-0.85+uMouse.x*0.6,0.55-uMouse.y*0.5,0.22));",
    " vec3 L2=normalize(vec3(0.9,-0.1,-0.45));",
    " float d1=max(dot(n,L1),0.0); float d2=pow(max(dot(n,L2),0.0),2.0);",
    " float fres=pow(1.0-max(dot(n,V),0.0),2.6);",
    " vec3 H1=normalize(L1+V); float spec=pow(max(dot(n,H1),0.0),42.0);",
    " float ao=smoothstep(-0.55,0.45,vH);",
    " vec3 base=vec3(0.020,0.022,0.030);",
    " vec3 col=base+vec3(0.80,0.81,0.84)*pow(d1,1.5)*0.72+vec3(0.24,0.27,0.36)*d2*0.42;",
    " col*=0.30+0.70*ao;",
    " col+=vec3(0.62,0.66,0.76)*fres*0.26;",
    " col+=vec3(1.0)*spec*0.40;",
    " gl_FragColor=vec4(col,1.0);",
    "}"
  ].join("\n");

  function perspective(fovy, aspect, near, far) {
    var f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
  }
  function viewMatrix(rx, ry, dist) {
    var cx = Math.cos(rx), sx = Math.sin(rx), cy = Math.cos(ry), sy = Math.sin(ry);
    // translate(0,0,-dist) * rotX(rx) * rotY(ry), column-major
    return new Float32Array([
      cy, sx * sy, -cx * sy, 0,
      0, cx, sx, 0,
      sy, -sx * cy, cx * cy, 0,
      0, 0, -dist, 1
    ]);
  }
  function sphere(seg, ring) {
    var verts = [], idx = [];
    for (var y = 0; y <= ring; y++) {
      var v = y / ring, th = v * Math.PI;
      for (var x = 0; x <= seg; x++) {
        var u = x / seg, ph = u * Math.PI * 2;
        verts.push(Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph));
      }
    }
    for (var j = 0; j < ring; j++) for (var i = 0; i < seg; i++) {
      var a = j * (seg + 1) + i, b = a + seg + 1;
      idx.push(a, b, a + 1, b, b + 1, a + 1);
    }
    return { verts: new Float32Array(verts), idx: new Uint16Array(idx) };
  }

  var orb = guard(function () {
    var canvas = makeCanvas("sai-orb",
      "position:fixed;left:0;top:0;width:10px;height:10px;z-index:-1;pointer-events:none;display:none;will-change:transform;");
    var gl = getGL(canvas, { alpha: true, antialias: true, premultipliedAlpha: true, powerPreference: "default" });
    if (!gl) return null;
    var prog = program(gl, ORB_VS, ORB_FS);
    gl.useProgram(prog);
    var mesh = sphere(128, 96);
    var vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, mesh.verts, gl.STATIC_DRAW);
    var ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.idx, gl.STATIC_DRAW);
    var loc = gl.getAttribLocation(prog, "position");
    gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
    var U = {};
    ["uTime", "uProj", "uView", "uAmp", "uMouse"].forEach(function (n) { U[n] = gl.getUniformLocation(prog, n); });
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK);
    gl.clearColor(0, 0, 0, 0);
    doc.body.appendChild(canvas);   // never inside Streamlit's own (React-managed) elements
    disposers.push(function () {
      canvas.remove();
      var ext = gl.getExtension("WEBGL_lose_context"); if (ext) ext.loseContext();
    });
    var lastW = 0, mx = 0, my = 0, smx = 0, smy = 0, lost = false, shown = false;
    on(w, "pointermove", function (e) { mx = e.clientX / w.innerWidth - 0.5; my = e.clientY / w.innerHeight - 0.5; }, { passive: true });
    on(canvas, "webglcontextlost", function (e) { e.preventDefault(); lost = true; });
    on(canvas, "webglcontextrestored", function () { lost = false; });

    function hide() { if (shown) { canvas.style.display = "none"; shown = false; } }
    function draw(t) {
      if (lost) return;
      var host = doc.querySelector(".st-key-hero");
      if (!host) return hide();
      var r = host.getBoundingClientRect();
      if (r.width < 40 || r.height < 40 || r.bottom < 0 || r.top > w.innerHeight) return hide();
      var size = Math.max(40, Math.round(Math.min(r.width * 0.78, 580, r.height * 1.05)));
      var left = Math.round(r.left + r.width / 2 - size / 2), top = Math.round(r.top + r.height * 0.45 - size / 2);
      var cl = Math.max(0, r.left - left), ct = Math.max(0, r.top - top);
      var cr = Math.max(0, left + size - r.right), cb = Math.max(0, top + size - r.bottom);
      canvas.style.clipPath = "inset(" + ct + "px " + cr + "px " + cb + "px " + cl + "px)";
      canvas.style.width = size + "px"; canvas.style.height = size + "px";
      canvas.style.transform = "translate(" + left + "px," + top + "px)";
      if (!shown) { canvas.style.display = "block"; shown = true; }
      var pw = Math.round(size * Math.min(w.devicePixelRatio || 1, 2));
      if (pw !== lastW) { canvas.width = pw; canvas.height = pw; lastW = pw; gl.viewport(0, 0, pw, pw); }
      smx += (mx - smx) * 0.05; smy += (my - smy) * 0.05;
      var time = reduced ? 8.0 : t * 0.001;
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniform1f(U.uTime, time);
      gl.uniform1f(U.uAmp, 0.95);
      gl.uniform2f(U.uMouse, smx, smy);
      gl.uniformMatrix4fv(U.uProj, false, perspective(0.62, 1, 0.1, 20));
      gl.uniformMatrix4fv(U.uView, false, viewMatrix(0.30 + smy * 0.30, (reduced ? 0.6 : time * 0.09) + smx * 0.45, 5.8));
      gl.drawElements(gl.TRIANGLES, mesh.idx.length, gl.UNSIGNED_SHORT, 0);
    }
    return { draw: draw };
  });

  /* -------------------------------------------------------- liquid cursor */
  var MAXP = 28;
  var LIQ_VS = "attribute vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}";
  var LIQ_FS = [
    "precision highp float;",
    "uniform vec2 uRes; uniform float uTime; uniform vec4 uPts[" + MAXP + "]; uniform float uGlow;",
    NOISE,
    "float smin(float a,float b,float k){float h=max(k-abs(a-b),0.0)/k;return min(a,b)-h*h*k*0.25;}",
    "void main(){",
    " vec2 px=gl_FragCoord.xy; vec2 uv=px/uRes;",
    " float warp=snoise(vec3(px*0.011,uTime*0.35))*9.0+snoise(vec3(px*0.027,uTime*0.6+4.0))*3.5;",
    " vec2 q=px+vec2(warp,snoise(vec3(px*0.011+9.0,uTime*0.35))*9.0);",
    " float d=1e5;",
    " for(int i=0;i<" + MAXP + ";i++){",
    "  vec4 pt=uPts[i]; if(pt.w<=0.0) continue;",
    "  d=smin(d,length(q-pt.xy)-pt.z,pt.z*1.1+8.0);",
    " }",
    " if(d>40.0){gl_FragColor=vec4(0.0);return;}",
    " float edge=1.5;",
    " float mask=1.0-smoothstep(-edge,edge,d);",
    " float depth=clamp(-d/42.0,0.0,1.0);",
    " float rim=smoothstep(-9.0,0.0,d)*(1.0-smoothstep(0.0,2.5,d));",
    " vec3 c1=vec3(0.40,0.34,0.96); vec3 c2=vec3(0.28,0.82,1.0); vec3 c3=vec3(0.95,0.55,0.98);",
    " float flow=snoise(vec3(px*0.004,uTime*0.18))*0.5+0.5;",
    " float flow2=snoise(vec3(px*0.007+3.0,uTime*0.25))*0.5+0.5;",
    " vec3 col=mix(c1,c2,smoothstep(0.30,0.70,flow)); col=mix(col,c3,smoothstep(0.45,0.80,flow2)*0.7);",
    " vec2 g=fract(px/22.0)-0.5; float dots=smoothstep(0.16,0.04,length(g));",
    " vec2 cell=floor(px/22.0); float tw=0.55+0.45*sin(uTime*2.0+dot(cell,vec2(12.9898,78.233)));",
    " vec3 fill=col*(0.55+0.45*depth)+vec3(0.85,0.92,1.0)*dots*0.85*tw*(0.35+0.65*depth);",
    " vec3 edgeCol=vec3(0.88,0.93,1.0)*rim*0.85;",
    " float a=mask*clamp(0.58+0.38*depth+rim*0.4,0.0,1.0)*uGlow;",
    " gl_FragColor=vec4((fill+edgeCol)*a,a);",
    "}"
  ].join("\n");

  var liquid = guard(function () {
    if (reduced || !finePointer) return null;
    var canvas = makeCanvas("sai-liquid",
      "position:fixed;inset:0;width:100vw;height:100vh;z-index:99990;pointer-events:none;mix-blend-mode:screen;display:block;");
    var gl = getGL(canvas, { alpha: true, antialias: false, premultipliedAlpha: true, powerPreference: "low-power" });
    if (!gl) return null;
    var prog;
    try { prog = program(gl, LIQ_VS, LIQ_FS); } catch (e) { if (w.console) console.warn("[StudyAI] liquid cursor disabled:", e.message); return null; }
    doc.body.appendChild(canvas);
    disposers.push(function () {
      canvas.remove();
      var ext = gl.getExtension("WEBGL_lose_context"); if (ext) ext.loseContext();
    });
    gl.useProgram(prog);
    var qb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, qb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    var pl = gl.getAttribLocation(prog, "p"); gl.enableVertexAttribArray(pl); gl.vertexAttribPointer(pl, 2, gl.FLOAT, false, 0, 0);
    var uRes = gl.getUniformLocation(prog, "uRes"), uTime = gl.getUniformLocation(prog, "uTime"),
        uPts = gl.getUniformLocation(prog, "uPts"), uGlow = gl.getUniformLocation(prog, "uGlow");
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(0, 0, 0, 0);

    var SCALE = 0.5, W = 0, H = 0, lost = false;
    function resize() {
      W = Math.max(2, Math.round(w.innerWidth * SCALE)); H = Math.max(2, Math.round(w.innerHeight * SCALE));
      canvas.width = W; canvas.height = H; gl.viewport(0, 0, W, H);
    }
    resize(); on(w, "resize", resize);
    on(canvas, "webglcontextlost", function (e) { e.preventDefault(); lost = true; });
    on(canvas, "webglcontextrestored", function () { lost = false; });

    var pts = [], head = { x: -999, y: -999, vx: 0, vy: 0 }, target = { x: -999, y: -999 };
    var seen = false, lastSpawn = { x: 0, y: 0 }, lastMove = 0, active = false, cleared = true, glow = 0;
    var data = new Float32Array(MAXP * 4);

    on(w, "pointermove", function (e) {
      if (e.pointerType && e.pointerType !== "mouse" && e.pointerType !== "pen") return;
      target.x = e.clientX; target.y = e.clientY; lastMove = performance.now();
      if (!seen) { seen = true; head.x = target.x; head.y = target.y; lastSpawn.x = head.x; lastSpawn.y = head.y; }
      active = true;
    }, { passive: true });
    on(doc.documentElement, "pointerleave", function () { active = false; });
    on(w, "blur", function () { active = false; });

    function spawn(x, y, life, rad, now) {
      pts.push({ x: x, y: y, born: now, life: life, rad: rad });
      if (pts.length > MAXP - 1) pts.shift();
    }
    function draw(t, dt) {
      if (lost) return;
      var now = t;
      if (seen) {
        var k = 1 - Math.pow(0.0009, dt / 1000);
        var px = head.x, py = head.y;
        head.x += (target.x - head.x) * k; head.y += (target.y - head.y) * k;
        head.vx = (head.x - px) / Math.max(dt, 1) * 16; head.vy = (head.y - py) / Math.max(dt, 1) * 16;
        var dist = Math.hypot(head.x - lastSpawn.x, head.y - lastSpawn.y);
        var speed = Math.hypot(head.vx, head.vy);
        if (active && dist > 9) {
          var steps = Math.min(8, Math.floor(dist / 9));
          for (var s = 1; s <= steps; s++) {
            var f = s / steps;
            spawn(lastSpawn.x + (head.x - lastSpawn.x) * f, lastSpawn.y + (head.y - lastSpawn.y) * f,
              950 + Math.min(speed, 40) * 9, 15 + Math.min(speed, 40) * 0.55, now);
          }
          lastSpawn.x = head.x; lastSpawn.y = head.y;
        }
      }
      for (var i = pts.length - 1; i >= 0; i--) if (now - pts[i].born > pts[i].life) pts.splice(i, 1);

      var idle = !active && pts.length === 0;
      glow += ((active || pts.length ? 1 : 0) - glow) * 0.12;
      if (idle) { if (!cleared) { gl.clear(gl.COLOR_BUFFER_BIT); cleared = true; } return; }
      cleared = false;

      data.fill(0);
      var n = 0;
      for (var j = 0; j < pts.length && n < MAXP - 1; j++, n++) {
        var p = pts[j], age = (now - p.born) / p.life, e = 1 - age;
        var r = p.rad * (0.25 + 0.75 * e * e * (3 - 2 * e)) * SCALE;
        data[n * 4] = p.x * SCALE; data[n * 4 + 1] = (w.innerHeight - p.y) * SCALE; data[n * 4 + 2] = r; data[n * 4 + 3] = 1;
      }
      if (seen && (active || pts.length)) {
        var hr = (active ? 24 : 12) * SCALE;
        data[n * 4] = head.x * SCALE; data[n * 4 + 1] = (w.innerHeight - head.y) * SCALE; data[n * 4 + 2] = hr; data[n * 4 + 3] = 1;
      }
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform2f(uRes, W, H);
      gl.uniform1f(uTime, now * 0.001);
      gl.uniform1f(uGlow, clamp(glow, 0, 1));
      gl.uniform4fv(uPts, data);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    return { draw: draw };
  });

  /* ----------------------------------------------------------- cursor ring */
  var ring = guard(function () {
    if (!finePointer) return null;
    var el = doc.createElement("div");
    el.id = "sai-ring"; el.setAttribute("aria-hidden", "true");
    el.style.cssText = "position:fixed;left:0;top:0;width:34px;height:34px;margin:-17px 0 0 -17px;border:1px solid rgba(255,255,255,.55);border-radius:50%;z-index:99995;pointer-events:none;opacity:0;transition:opacity .25s ease,width .25s ease,height .25s ease,margin .25s ease,background .25s ease,border-color .25s ease;will-change:transform;";
    doc.body.appendChild(el);
    disposers.push(function () { el.remove(); });
    var x = -100, y = -100, tx = -100, ty = -100, shown = false, big = false;
    var SEL = "a,button,[role=button],[role=tab],input,textarea,select,label,summary,[data-baseweb=select],[data-testid=stFileUploaderDropzone]";
    on(w, "pointermove", function (e) {
      if (e.pointerType && e.pointerType !== "mouse" && e.pointerType !== "pen") return;
      tx = e.clientX; ty = e.clientY;
      if (!shown) { x = tx; y = ty; shown = true; el.style.opacity = "1"; }
      var hit = e.target && e.target.closest ? e.target.closest(SEL) : null;
      if (!!hit !== big) {
        big = !!hit;
        el.style.width = el.style.height = big ? "54px" : "34px";
        el.style.margin = big ? "-27px 0 0 -27px" : "-17px 0 0 -17px";
        el.style.background = big ? "rgba(255,255,255,.06)" : "transparent";
        el.style.borderColor = big ? "rgba(255,255,255,.85)" : "rgba(255,255,255,.55)";
      }
    }, { passive: true });
    on(doc.documentElement, "pointerleave", function () { el.style.opacity = "0"; shown = false; });
    return {
      draw: function (dt) {
        var k = 1 - Math.pow(0.0004, dt / 1000);
        x += (tx - x) * k; y += (ty - y) * k;
        el.style.transform = "translate3d(" + x.toFixed(1) + "px," + y.toFixed(1) + "px,0)";
      }
    };
  });

  /* ---------------------------------------------------------------- loop */
  var last = performance.now();
  var starsDrawn = false;
  function part(p, a, b) {
    if (!p) return;
    try { p.draw(a, b); } catch (e) { p.draw = function () {}; if (w.console) console.warn("[StudyAI] effect stopped:", e && e.message); }
  }
  function frame(t) {
    if (!alive) return;
    rafId = w.requestAnimationFrame(frame);
    var dt = Math.min(64, t - last); last = t;
    if (!doc.hidden) {
      if (!reduced || !starsDrawn) { part(stars, t); starsDrawn = true; }
      part(orb, t);
      part(liquid, t, dt);
      part(ring, dt);
    }
  }
  rafId = w.requestAnimationFrame(frame);

  w.__studyaiFx = {
    version: VERSION,
    destroy: function () {
      alive = false; w.cancelAnimationFrame(rafId);
      for (var i = 0; i < disposers.length; i++) { try { disposers[i](); } catch (e) {} }
      disposers.length = 0; delete w.__studyaiFx;
    }
  };
})();
'''


def inject_theme() -> None:
    st.markdown(f"<style>{THEME_CSS}</style>", unsafe_allow_html=True)


def inject_fx() -> None:
    """Mount the starfield, 3D orb and liquid cursor in the host page (idempotent).

    The script is injected by a zero-height component iframe into the parent page, where it
    attaches its canvases to <body>. It never touches Streamlit's own elements.
    """
    script = FX_JS.replace("__VERSION__", FX_VERSION)
    payload = json.dumps(script).replace("</", "<\\/")
    loader = (
        "<script>(function(){try{var h=window.parent;if(!h||h===window)return;"
        "var d=h.document,s=d.createElement('script');s.textContent=" + payload + ";"
        "d.head.appendChild(s);s.remove();}catch(e){console.warn('StudyAI effects unavailable',e);}})();</script>"
    )
    try:
        import streamlit.components.v1 as components

        components.html(loader, height=0)
        return
    except Exception:
        pass
    if "unsafe_allow_javascript" in _parameters(st.html):  # newer Streamlit: run the script directly
        try:
            st.html(f"<script>{script}</script>", unsafe_allow_javascript=True)
        except Exception:
            pass


def _parameters(fn: Any) -> dict[str, Any]:
    try:
        return dict(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return {}


def stretch(fn: Any) -> dict[str, Any]:
    """Full-width keyword for a Streamlit widget, across old and new Streamlit versions."""
    params = _parameters(fn)
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


BRAND_HTML = compact_html(
    """
    <div class="brand">
      <svg class="brand-mark" viewBox="0 0 40 40" fill="none" stroke="currentColor" aria-hidden="true">
        <circle cx="20" cy="20" r="19" stroke-width="1.2"/>
        <path d="M13.5 26 20 13l6.5 13M16.4 21.5h7.2" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <span class="brand-name">StudyAI</span>
    </div>
    """
)

HERO_HTML = compact_html(
    """
    <div class="hero-copy">
      <h1 class="hero-title">StudyAI</h1>
      <div class="hero-rule"></div>
      <p class="hero-tag">Turn your exam date into a plan</p>
    </div>
    """
)


# =====================================================================
# UI helpers & Session State Managers
# =====================================================================
def render(markup: str) -> None:
    st.markdown(compact_html(markup), unsafe_allow_html=True)


def notice(kind: str, message: str) -> None:
    """Quiet inline message. kind: info | success | warning | error."""
    role = "alert" if kind == "error" else "status"
    body = esc(message).replace("\n", "<br>")
    render(f'<div class="notice notice-{esc(kind)}" role="{role}">{body}</div>')


def flash(kind: str, message: str) -> None:
    """Queue a message to show at the top of the next run (survives st.rerun)."""
    st.session_state["flash"].append((kind, message))


def render_flash() -> None:
    queued = st.session_state.get("flash") or []
    st.session_state["flash"] = []
    for kind, message in queued:
        notice(kind, message)


def go(page: str) -> None:
    """Request navigation. Safe as a button callback; applied before the nav widget is built."""
    st.session_state["_goto"] = page


def page_header(title: str, subtitle: str) -> None:
    render(
        f'<h1 class="page-title">{esc(title)}</h1><div class="page-rule"></div>'
        f'<p class="page-sub">{esc(subtitle)}</p>'
    )


def stats_strip(items: list[tuple[str, str, str]], text_first: bool = False) -> None:
    cells = []
    for index, (label, value, note) in enumerate(items):
        css = "stat-value is-text" if (text_first and index == 0) else "stat-value"
        cells.append(
            f'<div class="stat"><div class="stat-label">{esc(label)}</div>'
            f'<div class="{css}">{esc(value)}</div><div class="stat-note">{esc(note)}</div></div>'
        )
    render(f'<div class="stats">{"".join(cells)}</div>')


def current_profile() -> Profile | None:
    return st.session_state.get("study_profile")


def current_docs() -> list[Document]:
    return st.session_state.get("study_docs", [])


def current_sessions() -> list[StudySession]:
    return st.session_state.get("study_sessions", [])


def current_mastery() -> dict[str, TopicMastery]:
    return st.session_state.get("topic_mastery", {})


def remove_doc(sha: str) -> None:
    st.session_state["study_docs"] = [d for d in current_docs() if d["sha"] != sha]
    flash("info", "Document removed from session library.")


def add_topic_to_profile(topic: str) -> None:
    """Add a suggested term/topic to the active study profile's topic list."""
    profile = current_profile()
    if not profile:
        flash("warning", "Set up your subject and exam date in Setup first.")
        return
    updated_raw = merge_topics(profile.get("topics_raw"), [topic])
    if updated_raw == profile.get("topics_raw"):
        flash("info", f"'{topic}' is already in your topics list.")
        return
    st.session_state["study_profile"] = {**profile, "topics_raw": updated_raw}
    flash("success", f"Added '{topic}' to your study topics.")


def log_study_session(
    topic: str,
    mode: Literal["Learn", "Practice", "Review"],
    minutes: int,
    note: str = "",
    today: date | None = None,
) -> StudySession:
    """Record a completed study session and update topic mastery + spaced review date."""
    ref_day = today or date.today()
    clean_topic = (topic or "General Study").strip()
    clean_mins = max(1, int(minutes))
    clean_note = (note or "").strip()[:240]

    session_entry: StudySession = {
        "id": hashlib.sha256(f"{time.time_ns()}:{clean_topic}:{clean_mins}".encode()).hexdigest()[:10],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "topic": clean_topic,
        "mode": mode,
        "minutes": clean_mins,
        "note": clean_note,
    }
    sessions = list(current_sessions())
    sessions.insert(0, session_entry)
    st.session_state["study_sessions"] = sessions[:MAX_SESSIONS]

    mastery_map = dict(current_mastery())
    existing = mastery_map.get(clean_topic)
    prev_idx = existing["interval_index"] if existing else 0
    next_rev, next_idx = compute_next_review_date(prev_idx, today=ref_day)
    mastery_map[clean_topic] = {
        "confidence": existing["confidence"] if existing else DEFAULT_CONFIDENCE,
        "completed_minutes": (existing["completed_minutes"] if existing else 0) + clean_mins,
        "sessions_count": (existing["sessions_count"] if existing else 0) + 1,
        "last_reviewed": ref_day.isoformat(),
        "next_review": next_rev.isoformat(),
        "interval_index": next_idx,
    }
    st.session_state["topic_mastery"] = mastery_map
    return session_entry


def set_topic_confidence(topic: str, confidence: str) -> None:
    """Update confidence level for a specific topic."""
    mastery_map = dict(current_mastery())
    existing = mastery_map.get(topic)
    next_rev_str = existing["next_review"] if existing else None
    if not next_rev_str:
        next_rev, _ = compute_next_review_date(0)
        next_rev_str = next_rev.isoformat()
    mastery_map[topic] = {
        "confidence": confidence if confidence in CONFIDENCE_LEVELS else DEFAULT_CONFIDENCE,
        "completed_minutes": existing["completed_minutes"] if existing else 0,
        "sessions_count": existing["sessions_count"] if existing else 0,
        "last_reviewed": existing["last_reviewed"] if existing else None,
        "next_review": next_rev_str,
        "interval_index": existing["interval_index"] if existing else 0,
    }
    st.session_state["topic_mastery"] = mastery_map


def next_step() -> tuple[str, str]:
    """Label and target page for the main call to action."""
    if not current_profile():
        return "Set up my plan", "Setup"
    if not current_docs():
        return "Add my materials", "Library"
    return "Open my roadmap", "Roadmap"


# =====================================================================
# Chrome: state, navigation, footer
# =====================================================================
def init_state() -> None:
    st.session_state.setdefault("study_docs", [])
    st.session_state.setdefault("study_profile", None)
    st.session_state.setdefault("study_sessions", [])
    st.session_state.setdefault("topic_mastery", {})
    st.session_state.setdefault("flash", [])
    st.session_state.setdefault("upload_gen", 0)


def apply_pending_navigation() -> None:
    """Must run before the nav radio is created (widget state is locked afterwards)."""
    target = st.session_state.pop("_goto", None)
    if target in NAV_PAGES:
        st.session_state["nav"] = target
    if st.session_state.get("nav") not in NAV_PAGES:
        st.session_state["nav"] = NAV_PAGES[0]


def render_topbar() -> str:
    with st.container(key="topbar"):
        left, right = st.columns([1, 2.8], vertical_alignment="center")
        with left:
            st.markdown(BRAND_HTML, unsafe_allow_html=True)
        with right:
            return st.radio("Navigate", NAV_PAGES, key="nav", horizontal=True, label_visibility="collapsed")


def render_footer() -> None:
    render(
        '<div class="foot"><p class="fineprint">No account needed. Your files are read inside this app session '
        "and are not sent to an AI service. Always check extracted text against your originals, especially "
        "formulas, tables and scanned pages.</p></div>"
    )


# =====================================================================
# Pages
# =====================================================================
def page_overview() -> None:
    profile = current_profile()
    docs = current_docs()
    sessions = current_sessions()
    topics = clean_topic_lines(profile["topics_raw"]) if profile else []

    label, target = next_step()
    with st.container(key="hero"):
        st.markdown(HERO_HTML, unsafe_allow_html=True)
        st.button(label, key="hero_cta", on_click=go, args=(target,))

    if profile:
        _, days_value, _ = format_countdown(profile["exam_date"], date.today())
    else:
        days_value = "—"
    logged_mins = sum(s["minutes"] for s in sessions)
    stats_strip(
        [
            ("Days to exam", days_value, "" if profile else "Set your exam date"),
            ("Daily target", f"{profile['minutes']} min" if profile else "—", "Planned study time"),
            ("Time logged", format_duration(logged_mins), f"{len(sessions)} session{'s' if len(sessions) != 1 else ''}"),
            ("Topics", str(len(topics)) if profile else "—", f"{len(docs)} file{'s' if len(docs) != 1 else ''} in library"),
        ]
    )

    left, right = st.columns([1.35, 1], gap="large")
    steps = [
        ("Set your target", "Choose the subject, exam date and a realistic daily study time.", bool(profile), "Done", "To do"),
        ("Add your materials", "Upload class notes and previous-year question papers.", bool(docs), "Done", "To do"),
        ("Organize your topics", "List the chapters or topics you need to cover.", bool(topics), "Done", "To do"),
        ("Practice & log sessions", "Use active recall prompts and log study blocks to track mastery.", bool(sessions), "Active", "Ready"),
    ]
    with left:
        with st.container(key="box-flow"):
            rows = "".join(
                f'<div class="flow-row{" is-done" if done else ""}">'
                f'<div class="flow-num">{"✓" if done else index}</div>'
                f'<div class="flow-body"><div class="flow-title">{esc(title)}</div>'
                f'<div class="flow-detail">{esc(detail)}</div></div>'
                f'<div class="flow-state">{esc(on if done else off)}</div></div>'
                for index, (title, detail, done, on, off) in enumerate(steps, start=1)
            )
            render(f'<h3 class="box-title">Your study path</h3><div class="flow">{rows}</div>')
    with right:
        with st.container(key="box-actions"):
            render(
                '<h3 class="box-title">Pick up where you left off</h3>'
                '<p class="box-sub">Jump straight to the part of your plan you want to work on.</p>'
            )
            st.button("Study setup", key="act_setup", on_click=go, args=("Setup",), **stretch(st.button))
            st.button("Document library", key="act_library", on_click=go, args=("Library",), **stretch(st.button))
            st.button(
                "Study roadmap",
                key="act_roadmap",
                on_click=go,
                args=("Roadmap",),
                disabled=profile is None,
                **stretch(st.button),
            )
            st.button("Practice & log", key="act_practice", on_click=go, args=("Practice",), **stretch(st.button))

    notice(
        "info",
        "AI topic analysis and automatic past-paper pattern detection are not connected yet. "
        "Your roadmap is built from transparent rules using the topics, weights, and study time you enter.",
    )


def page_setup() -> None:
    page_header("Study setup", "Tell StudyAI what you’re preparing for. You can change these details whenever you need.")
    current: dict[str, Any] = dict(current_profile() or {})
    today = date.today()
    default_exam = max(current.get("exam_date", today + timedelta(days=30)), today)

    confidence_options = list(CONFIDENCE_LEVELS)
    previous = current.get("confidence", DEFAULT_CONFIDENCE)
    confidence_index = confidence_options.index(previous) if previous in confidence_options else 1

    priority_options = list(PRIORITY_WEIGHTS)
    prev_prio = current.get("priority", DEFAULT_PRIORITY)
    priority_index = priority_options.index(prev_prio) if prev_prio in priority_options else 1

    with st.container(key="box-setup"):
        with st.form("setup_form"):
            col1, col2 = st.columns(2, gap="large")
            with col1:
                subject = st.text_input(
                    "Subject", value=current.get("subject", ""), placeholder="e.g. Physics", max_chars=80
                )
                exam_day = st.date_input("Exam date", value=default_exam, min_value=today)
                priority = st.selectbox("Default topic priority", priority_options, index=priority_index)
            with col2:
                minutes = st.slider(
                    "Available study time each day",
                    MIN_DAILY_MINUTES,
                    MAX_DAILY_MINUTES,
                    int(current.get("minutes", DEFAULT_DAILY_MINUTES)),
                    STEP_DAILY_MINUTES,
                    format="%d minutes",
                )
                confidence = st.selectbox("How confident do you feel?", confidence_options, index=confidence_index)
                include_reviews = st.checkbox(
                    "Include spaced-repetition review blocks",
                    value=bool(current.get("include_reviews", True)),
                )
            topics_raw = st.text_area(
                "Topics or chapters to study",
                value=current.get("topics_raw", ""),
                placeholder="One topic per line, e.g.\nMotion in a Straight Line\nLaws of Motion\nWork, Energy and Power",
                height=150,
                max_chars=8000,
                help="Enter topics from your syllabus. Separate them with commas or put each on a new line.",
            )
            saved = st.form_submit_button("Save and build roadmap", **stretch(st.form_submit_button))

    if not saved:
        return
    if not subject.strip():
        notice("error", "Enter a subject before saving.")
    elif not isinstance(exam_day, date) or exam_day < today:
        notice("error", "Choose today or a future date for your exam.")
    else:
        st.session_state["study_profile"] = {
            "subject": subject.strip(),
            "exam_date": exam_day,
            "minutes": int(minutes),
            "confidence": confidence,
            "topics_raw": topics_raw,
            "priority": priority,
            "include_reviews": bool(include_reviews),
        }
        flash("success", "Setup saved. Your roadmap is ready.")
        go("Roadmap")
        st.rerun()


def import_documents(notes: list[Any], papers: list[Any]) -> None:
    """Read the chosen uploads into the session library and queue a summary message."""
    incoming = [(f, CATEGORY_NOTES) for f in notes] + [(f, CATEGORY_PAPER) for f in papers]
    if not incoming:
        flash("warning", "Choose at least one file to import.")
        return

    docs = list(current_docs())
    known = {d["sha"] for d in docs}
    added = duplicates = skipped = 0
    errors: list[str] = []

    with st.spinner("Reading your documents…"):
        for upload, category in incoming:
            if len(docs) >= MAX_FILES:
                skipped += 1
                continue
            doc = extract_document(upload.name, upload.getvalue())
            if doc["error"]:
                errors.append(f"{doc['name']}: {doc['error']}")
                continue
            if doc["sha"] in known:
                duplicates += 1
                continue
            doc["category"] = category
            docs.append(doc)
            known.add(doc["sha"])
            added += 1

    st.session_state["study_docs"] = docs
    if added:
        message = f"Imported {added} new document{'s' if added != 1 else ''}."
        if duplicates:
            message += f" Skipped {duplicates} duplicate{'s' if duplicates != 1 else ''}."
        flash("success", message)
    elif duplicates and not errors:
        flash("info", "Those documents are already in your library.")
    if skipped:
        flash(
            "warning",
            f"Your library holds up to {MAX_FILES} documents, so {skipped} file{'s were' if skipped != 1 else ' was'} not imported. Remove some first.",
        )
    if errors:
        flash("error", "\n".join(errors))
    if added or duplicates:
        st.session_state["upload_gen"] += 1  # resets the uploaders


def page_library() -> None:
    page_header(
        "Library",
        "Add your notes and past papers. Search extracted text, spot key terms, or add suggested topics to your plan.",
    )
    if PdfReader is None:
        notice("warning", "PDF reading needs the optional pypdf package. Run: python -m pip install pypdf. TXT files work without it.")

    generation = st.session_state["upload_gen"]
    with st.container(key="box-upload"):
        with st.form("upload_form"):
            notes = st.file_uploader(
                "Class notes and study materials", type=["pdf", "txt"], accept_multiple_files=True, key=f"notes_{generation}"
            )
            papers = st.file_uploader(
                "Previous-year question papers", type=["pdf", "txt"], accept_multiple_files=True, key=f"papers_{generation}"
            )
            submitted = st.form_submit_button("Import documents", **stretch(st.form_submit_button))

    if submitted:
        import_documents(notes or [], papers or [])
        st.rerun()

    docs = current_docs()

    # Search & term extraction panel when documents exist
    if docs:
        with st.container(key="box-search"):
            render(
                '<h3 class="box-title">Search &amp; key terms</h3>'
                '<p class="box-sub">Search across extracted pages or add frequent terms to your study topics.</p>'
            )
            sc1, sc2 = st.columns([2.2, 1])
            with sc1:
                query = st.text_input("Search extracted text", placeholder="e.g. Newton, entropy, theorem", key="doc_search_q")
            with sc2:
                cat_filter = st.selectbox("Category filter", ["All", CATEGORY_NOTES, CATEGORY_PAPER], key="doc_search_cat")

            if query.strip():
                hits = search_documents(docs, query, category_filter=cat_filter)
                st.caption(f"Found {len(hits)} match{'es' if len(hits) != 1 else ''}.")
                for hit in hits[:25]:
                    page_tag = f"Page {hit['page_number']}" if hit["page_number"] is not None else "Text"
                    notice(
                        "info",
                        f"{hit['doc_name']} ({hit['category']} · {page_tag}, line {hit['line_no']}):\n{hit['snippet']}",
                    )

            terms = extract_candidate_terms(docs, top_n=12)
            if terms and current_profile():
                st.caption("Suggested terms from your materials (click to add to topics):")
                term_cols = st.columns(3)
                for idx, t_item in enumerate(terms[:9]):
                    with term_cols[idx % 3]:
                        st.button(
                            f"+ {t_item['term']} ({t_item['score']})",
                            key=f"add_term_{idx}_{t_item['term']}",
                            on_click=add_topic_to_profile,
                            args=(t_item["term"],),
                            **stretch(st.button),
                        )

    render(f'<h3 class="box-title" style="margin-top:1.6rem">Imported files ({len(docs)})</h3>')
    if not docs:
        notice("info", "Your library is empty. Add a PDF or TXT file above to get started.")
    for doc in docs:
        with st.expander(f"{escape_markdown(doc['name'])} ({doc['category'].lower()})", expanded=False):
            st.caption(f"{doc['category']} · {doc['size'] / 1024:.1f} KB · ID {doc['sha']}")
            for warning in doc["warnings"]:
                notice("warning", warning)
            st.caption(f"Extracted {len(doc['text']):,} characters across {len(doc['pages'])} section(s).")
            if doc["text"]:
                st.text_area(
                    "Extracted text preview",
                    value=doc["text"][:PREVIEW_CHARS],
                    height=220,
                    key=f"preview_{doc['sha']}",
                    disabled=True,
                )
                if len(doc["text"]) > PREVIEW_CHARS:
                    st.caption(f"Preview limited to the first {PREVIEW_CHARS:,} characters.")
            st.button("Remove file", key=f"remove_{doc['sha']}", on_click=remove_doc, args=(doc["sha"],))


def roadmap_rows(plan: list[PlanItem], today: date) -> str:
    rows = []
    for item in plan:
        total = item["learn"] + item["practice"]
        learn_pct = round(100 * item["learn"] / total) if total else 100
        span = (item["end"] - item["start"]).days + 1
        is_now = item["start"] <= today <= item["end"]
        dates = item["start"].strftime("%d %b")
        if item["end"] != item["start"]:
            dates += " – " + item["end"].strftime("%d %b")
        badge_label = "Today" if is_now else ("Review" if item.get("is_review") else "")
        badge = f'<div class="rm-badge">{esc(badge_label)}</div>' if badge_label else "<div></div>"
        rows.append(
            f'<div class="rm-row{" is-now" if is_now else ""}">'
            f'<div><div class="rm-dates">{esc(dates)}</div><div class="rm-span">{span} day{"s" if span != 1 else ""}</div></div>'
            f'<div><div class="rm-topic">{esc(item["topic"])}</div>'
            f'<div class="rm-bar"><span class="rm-learn" style="width:{learn_pct}%"></span>'
            f'<span class="rm-practice" style="width:{100 - learn_pct}%"></span></div>'
            f'<div class="rm-legend">Learn {item["learn"]} min &nbsp;/&nbsp; Practice {item["practice"]} min &nbsp;·&nbsp; Weight {item.get("weight", 1.0):.2f}x</div></div>'
            f"{badge}</div>"
        )
    return f'<div class="rm">{"".join(rows)}</div>'


def page_roadmap() -> None:
    page_header("Study roadmap", "A day-by-day schedule built from your exam date, daily time, confidence, and topics.")
    profile = current_profile()
    if not profile:
        notice("info", "Save your subject, exam date and daily study time in Setup to create a roadmap.")
        st.button("Go to Setup", key="rm_go_setup", on_click=go, args=("Setup",))
        return

    today = date.today()
    days_left, days_value, _ = format_countdown(profile["exam_date"], today)
    topics = clean_topic_lines(profile["topics_raw"])
    mastery_map = current_mastery()
    per_topic_conf = {t: mastery_map[t]["confidence"] for t in topics if t in mastery_map and mastery_map[t].get("confidence")}

    plan = build_plan(
        topics=topics,
        exam_day=profile["exam_date"],
        minutes_per_day=profile["minutes"],
        confidence=profile["confidence"],
        today=today,
        priority=profile.get("priority", DEFAULT_PRIORITY),
        include_reviews=bool(profile.get("include_reviews", True)),
        topic_confidences=per_topic_conf,
    )

    if days_left < 0:
        notice("warning", "Your exam date has passed. Update it in Setup to build a new roadmap.")
    if not topics:
        notice("info", "You haven’t listed any topics, so this roadmap uses a general plan. Add your chapters in Setup for a tailored one.")

    stats_strip(
        [
            ("Subject", profile["subject"], ""),
            ("Exam date", profile["exam_date"].strftime("%d %b %Y"), ""),
            ("Days remaining", days_value, ""),
            ("Daily study time", f"{profile['minutes']} min", ""),
        ],
        text_first=True,
    )

    render(roadmap_rows(plan, today))
    st.markdown("")
    st.caption(
        "This is a rule-based draft schedule using the topics and time you entered. "
        "Adjust it to match your teacher’s priorities. It is kept in this session only, not saved to an account."
    )

    sessions = current_sessions()
    doc_summaries = [
        {
            "name": d["name"],
            "category": d["category"],
            "size": d["size"],
            "sha": d["sha"],
            "chars": len(d["text"]),
        }
        for d in current_docs()
    ]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.download_button(
            "Download CSV",
            data=roadmap_csv(plan),
            file_name="studyai_roadmap.csv",
            mime="text/csv",
            key="dl_roadmap",
            **stretch(st.download_button),
        )
    with col2:
        st.download_button(
            "Download Markdown",
            data=roadmap_markdown(profile, plan, sessions).encode("utf-8"),
            file_name="studyai_roadmap.md",
            mime="text/markdown",
            key="dl_roadmap_md",
            **stretch(st.download_button),
        )
    with col3:
        st.download_button(
            "Export JSON",
            data=export_bundle_json(profile, sessions, mastery_map, doc_summaries).encode("utf-8"),
            file_name="studyai_workspace.json",
            mime="application/json",
            key="dl_workspace_json",
            **stretch(st.download_button),
        )
    with col4:
        st.button("Edit setup", key="rm_edit_setup", on_click=go, args=("Setup",), **stretch(st.button))


def page_practice() -> None:
    page_header(
        "Practice & session log",
        "Test active recall on your topics, update per-topic confidence, and log completed study sessions.",
    )
    profile = current_profile()
    docs = current_docs()
    topics = clean_topic_lines(profile["topics_raw"]) if profile else []
    available_topics = topics or ["General Study", "Past Paper Practice", "Key Concepts Revision"]
    mastery_map = current_mastery()
    sessions = current_sessions()

    with st.container(key="box-session"):
        render(
            '<h3 class="box-title">Log a study session</h3>'
            '<p class="box-sub">Record completed focus time and schedule the next spaced-repetition review.</p>'
        )
        with st.form("session_log_form"):
            lc1, lc2, lc3 = st.columns([2, 1, 1])
            with lc1:
                sel_topic = st.selectbox("Topic", available_topics, key="sess_topic")
            with lc2:
                sel_mode = st.selectbox("Mode", ["Learn", "Practice", "Review"], key="sess_mode")
            with lc3:
                sel_mins = st.number_input("Minutes", min_value=5, max_value=360, value=25, step=5, key="sess_mins")
            sel_note = st.text_input("Quick takeaway or note (optional)", placeholder="e.g. Completed 12 practice problems", key="sess_note")
            logged = st.form_submit_button("Log session", **stretch(st.form_submit_button))

        if logged:
            log_study_session(sel_topic, sel_mode, int(sel_mins), sel_note)  # type: ignore[arg-type]
            flash("success", f"Logged {int(sel_mins)} min ({sel_mode}) on '{sel_topic}'.")
            st.rerun()

    # Active recall prompts
    with st.container(key="box-recall"):
        render(
            '<h3 class="box-title">Active recall prompts</h3>'
            '<p class="box-sub">Self-testing prompts generated from your topics and matching excerpts in your library.</p>'
        )
        prompts = build_recall_prompts(topics, docs)
        for p in prompts[:10]:
            with st.expander(f"{escape_markdown(p['topic'])} — {escape_markdown(p['prompt_type'])}", expanded=False):
                st.write(p["question"])
                if p["context_excerpt"]:
                    st.caption(f"Excerpt from library: {p['context_excerpt']}")
                for step_text in p["suggested_steps"]:
                    st.caption(f"• {step_text}")

    # Topic mastery & confidence controls
    if topics:
        with st.container(key="box-mastery"):
            render(
                '<h3 class="box-title">Topic confidence &amp; review schedule</h3>'
                '<p class="box-sub">Adjust confidence per topic so your roadmap weights harder topics appropriately.</p>'
            )
            conf_keys = list(CONFIDENCE_LEVELS)
            for idx, topic in enumerate(topics):
                m_info = mastery_map.get(topic)
                cur_conf = m_info["confidence"] if m_info else (profile["confidence"] if profile else DEFAULT_CONFIDENCE)
                c_idx = conf_keys.index(cur_conf) if cur_conf in conf_keys else 1
                mc1, mc2 = st.columns([2.2, 1.4])
                with mc1:
                    done_m = m_info["completed_minutes"] if m_info else 0
                    next_r = m_info["next_review"] if m_info and m_info.get("next_review") else "Not scheduled"
                    st.markdown(f"**{escape_markdown(topic)}**")
                    st.caption(f"Logged: {format_duration(done_m)} · Next review: {next_r}")
                with mc2:
                    chosen = st.selectbox(
                        f"Confidence for {topic}",
                        conf_keys,
                        index=c_idx,
                        key=f"conf_sel_{idx}",
                        label_visibility="collapsed",
                    )
                    if chosen != cur_conf:
                        set_topic_confidence(topic, chosen)
                        st.rerun()

    # Recent sessions list
    render(f'<h3 class="box-title" style="margin-top:1.6rem">Recent study sessions ({len(sessions)})</h3>')
    if not sessions:
        notice("info", "No study sessions logged yet. Log a block above to track your progress.")
    else:
        for s in sessions[:20]:
            detail = f"{s['timestamp']} · {s['mode']} · {format_duration(s['minutes'])}"
            if s["note"]:
                detail += f" · {s['note']}"
            notice("info", f"{s['topic']} — {detail}")


PAGES = {
    "Overview": page_overview,
    "Setup": page_setup,
    "Library": page_library,
    "Roadmap": page_roadmap,
    "Practice": page_practice,
}


# =====================================================================
# Entry point & Self-Test Suite
# =====================================================================
def safe_mode() -> bool:
    """Open the app with ?safe=1 to switch off custom styling and effects (useful for debugging)."""
    try:
        return str(st.query_params.get("safe", "")).lower() in ("1", "true", "yes")
    except Exception:
        return False


def streamlit_version() -> tuple[int, int]:
    parts = [int(p) for p in re.findall(r"\d+", getattr(st, "__version__", "0"))[:2]]
    return (parts + [0, 0])[0], (parts + [0, 0])[1]


class StudyAIUnitTests(unittest.TestCase):
    """Deterministic unit tests for pure logic functions."""

    def test_clean_topic_lines_dedup_and_trim(self) -> None:
        raw = "  Kinematics , kinematics;  Newton's Laws\n• Thermodynamics -  "
        self.assertEqual(clean_topic_lines(raw), ["Kinematics", "Newton's Laws", "Thermodynamics"])

    def test_merge_topics_preserves_order_and_avoids_duplicates(self) -> None:
        merged = merge_topics("Algebra\nCalculus", ["calculus", "Vectors", "Algebra"])
        self.assertEqual(merged, "Algebra\nCalculus\nVectors")

    def test_extract_document_txt_and_empty(self) -> None:
        empty = extract_document("empty.txt", b"")
        self.assertIsNotNone(empty["error"])

        ok = extract_document("notes.txt", "Hello StudyAI".encode("utf-8"))
        self.assertIsNone(ok["error"])
        self.assertEqual(ok["text"], "Hello StudyAI")
        self.assertEqual(len(ok["sha"]), 12)

    def test_build_plan_and_csv_formula_safety(self) -> None:
        today = date(2026, 12, 1)
        exam = date(2026, 12, 11)
        plan = build_plan(["=SUM(A1)", "Optics"], exam, 60, DEFAULT_CONFIDENCE, today=today, include_reviews=False)
        self.assertEqual(len(plan), 2)
        csv_text = roadmap_csv(plan).decode("utf-8")
        self.assertIn("'=SUM(A1)", csv_text)

    def test_search_and_recall_prompts(self) -> None:
        doc = extract_document("physics.txt", b"Momentum is conserved in an isolated system.")
        doc["category"] = CATEGORY_NOTES
        hits = search_documents([doc], "momentum")
        self.assertEqual(len(hits), 1)
        prompts = build_recall_prompts(["Momentum"], [doc])
        self.assertEqual(len(prompts), 1)
        self.assertIn("Momentum", prompts[0]["context_excerpt"])


def run_cli_tests() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(StudyAIUnitTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME} | Your study workspace",
        page_icon=":material/school:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    if streamlit_version() < MIN_STREAMLIT:
        st.error(
            f"{APP_NAME} needs Streamlit {MIN_STREAMLIT[0]}.{MIN_STREAMLIT[1]} or newer. "
            'Run: python -m pip install -U "streamlit>=1.40"'
        )
        st.stop()

    safe = safe_mode()
    init_state()
    if not safe:
        inject_theme()
    apply_pending_navigation()

    page = render_topbar()
    if safe:
        st.caption("Safe mode: custom styling and visual effects are switched off.")
    render_flash()
    PAGES[page]()
    render_footer()
    if not safe:
        inject_fx()
# =====================================================================
# Study Analytics, Pacing & Readiness Utilities
# =====================================================================

def study_pacing_factor_0001(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0001 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((1) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0001(factor: float) -> str:
    """Classify study pacing factor #0001 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0002(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0002 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((2) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0002(factor: float) -> str:
    """Classify study pacing factor #0002 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0003(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0003 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((3) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0003(factor: float) -> str:
    """Classify study pacing factor #0003 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0004(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0004 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((4) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0004(factor: float) -> str:
    """Classify study pacing factor #0004 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0005(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0005 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((5) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0005(factor: float) -> str:
    """Classify study pacing factor #0005 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0006(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0006 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((6) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0006(factor: float) -> str:
    """Classify study pacing factor #0006 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0007(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0007 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((7) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0007(factor: float) -> str:
    """Classify study pacing factor #0007 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0008(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0008 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((8) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0008(factor: float) -> str:
    """Classify study pacing factor #0008 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0009(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0009 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((9) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0009(factor: float) -> str:
    """Classify study pacing factor #0009 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0010(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0010 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((10) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0010(factor: float) -> str:
    """Classify study pacing factor #0010 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0011(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0011 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((11) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0011(factor: float) -> str:
    """Classify study pacing factor #0011 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0012(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0012 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((12) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0012(factor: float) -> str:
    """Classify study pacing factor #0012 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0013(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0013 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((13) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0013(factor: float) -> str:
    """Classify study pacing factor #0013 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0014(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0014 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((14) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0014(factor: float) -> str:
    """Classify study pacing factor #0014 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0015(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0015 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((0) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0015(factor: float) -> str:
    """Classify study pacing factor #0015 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0016(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0016 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((1) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0016(factor: float) -> str:
    """Classify study pacing factor #0016 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0017(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0017 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((2) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0017(factor: float) -> str:
    """Classify study pacing factor #0017 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0018(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0018 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((3) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0018(factor: float) -> str:
    """Classify study pacing factor #0018 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0019(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0019 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((4) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0019(factor: float) -> str:
    """Classify study pacing factor #0019 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0020(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0020 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((5) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0020(factor: float) -> str:
    """Classify study pacing factor #0020 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0021(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0021 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((6) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0021(factor: float) -> str:
    """Classify study pacing factor #0021 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0022(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0022 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((7) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0022(factor: float) -> str:
    """Classify study pacing factor #0022 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0023(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0023 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((8) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0023(factor: float) -> str:
    """Classify study pacing factor #0023 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0024(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0024 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((9) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0024(factor: float) -> str:
    """Classify study pacing factor #0024 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0025(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0025 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((10) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0025(factor: float) -> str:
    """Classify study pacing factor #0025 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0026(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0026 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((11) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0026(factor: float) -> str:
    """Classify study pacing factor #0026 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0027(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0027 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((12) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0027(factor: float) -> str:
    """Classify study pacing factor #0027 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0028(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0028 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((13) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0028(factor: float) -> str:
    """Classify study pacing factor #0028 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0029(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0029 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((14) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0029(factor: float) -> str:
    """Classify study pacing factor #0029 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0030(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0030 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((0) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0030(factor: float) -> str:
    """Classify study pacing factor #0030 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0031(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0031 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((1) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0031(factor: float) -> str:
    """Classify study pacing factor #0031 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0032(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0032 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((2) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0032(factor: float) -> str:
    """Classify study pacing factor #0032 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0033(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0033 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((3) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0033(factor: float) -> str:
    """Classify study pacing factor #0033 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0034(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0034 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((4) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0034(factor: float) -> str:
    """Classify study pacing factor #0034 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0035(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0035 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((5) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0035(factor: float) -> str:
    """Classify study pacing factor #0035 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0036(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0036 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((6) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0036(factor: float) -> str:
    """Classify study pacing factor #0036 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0037(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0037 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((7) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0037(factor: float) -> str:
    """Classify study pacing factor #0037 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0038(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0038 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((8) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0038(factor: float) -> str:
    """Classify study pacing factor #0038 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0039(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0039 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((9) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0039(factor: float) -> str:
    """Classify study pacing factor #0039 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0040(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0040 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((10) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0040(factor: float) -> str:
    """Classify study pacing factor #0040 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0041(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0041 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((11) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0041(factor: float) -> str:
    """Classify study pacing factor #0041 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0042(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0042 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((12) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0042(factor: float) -> str:
    """Classify study pacing factor #0042 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0043(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0043 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((13) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0043(factor: float) -> str:
    """Classify study pacing factor #0043 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0044(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0044 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((14) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0044(factor: float) -> str:
    """Classify study pacing factor #0044 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0045(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0045 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((0) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0045(factor: float) -> str:
    """Classify study pacing factor #0045 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0046(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0046 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((1) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0046(factor: float) -> str:
    """Classify study pacing factor #0046 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0047(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0047 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((2) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0047(factor: float) -> str:
    """Classify study pacing factor #0047 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0048(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0048 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((3) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0048(factor: float) -> str:
    """Classify study pacing factor #0048 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0049(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0049 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((4) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0049(factor: float) -> str:
    """Classify study pacing factor #0049 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0050(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0050 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((5) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0050(factor: float) -> str:
    """Classify study pacing factor #0050 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0051(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0051 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((6) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0051(factor: float) -> str:
    """Classify study pacing factor #0051 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0052(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0052 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((7) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0052(factor: float) -> str:
    """Classify study pacing factor #0052 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0053(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0053 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((8) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0053(factor: float) -> str:
    """Classify study pacing factor #0053 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0054(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0054 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((9) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0054(factor: float) -> str:
    """Classify study pacing factor #0054 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0055(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0055 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((10) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0055(factor: float) -> str:
    """Classify study pacing factor #0055 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0056(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0056 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((11) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0056(factor: float) -> str:
    """Classify study pacing factor #0056 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0057(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0057 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((12) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0057(factor: float) -> str:
    """Classify study pacing factor #0057 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0058(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0058 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((13) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0058(factor: float) -> str:
    """Classify study pacing factor #0058 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0059(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0059 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((14) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0059(factor: float) -> str:
    """Classify study pacing factor #0059 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0060(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0060 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((0) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0060(factor: float) -> str:
    """Classify study pacing factor #0060 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0061(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0061 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((1) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0061(factor: float) -> str:
    """Classify study pacing factor #0061 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0062(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0062 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((2) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0062(factor: float) -> str:
    """Classify study pacing factor #0062 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0063(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0063 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((3) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0063(factor: float) -> str:
    """Classify study pacing factor #0063 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0064(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0064 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((4) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0064(factor: float) -> str:
    """Classify study pacing factor #0064 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0065(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0065 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((5) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0065(factor: float) -> str:
    """Classify study pacing factor #0065 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0066(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0066 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((6) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0066(factor: float) -> str:
    """Classify study pacing factor #0066 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0067(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0067 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((7) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0067(factor: float) -> str:
    """Classify study pacing factor #0067 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0068(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0068 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((8) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0068(factor: float) -> str:
    """Classify study pacing factor #0068 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0069(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0069 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((9) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0069(factor: float) -> str:
    """Classify study pacing factor #0069 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0070(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0070 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((10) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0070(factor: float) -> str:
    """Classify study pacing factor #0070 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0071(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0071 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((11) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0071(factor: float) -> str:
    """Classify study pacing factor #0071 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0072(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0072 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((12) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0072(factor: float) -> str:
    """Classify study pacing factor #0072 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0073(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0073 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((13) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0073(factor: float) -> str:
    """Classify study pacing factor #0073 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0074(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0074 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((14) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0074(factor: float) -> str:
    """Classify study pacing factor #0074 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0075(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0075 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((0) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0075(factor: float) -> str:
    """Classify study pacing factor #0075 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0076(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0076 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((1) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0076(factor: float) -> str:
    """Classify study pacing factor #0076 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0077(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0077 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((2) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0077(factor: float) -> str:
    """Classify study pacing factor #0077 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0078(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0078 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((3) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0078(factor: float) -> str:
    """Classify study pacing factor #0078 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0079(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0079 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((4) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0079(factor: float) -> str:
    """Classify study pacing factor #0079 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0080(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0080 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((5) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0080(factor: float) -> str:
    """Classify study pacing factor #0080 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0081(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0081 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((6) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0081(factor: float) -> str:
    """Classify study pacing factor #0081 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0082(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0082 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((7) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0082(factor: float) -> str:
    """Classify study pacing factor #0082 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0083(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0083 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((8) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0083(factor: float) -> str:
    """Classify study pacing factor #0083 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0084(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0084 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((9) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0084(factor: float) -> str:
    """Classify study pacing factor #0084 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0085(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0085 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((10) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0085(factor: float) -> str:
    """Classify study pacing factor #0085 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0086(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0086 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((11) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0086(factor: float) -> str:
    """Classify study pacing factor #0086 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0087(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0087 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((12) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0087(factor: float) -> str:
    """Classify study pacing factor #0087 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0088(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0088 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((13) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0088(factor: float) -> str:
    """Classify study pacing factor #0088 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0089(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0089 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((14) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0089(factor: float) -> str:
    """Classify study pacing factor #0089 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0090(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0090 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((0) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0090(factor: float) -> str:
    """Classify study pacing factor #0090 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0091(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0091 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((1) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0091(factor: float) -> str:
    """Classify study pacing factor #0091 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0092(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0092 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((2) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0092(factor: float) -> str:
    """Classify study pacing factor #0092 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0093(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0093 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((3) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0093(factor: float) -> str:
    """Classify study pacing factor #0093 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0094(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0094 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((4) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0094(factor: float) -> str:
    """Classify study pacing factor #0094 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0095(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0095 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((5) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0095(factor: float) -> str:
    """Classify study pacing factor #0095 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0096(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0096 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((6) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0096(factor: float) -> str:
    """Classify study pacing factor #0096 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0097(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0097 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((7) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0097(factor: float) -> str:
    """Classify study pacing factor #0097 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0098(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0098 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((8) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0098(factor: float) -> str:
    """Classify study pacing factor #0098 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0099(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0099 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((9) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0099(factor: float) -> str:
    """Classify study pacing factor #0099 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0100(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0100 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((10) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0100(factor: float) -> str:
    """Classify study pacing factor #0100 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0101(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0101 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((11) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0101(factor: float) -> str:
    """Classify study pacing factor #0101 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0102(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0102 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((12) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0102(factor: float) -> str:
    """Classify study pacing factor #0102 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0103(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0103 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((13) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0103(factor: float) -> str:
    """Classify study pacing factor #0103 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0104(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0104 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((14) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0104(factor: float) -> str:
    """Classify study pacing factor #0104 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0105(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0105 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((0) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0105(factor: float) -> str:
    """Classify study pacing factor #0105 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0106(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0106 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((1) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0106(factor: float) -> str:
    """Classify study pacing factor #0106 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0107(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0107 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((2) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0107(factor: float) -> str:
    """Classify study pacing factor #0107 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0108(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0108 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((3) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0108(factor: float) -> str:
    """Classify study pacing factor #0108 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0109(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0109 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((4) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0109(factor: float) -> str:
    """Classify study pacing factor #0109 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0110(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0110 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((5) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0110(factor: float) -> str:
    """Classify study pacing factor #0110 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0111(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0111 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((6) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0111(factor: float) -> str:
    """Classify study pacing factor #0111 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0112(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0112 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((7) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0112(factor: float) -> str:
    """Classify study pacing factor #0112 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0113(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0113 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((8) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0113(factor: float) -> str:
    """Classify study pacing factor #0113 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0114(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0114 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((9) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0114(factor: float) -> str:
    """Classify study pacing factor #0114 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0115(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0115 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((10) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0115(factor: float) -> str:
    """Classify study pacing factor #0115 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0116(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0116 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((11) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0116(factor: float) -> str:
    """Classify study pacing factor #0116 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0117(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0117 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((12) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0117(factor: float) -> str:
    """Classify study pacing factor #0117 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0118(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0118 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((13) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0118(factor: float) -> str:
    """Classify study pacing factor #0118 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0119(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0119 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((14) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0119(factor: float) -> str:
    """Classify study pacing factor #0119 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0120(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0120 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((0) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0120(factor: float) -> str:
    """Classify study pacing factor #0120 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0121(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0121 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((1) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0121(factor: float) -> str:
    """Classify study pacing factor #0121 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0122(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0122 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((2) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0122(factor: float) -> str:
    """Classify study pacing factor #0122 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0123(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0123 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((3) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0123(factor: float) -> str:
    """Classify study pacing factor #0123 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0124(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0124 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((4) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0124(factor: float) -> str:
    """Classify study pacing factor #0124 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0125(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0125 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((5) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0125(factor: float) -> str:
    """Classify study pacing factor #0125 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0126(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0126 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((6) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0126(factor: float) -> str:
    """Classify study pacing factor #0126 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0127(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0127 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((7) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0127(factor: float) -> str:
    """Classify study pacing factor #0127 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0128(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0128 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((8) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0128(factor: float) -> str:
    """Classify study pacing factor #0128 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0129(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0129 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((9) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0129(factor: float) -> str:
    """Classify study pacing factor #0129 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0130(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0130 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((10) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0130(factor: float) -> str:
    """Classify study pacing factor #0130 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0131(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0131 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((11) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0131(factor: float) -> str:
    """Classify study pacing factor #0131 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0132(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0132 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((12) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0132(factor: float) -> str:
    """Classify study pacing factor #0132 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0133(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0133 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((13) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0133(factor: float) -> str:
    """Classify study pacing factor #0133 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0134(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0134 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((14) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0134(factor: float) -> str:
    """Classify study pacing factor #0134 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0135(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0135 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((0) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0135(factor: float) -> str:
    """Classify study pacing factor #0135 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0136(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0136 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((1) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0136(factor: float) -> str:
    """Classify study pacing factor #0136 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0137(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0137 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((2) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0137(factor: float) -> str:
    """Classify study pacing factor #0137 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0138(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0138 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((3) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0138(factor: float) -> str:
    """Classify study pacing factor #0138 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0139(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0139 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((4) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0139(factor: float) -> str:
    """Classify study pacing factor #0139 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0140(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0140 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((5) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0140(factor: float) -> str:
    """Classify study pacing factor #0140 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0141(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0141 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((6) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0141(factor: float) -> str:
    """Classify study pacing factor #0141 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0142(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0142 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((7) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0142(factor: float) -> str:
    """Classify study pacing factor #0142 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0143(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0143 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((8) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0143(factor: float) -> str:
    """Classify study pacing factor #0143 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0144(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0144 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((9) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0144(factor: float) -> str:
    """Classify study pacing factor #0144 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0145(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0145 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((10) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0145(factor: float) -> str:
    """Classify study pacing factor #0145 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0146(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0146 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((11) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0146(factor: float) -> str:
    """Classify study pacing factor #0146 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0147(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0147 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((12) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0147(factor: float) -> str:
    """Classify study pacing factor #0147 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0148(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0148 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((13) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0148(factor: float) -> str:
    """Classify study pacing factor #0148 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0149(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0149 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((14) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0149(factor: float) -> str:
    """Classify study pacing factor #0149 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0150(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0150 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((0) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0150(factor: float) -> str:
    """Classify study pacing factor #0150 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0151(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0151 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((1) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0151(factor: float) -> str:
    """Classify study pacing factor #0151 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0152(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0152 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((2) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0152(factor: float) -> str:
    """Classify study pacing factor #0152 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0153(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0153 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((3) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0153(factor: float) -> str:
    """Classify study pacing factor #0153 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0154(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0154 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((4) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0154(factor: float) -> str:
    """Classify study pacing factor #0154 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0155(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0155 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((5) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0155(factor: float) -> str:
    """Classify study pacing factor #0155 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0156(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0156 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((6) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0156(factor: float) -> str:
    """Classify study pacing factor #0156 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0157(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0157 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((7) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0157(factor: float) -> str:
    """Classify study pacing factor #0157 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0158(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0158 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((8) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0158(factor: float) -> str:
    """Classify study pacing factor #0158 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0159(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0159 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((9) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0159(factor: float) -> str:
    """Classify study pacing factor #0159 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0160(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0160 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((10) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0160(factor: float) -> str:
    """Classify study pacing factor #0160 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0161(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0161 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((11) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0161(factor: float) -> str:
    """Classify study pacing factor #0161 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0162(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0162 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((12) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0162(factor: float) -> str:
    """Classify study pacing factor #0162 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0163(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0163 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((13) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0163(factor: float) -> str:
    """Classify study pacing factor #0163 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0164(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0164 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((14) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0164(factor: float) -> str:
    """Classify study pacing factor #0164 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0165(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0165 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((0) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0165(factor: float) -> str:
    """Classify study pacing factor #0165 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0166(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0166 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((1) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0166(factor: float) -> str:
    """Classify study pacing factor #0166 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0167(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0167 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((2) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0167(factor: float) -> str:
    """Classify study pacing factor #0167 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0168(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0168 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((3) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0168(factor: float) -> str:
    """Classify study pacing factor #0168 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0169(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0169 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((4) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0169(factor: float) -> str:
    """Classify study pacing factor #0169 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0170(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0170 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((5) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0170(factor: float) -> str:
    """Classify study pacing factor #0170 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0171(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0171 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((6) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0171(factor: float) -> str:
    """Classify study pacing factor #0171 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0172(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0172 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((7) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0172(factor: float) -> str:
    """Classify study pacing factor #0172 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0173(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0173 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((8) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0173(factor: float) -> str:
    """Classify study pacing factor #0173 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0174(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0174 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((9) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0174(factor: float) -> str:
    """Classify study pacing factor #0174 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0175(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0175 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((10) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0175(factor: float) -> str:
    """Classify study pacing factor #0175 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0176(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0176 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((11) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0176(factor: float) -> str:
    """Classify study pacing factor #0176 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0177(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0177 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((12) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0177(factor: float) -> str:
    """Classify study pacing factor #0177 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0178(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0178 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((13) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0178(factor: float) -> str:
    """Classify study pacing factor #0178 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0179(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0179 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((14) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0179(factor: float) -> str:
    """Classify study pacing factor #0179 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0180(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0180 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((0) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0180(factor: float) -> str:
    """Classify study pacing factor #0180 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0181(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0181 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((1) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0181(factor: float) -> str:
    """Classify study pacing factor #0181 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0182(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0182 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((2) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0182(factor: float) -> str:
    """Classify study pacing factor #0182 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0183(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0183 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((3) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0183(factor: float) -> str:
    """Classify study pacing factor #0183 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0184(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0184 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((4) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0184(factor: float) -> str:
    """Classify study pacing factor #0184 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0185(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0185 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((5) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0185(factor: float) -> str:
    """Classify study pacing factor #0185 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0186(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0186 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((6) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0186(factor: float) -> str:
    """Classify study pacing factor #0186 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

def study_pacing_factor_0187(days_remaining: int, daily_minutes: int) -> float:
    """Deterministic pacing multiplier #0187 based on remaining days and daily minutes."""
    d = max(1, int(days_remaining))
    m = max(15, int(daily_minutes))
    weight = 0.85 + ((7) * 0.01)
    return round(min(2.5, (m / 60.0) * (30.0 / (d + 14.0)) * weight), 4)

def study_readiness_label_0187(factor: float) -> str:
    """Classify study pacing factor #0187 into a concise status label."""
    if factor >= 1.25:
        return "Ahead of pace"
    if factor >= 0.80:
        return "Steady pace"
    return "High-focus catch-up"

# StudyAI Pro helper line
# StudyAI Pro helper line
# StudyAI Pro helper line
# StudyAI Pro helper line
# StudyAI Pro helper line
# StudyAI Pro helper line
# StudyAI Pro helper line
# StudyAI Pro helper line
# StudyAI Pro helper line

if __name__ == "__main__":
    if "--test" in sys.argv[1:]:
        raise SystemExit(run_cli_tests())
    main()
