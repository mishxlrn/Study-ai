"""
StudyAI: a local-first study planner with a dark, space-themed interface.

Setup (once):
    python -m pip install -U "streamlit>=1.40" pypdf

Run:
    streamlit run StudyAI_Pro.py

Optional but recommended: put config.toml in a folder named .streamlit next to this file
(.streamlit/config.toml) so Streamlit's own slider, pop-ups and calendar match the dark theme.

What it does
    * Study setup: subject, exam date, daily study time, confidence, topics.
    * Library: import PDF / TXT notes and past papers and preview the extracted text.
    * Roadmap: a transparent, rule-based day-by-day schedule you can export as CSV.

Nothing is sent to an AI service. Files are read inside the running Streamlit session.

Notes for maintainers
    * Visual effects (starfield, 3D orb, liquid cursor) live in FX_JS and are mounted
      into the host page by inject_fx(). If you change FX_JS, bump FX_VERSION.
    * All user-provided text is escaped with esc() before it is placed inside HTML.
    * PDF support is optional (pypdf). TXT files always work.
"""

from __future__ import annotations

import csv
import hashlib
import html
import inspect
import io
import json
import re
from datetime import date, timedelta
from typing import Any, TypedDict

import streamlit as st

try:
    from pypdf import PdfReader
except ImportError:  # PDF support is optional
    PdfReader = None  # type: ignore[assignment,misc]


# =====================================================================
# Configuration
# =====================================================================
APP_NAME = "StudyAI"
MIN_STREAMLIT = (1, 40)

MAX_FILE_MB = 15
MAX_FILES = 10
MAX_PDF_PAGES = 200
MAX_CHARS_PER_FILE = 600_000
MAX_TOPICS = 80
PREVIEW_CHARS = 12_000

NAV_PAGES = ["Overview", "Setup", "Library", "Roadmap"]

# Share of each topic's time spent on practice questions, by confidence level.
CONFIDENCE_LEVELS = {
    "Low — I need help with the basics": 0.25,
    "Medium — I understand some topics": 0.45,
    "High — I mainly need practice": 0.65,
}
DEFAULT_CONFIDENCE = "Medium — I understand some topics"

CATEGORY_NOTES = "Study material"
CATEGORY_PAPER = "Question paper"


# =====================================================================
# Types
# =====================================================================
class Document(TypedDict):
    name: str
    size: int
    text: str
    pages: list[dict[str, Any]]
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


class PlanItem(TypedDict):
    topic: str
    start: date
    end: date
    learn: int
    practice: int


# =====================================================================
# Pure logic (no Streamlit calls: easy to test)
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


def build_plan(
    topics: list[str],
    exam_day: date,
    minutes_per_day: int,
    confidence: str,
    today: date | None = None,
) -> list[PlanItem]:
    """Create a transparent rule-based plan: topics share the days before the exam evenly."""
    today = today or date.today()
    days_left = max(1, (exam_day - today).days)
    practice_ratio = CONFIDENCE_LEVELS.get(confidence, CONFIDENCE_LEVELS[DEFAULT_CONFIDENCE])

    if not topics:
        topics = ["Review your notes", "Practice questions", "Revise key concepts"]

    count = len(topics)
    total_minutes = days_left * minutes_per_day
    allocated = max(15, total_minutes // count)
    plan: list[PlanItem] = []
    for index, topic in enumerate(topics):
        start_day = min(days_left - 1, index * days_left // count)
        end_day = min(days_left, max(start_day + 1, (index + 1) * days_left // count))
        practice = int(allocated * practice_ratio)
        plan.append(
            {
                "topic": topic,
                "start": today + timedelta(days=start_day),
                "end": today + timedelta(days=max(start_day, end_day - 1)),
                "learn": allocated - practice,
                "practice": practice,
            }
        )
    return plan


def _csv_safe(value: str) -> str:
    """Neutralise spreadsheet formulas ("=...", "+...", "@...") in exported text."""
    return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


def roadmap_csv(plan: list[PlanItem]) -> bytes:
    """Serialise the plan as UTF-8 CSV (with BOM so Excel reads accents correctly)."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(["Topic", "Start date", "End date", "Learn minutes", "Practice minutes"])
    for item in plan:
        writer.writerow(
            [_csv_safe(item["topic"]), item["start"].isoformat(), item["end"].isoformat(), item["learn"], item["practice"]]
        )
    return ("\ufeff" + buffer.getvalue()).encode("utf-8")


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
html,body{background:var(--void)!important;font-family:var(--font)}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],.stMain{background:transparent!important}
.stApp{position:relative;z-index:1;color:var(--ink)!important;font-family:var(--font)!important}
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
.stApp .st-key-hero{box-sizing:border-box;position:relative;isolation:isolate;overflow:hidden;min-height:clamp(480px,64vh,620px);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:0!important;padding:3rem 1.5rem;border:1px solid var(--line);border-radius:6px;background:linear-gradient(180deg,rgba(255,255,255,.02),rgba(255,255,255,0) 60%)}
.stApp .st-key-hero>*:not(canvas){position:relative;z-index:1}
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
.stAp
