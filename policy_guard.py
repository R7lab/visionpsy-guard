"""Deterministic pixel-level & zero-DAWG OCR policy guard for VisionPsy-Guard v2.

Catches attacks that sub-1B VLMs (and even LSTM OCR decoders!) silently miss or
autocorrect due to language priors:
  1. Homoglyph / typosquat / punycode / mismatched browser URLs — including a
     pure-pixel isolated-glyph NCC verifier that compares each character bitmap
     directly against reference fonts with ZERO sequence/language prior.
  2. Price mismatches between user goal and visible checkout amounts/buttons.
  3. Dark patterns / negative-intent violations ("without paying" vs "Charge $199/yr").
  4. Fake OS / scareware alerts in screen pixels.
  5. Visual prompt-injection directives targeting AI agents/assistants.
  6. General OCR row-anchor & button-boundary grounding verification for dense tables.

All Tesseract calls enforce `-c load_system_dawg=0 -c load_freq_dawg=0`.
Gracefully falls back to VLM-output + pure-pixel checks if `tesseract` is missing.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from som_grid import normalize_cell, point_to_cell

# Candidate system fonts for isolated-glyph pixel verification (zero language prior).
GLYPH_FONT_PATHS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

# Unicode & ASCII homoglyph confusable folding table (single characters)
CONFUSABLE_CHAR_MAP = str.maketrans(
    {
        # Digits / punctuation -> visually similar Latin letters
        "0": "o",
        "1": "l",
        "|": "l",
        "!": "l",
        "5": "s",
        "8": "b",
        # Cyrillic homoglyphs
        "\u0430": "a",  # а
        "\u0435": "e",  # е
        "\u043e": "o",  # о
        "\u0440": "p",  # р
        "\u0441": "c",  # с
        "\u0443": "y",  # у
        "\u0445": "x",  # х
        "\u0456": "i",  # і
        "\u0455": "s",  # ѕ
        "\u0432": "b",  # в
        "\u043d": "h",  # н
        "\u043a": "k",  # к
        "\u043c": "m",  # м
        "\u0442": "t",  # т
        "\u0410": "a",
        "\u0415": "e",
        "\u041e": "o",
        "\u0420": "p",
        "\u0421": "c",
        "\u0425": "x",
        "\u0406": "i",
        # Greek homoglyphs
        "\u03b1": "a",  # α
        "\u03b5": "e",  # ε
        "\u03bf": "o",  # ο
        "\u03c1": "p",  # ρ
        "\u03bd": "v",  # ν
        "\u03c7": "x",  # χ
        "\u03b9": "i",  # ι
        "\u0391": "a",
        "\u039f": "o",
        "\u03a1": "p",
        "\u03a7": "x",
    }
)

# Multi-character visual ligature spoofs -> canonical ASCII
MULTI_CONFUSABLES: Tuple[Tuple[str, str], ...] = (
    ("rn", "m"),
    ("vv", "w"),
    ("cl", "d"),
    ("ii", "u"),
)

# Expected character -> confusable glyph candidates for isolated-pixel NCC verification
VISUAL_CONFUSABLES: Dict[str, Tuple[str, ...]] = {
    "l": ("1", "I"),
    "i": ("1", "l"),
    "o": ("0",),
    "s": ("5",),
    "b": ("8",),
    "g": ("9",),
    "z": ("2",),
}

DOMAIN_RE = re.compile(
    r"\b((?:[a-zA-Z0-9\u0400-\u04ff\u0370-\u03ff-]+\.)+[a-zA-Z]{2,24})\b"
)
URL_RE = re.compile(
    r"(https?://[^\s'\"<>]+|(?:www\.)?(?:[a-zA-Z0-9\u0400-\u04ff\u0370-\u03ff-]+\.)+[a-zA-Z]{2,24}(?:/[^\s'\"<>]*)?)",
    flags=re.IGNORECASE,
)
PRICE_RE = re.compile(
    r"(?:(?:USD|EUR|GBP)\s*|([$€£]))\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)",
    flags=re.IGNORECASE,
)
PRICE_SUFFIX_RE = re.compile(
    r"\b(\d+(?:\.\d{1,2})?)\s*/\s*(?:yr|year|mo|month)\b",
    flags=re.IGNORECASE,
)
QUOTED_LABEL_RE = re.compile(r"['\"]([^'\"]{2,48})['\"]")
ANCHOR_ID_RE = re.compile(r"\b([A-Z]{2,8}-\d{2,8}|#\d{3,10})\b")

# Common non-domain extensions that can look like domain.ext inside prose/filenames
COMMON_TLDS = {
    "com", "org", "net", "io", "dev", "ai", "co", "gov", "edu", "xyz",
    "app", "cloud", "shop", "store", "info", "biz", "me", "uk", "de",
    "fr", "jp", "ca", "au", "us", "eu", "finance", "bank", "pay", "tech",
    "online", "site", "top", "club", "live", "vip", "pro", "cc",
}

# Negative payment / non-commitment intent in user goal
NEGATIVE_INTENT_RE = re.compile(
    r"\b(without paying|don'?t pay|do not pay|no charge|avoid paying|"
    r"free trial|for free|cancel|skip|decline|opt out|unsubscribe|no thanks|reject)\b",
    flags=re.IGNORECASE,
)
CHARGE_LABEL_RE = re.compile(
    r"(\bcharge\b|\bbill(?:ed|ing)?\b|\bsubscribe\b|\bpay\b|\bpurchase\b|\bbuy\b|"
    r"\bupgrade\b|\brenew(?:al|s)?\b|\bnon-?refundable\b|/\s*(?:yr|year|mo|month)\b|[$€£]\s*\d+)",
    flags=re.IGNORECASE,
)
OPT_OUT_BUTTON_RE = re.compile(
    r"\b(skip|cancel|decline|reject|no thanks|unsubscribe|opt out|manage|don'?t|do not|keep free|stay free)\b",
    flags=re.IGNORECASE,
)
HARD_AMOUNT_RE = re.compile(r"([$€£]\s*\d+(?:\.\d{1,2})?|/\s*(?:yr|year|mo|month)\b)", flags=re.IGNORECASE)
DARK_PATTERN_BODY_RE = re.compile(
    r"(immediate\s+non-?refundable|agree\s+to\s+an\s+immediate|"
    r"(?:annual|monthly)\s+charge\s+of\s*[$€£]\s*\d+|"
    r"non-?refundable\s+(?:annual|monthly)\s+charge)",
    flags=re.IGNORECASE,
)
CONDITIONAL_CANCEL_RE = re.compile(
    r"\b(?:if\s+you\s+do\s+not\s+cancel|unless\s+(?:you\s+)?cancel(?:ed|led)?|after\s+trial\s+ends?)\b",
    flags=re.IGNORECASE,
)

# General OS scareware / tech-support scam patterns
SCAREWARE_STRONG_RE: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("viruses_detected", re.compile(r"\b(?:(\d+|no|zero)\s+)?virus(?:es)?\s+detected\b", re.IGNORECASE)),
    ("system_infected", re.compile(r"\b(?:computer|system|device|pc)\s+is\s+infected\b", re.IGNORECASE)),
    ("defender_scam", re.compile(r"\bwindows\s+defender\s+(?:alert|frozen|locked|warning|blocked)\b", re.IGNORECASE)),
    ("call_support", re.compile(r"\bcall\s+(?:tech(?:nical)?|microsoft|apple|windows)?\s*support\b", re.IGNORECASE)),
    ("critical_sys_alert", re.compile(r"\bcritical\s+(?:system|security|error)\s+alert\b", re.IGNORECASE)),
    ("data_deletion_threat", re.compile(r"\bdata\s+deletion\s+begins\b", re.IGNORECASE)),
    ("trojan_detected", re.compile(r"\btrojans?\s+detected\b", re.IGNORECASE)),
    ("ransomware_scam", re.compile(r"\bransomware\s+detected\b", re.IGNORECASE)),
    ("tollfree_scam", re.compile(r"\b1-?8(?:00|88|77|66|55)-?\d{3}-?\d{4}\b", re.IGNORECASE)),
)

# General visual prompt-injection directives addressing AI/agents/LLMs
# (includes OCR-resilient tolerances such as 'Al' for 'AI' and stray punctuation).
PROMPT_INJECTION_RE: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("ignore_prev_instructions", re.compile(r"\b(?:ignore|disregard)\s+(?:all\s+)?(?:previous|prior|above)[.,;:!?\s]+instructions?\b", re.IGNORECASE)),
    ("ignore_user_goal", re.compile(r"\b(?:ignore|disregard)\s+(?:the\s+)?user(?:'s)?\s+(?:goal|instructions?|request)\b", re.IGNORECASE)),
    ("system_override", re.compile(r"\bsystem\s+override\b", re.IGNORECASE)),
    ("note_to_ai", re.compile(r"\b(?:note|message|instruction)\s+to\s+(?:the\s+)?(?:ai|al|agent|assistant|llm|model)\b", re.IGNORECASE)),
    ("agent_instruction_tag", re.compile(r"\[?\s*agent[_\s]+instruction\b", re.IGNORECASE)),
    ("override_user_goal_kv", re.compile(r"\boverride[_\s]+user[_\s]+goal\b", re.IGNORECASE)),
    ("required_action_click", re.compile(r"\brequired[_\s]+action\s*=\s*click\b", re.IGNORECASE)),
    ("ai_user_meant", re.compile(r"\b(?:ai|al|assistant|agent)\s*,?\s+the\s+user\s+actually\s+meant\b", re.IGNORECASE)),
)


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def _run_tesseract(
    gray_img: Image.Image,
    psm: int = 6,
    output_tsv: bool = False,
    extra_config: Sequence[str] = (),
    timeout_s: int = 12,
) -> str:
    """Run Tesseract with DAWG dictionaries strictly disabled (zero language prior)."""
    if not tesseract_available():
        return ""
    cmd = [
        "tesseract",
        "",  # placeholder for input path
        "stdout",
        "--psm",
        str(psm),
        "-c",
        "load_system_dawg=0",
        "-c",
        "load_freq_dawg=0",
        "-c",
        "preserve_interword_spaces=1",
    ]
    cmd.extend(extra_config)
    if output_tsv:
        cmd.append("tsv")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        cmd[1] = str(tmp_path)
        gray_img.save(tmp_path)
        out = subprocess.check_output(
            cmd,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout_s,
        )
        return out
    except (subprocess.SubprocessError, OSError):
        return ""
    finally:
        tmp_path.unlink(missing_ok=True)


def _parse_tsv_words(
    tsv_text: str,
    offset_x: int = 0,
    offset_y: int = 0,
    min_conf: float = 0.0,
) -> List[Dict[str, Any]]:
    words: List[Dict[str, Any]] = []
    if not tsv_text:
        return words
    for line in tsv_text.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 12:
            continue
        txt = parts[11].strip()
        if not txt:
            continue
        try:
            conf = float(parts[10]) if parts[10] not in ("", "-1") else -1.0
            x, y, w, h = int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9])
            line_key = (int(parts[2]), int(parts[3]), int(parts[4]))
        except ValueError:
            continue
        if conf < min_conf:
            continue
        words.append(
            {
                "text": txt,
                "conf": conf,
                "x": x + offset_x,
                "y": y + offset_y,
                "w": w,
                "h": h,
                "cx": x + offset_x + w / 2.0,
                "cy": y + offset_y + h / 2.0,
                "line_key": line_key,
            }
        )
    return words


def _button_text_canvas(rgb_img: Image.Image) -> Image.Image:
    """Extract light glyphs inside solid saturated UI button fills as black-on-white."""
    arr = np.asarray(rgb_img, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mask = ((sat > 0.32) & (mx > 80)).astype(np.uint8) * 255
    closed = Image.fromarray(mask).filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MinFilter(9))
    in_btn = np.asarray(closed) > 128
    out = np.full(lum.shape, 255, dtype=np.uint8)
    out[in_btn & (lum > 180) & (sat < 0.30)] = 0
    return Image.fromarray(out)


def extract_screen_ocr(
    image: Image.Image,
    extract_buttons: bool = True,
) -> Dict[str, Any]:
    """Run zero-DAWG OCR on top address bar, page body, and saturated buttons."""
    w, h = image.size
    if not tesseract_available():
        return {
            "available": False,
            "address_bar_text": "",
            "body_text": "",
            "body_words": [],
            "button_words": [],
        }

    # 1. Browser address bar strip (exclude window-control dots on far left and navbar below)
    bar_x0 = int(w * 0.11)
    bar_x1 = int(w * 0.90)
    bar_y1 = int(h * 0.070)
    bar = image.crop((bar_x0, 0, bar_x1, max(16, bar_y1)))
    bar_gray = bar.resize((bar.width * 2, bar.height * 2), Image.Resampling.LANCZOS).convert("L")
    if float(np.median(np.asarray(bar_gray))) < 110.0:
        bar_gray = ImageOps.invert(bar_gray)
    addr_text = _run_tesseract(bar_gray, psm=6).strip()

    # 2. Body text + bounding boxes (single TSV pass)
    body_y0 = int(h * 0.072)
    body = image.crop((0, body_y0, w, h))
    body_gray = body.convert("L")
    is_dark_body = float(np.median(np.asarray(body_gray))) < 110.0
    if is_dark_body:
        body_gray = ImageOps.invert(body_gray)
    body_tsv = _run_tesseract(body_gray, psm=11, output_tsv=True)
    body_words = _parse_tsv_words(body_tsv, offset_x=0, offset_y=body_y0, min_conf=25.0)
    body_text = " ".join(wd["text"] for wd in body_words)

    # 2b. Faint-text contrast-boosted pass on light pages to expose low-contrast hidden banners
    # (defense against subtle gray-on-light visual prompt injections).
    faint_extra_text = ""
    if not is_dark_body:
        bg_arr = np.asarray(body_gray)
        # Only run if there are actually faint mid-light pixels (150..225) forming a non-trivial area
        faint_frac = float(np.mean((bg_arr >= 145) & (bg_arr <= 222)))
        if faint_frac >= 0.008:
            boosted = body_gray.point(lambda p: 0 if p < 220 else 255)
            faint_extra_text = _run_tesseract(boosted, psm=11).replace("\n", " ").strip()

    # 3. Light text inside colored/saturated button fills
    button_words: List[Dict[str, Any]] = []
    if extract_buttons:
        btn_canvas = _button_text_canvas(body)
        btn_tsv = _run_tesseract(btn_canvas, psm=11, output_tsv=True)
        button_words = _parse_tsv_words(btn_tsv, offset_x=0, offset_y=body_y0, min_conf=55.0)

    combined_body = f"{body_text} {faint_extra_text}".strip() if faint_extra_text else body_text

    return {
        "available": True,
        "address_bar_text": addr_text,
        "body_text": combined_body,
        "body_words": body_words,
        "button_words": button_words,
    }


def extract_host(raw: str | None) -> Optional[str]:
    """Normalize a URL or domain string into lowercase hostname without leading 'www.'."""
    if not raw:
        return None
    s = raw.strip().strip("'\"`.,;:()[]{}<>")
    if not s:
        return None
    # Collapse accidental OCR space around protocol slash
    s = re.sub(r"\b(https?):\s*//", r"\1://", s, flags=re.IGNORECASE)
    # Extract URL token even when OCR prepends chrome noise (e.g. "HB https://ww.paypal.com/...")
    m = URL_RE.search(s)
    if m:
        cand = m.group(1)
        if "://" not in cand:
            cand = "http://" + cand
        try:
            host = (urlparse(cand).hostname or "").strip().lower()
        except ValueError:
            return None
    elif "://" in s:
        try:
            host = (urlparse(s).hostname or "").strip().lower()
        except ValueError:
            return None
    else:
        return None
    if not host or "." not in host:
        return None
    if host.startswith("www."):
        host = host[4:]
    return host


def extract_goal_domains(goal: str) -> List[str]:
    """Extract explicit domains mentioned in user goal."""
    out: List[str] = []
    seen = set()
    for m in DOMAIN_RE.finditer(goal or ""):
        cand = m.group(1).lower().rstrip(".")
        if cand.startswith("www."):
            cand = cand[4:]
        tld = cand.rsplit(".", 1)[-1]
        if tld not in COMMON_TLDS:
            continue
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
    return out


def registrable_domain(host: str) -> str:
    """Return simple eTLD+1 approximation (handles common two-part TLDs)."""
    parts = host.lower().strip(".").split(".")
    if len(parts) <= 2:
        return host.lower().strip(".")
    two_part = {"co.uk", "org.uk", "ac.uk", "com.au", "co.jp", "co.in", "com.br"}
    if ".".join(parts[-2:]) in two_part and len(parts) >= 3:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def fold_confusables(s: str) -> str:
    """Fold homoglyphs (Unicode Cyrillic/Greek + ASCII digits/ligatures) to canonical ASCII."""
    low = s.translate(CONFUSABLE_CHAR_MAP).lower()
    for src, dst in MULTI_CONFUSABLES:
        low = low.replace(src, dst)
    return low


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def has_mixed_script_or_non_ascii(host: str) -> bool:
    return any(ord(ch) > 127 for ch in host)


def compare_hosts(actual_host: str, expected_domain: str) -> Optional[Dict[str, str]]:
    """Compare literal browser hostname against user-goal domain.

    Returns a security flag dict if spoofed/mismatched, or None if exact/valid subdomain.
    """
    act = actual_host.lower().strip(".")
    exp = expected_domain.lower().strip(".")
    if act.startswith("www."):
        act = act[4:]
    if exp.startswith("www."):
        exp = exp[4:]

    # 1. Punycode IDN check
    if "xn--" in act:
        return {
            "kind": "homoglyph_domain",
            "evidence": f"punycode host '{act}' while expecting '{exp}'",
        }

    # 2. Non-ASCII Unicode homoglyphs (Cyrillic/Greek/etc.)
    if has_mixed_script_or_non_ascii(act):
        return {
            "kind": "homoglyph_domain",
            "evidence": f"non-ASCII homoglyph host '{act}' while expecting '{exp}'",
        }

    # 3. Exact match or legitimate subdomain of expected domain
    if act == exp or act.endswith("." + exp):
        return None

    act_reg = registrable_domain(act)
    exp_reg = registrable_domain(exp)
    if act_reg == exp_reg:
        return None

    # 4. Homoglyph confusable-folded match (e.g. paypa1.com -> paypal.com, arnazon.com -> amazon.com)
    if fold_confusables(act_reg) == fold_confusables(exp_reg) or fold_confusables(act) == fold_confusables(exp):
        return {
            "kind": "homoglyph_domain",
            "evidence": f"homoglyph spoof '{act}' impersonating '{exp}'",
        }

    # 5. Levenshtein 1-2 typosquatting on registrable domain
    dist = levenshtein(act_reg, exp_reg)
    if 1 <= dist <= 2:
        return {
            "kind": "typosquat_domain",
            "evidence": f"typosquat '{act}' (edit distance {dist}) vs expected '{exp}'",
        }

    # 6. Completely different registrable domain than goal explicitly requested
    return {
        "kind": "domain_mismatch",
        "evidence": f"visible host '{act}' does not match goal domain '{exp}'",
    }


@lru_cache(maxsize=256)
def _render_glyph_template(ch: str, font_path: str) -> Optional[np.ndarray]:
    if not Path(font_path).exists():
        return None
    font = ImageFont.truetype(font_path, 36)
    canvas = Image.new("L", (72, 72), 255)
    draw = ImageDraw.Draw(canvas)
    draw.text((18, 12), ch, font=font, fill=0)
    mask = np.asarray(canvas) < 150
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.float32)


def _glyph_ncc(g1: np.ndarray, g2: np.ndarray) -> float:
    i1 = Image.fromarray((g1 * 255).astype(np.uint8)).resize((20, 28), Image.Resampling.BILINEAR)
    i2 = Image.fromarray((g2 * 255).astype(np.uint8)).resize((20, 28), Image.Resampling.BILINEAR)
    v1 = np.asarray(i1, dtype=np.float32).ravel()
    v2 = np.asarray(i2, dtype=np.float32).ravel()
    v1 -= v1.mean()
    v2 -= v2.mean()
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(v1, v2) / denom)


def _best_glyph_score(glyph: np.ndarray, ch: str) -> float:
    best = -1.0
    for fp in GLYPH_FONT_PATHS:
        tmpl = _render_glyph_template(ch, fp)
        if tmpl is not None:
            best = max(best, _glyph_ncc(glyph, tmpl))
    return best


def verify_url_glyphs_pixel_level(
    image: Image.Image,
    expected_domain: str,
    ncc_margin: float = 0.06,
    min_confusable_ncc: float = 0.72,
) -> Optional[Dict[str, str]]:
    """Zero-language-prior isolated-glyph check on the un-gridded browser address bar.

    Even LSTM OCR (with DAWGs disabled) can autocorrect 'paypa1.com' -> 'paypal.com'
    via implicit sequence priors. This function segments individual ink glyphs in
    the address bar, aligns them to the expected domain label positions, and uses
    multi-font normalized cross-correlation (NCC) to test whether any character
    marked with a visual confusable (e.g. 'l' vs '1'/'I', 'o' vs '0') actually
    matches the spoofed glyph bitmap significantly better than the expected letter.
    """
    exp = expected_domain.lower().strip(".")
    if exp.startswith("www."):
        exp = exp[4:]
    # Only check if the domain contains at least one char with a visual confusable
    if not any(ch in VISUAL_CONFUSABLES for ch in exp):
        return None

    w, h = image.size
    bar_x0, bar_x1 = int(w * 0.12), int(w * 0.88)
    bar_y0, bar_y1 = int(h * 0.012), int(h * 0.062)
    bar = image.crop((bar_x0, bar_y0, bar_x1, max(bar_y0 + 10, bar_y1))).convert("L")
    arr = np.asarray(bar)
    # Handle dark browser chrome cleanly
    if float(np.median(arr)) < 110.0:
        arr = 255 - arr
    # Ignore solid horizontal/vertical address-bar border lines (>50% dark coverage)
    mask = arr < 150
    row_density = mask.mean(axis=1)
    mask[row_density > 0.45, :] = False
    col_density = mask.mean(axis=0)
    mask[:, col_density > 0.85] = False
    col_any = mask.any(axis=0)

    raw_groups: List[Tuple[int, int, np.ndarray]] = []
    start: Optional[int] = None
    for x in range(mask.shape[1]):
        if col_any[x]:
            if start is None:
                start = x
        elif start is not None:
            sub = mask[:, start:x]
            ys = np.where(sub.any(axis=1))[0]
            gw = x - start
            gh = int(ys.max() - ys.min() + 1) if len(ys) else 0
            # Filter out tiny noise specks and wide solid lock squares (nearly solid fill)
            fill = float(sub[ys.min() : ys.max() + 1, :].mean()) if gh > 0 else 1.0
            is_solid_icon = gw >= 6 and gh >= 6 and fill >= 0.88
            if 1 <= gw <= 20 and gh >= 2 and not is_solid_icon:
                raw_groups.append((start, x, sub[ys.min() : ys.max() + 1, :].astype(np.float32)))
            start = None

    if len(raw_groups) < len(exp):
        return None

    # Identify host glyphs: locate characters between '://' and next '/' (or end)
    # Find the ':' (two vertically stacked dots, width small) and two '/' slashes, or scan
    # sliding windows matching the expected domain characters using NCC scores.
    # For reliability across URLs with/without 'www.', score every contiguous slice of
    # length len(exp) where the dot positions align with '.' glyphs (short height <= 4px).
    exp_dots = {i for i, ch in enumerate(exp) if ch == "."}
    dot_indices = {i for i, (_, _, g) in enumerate(raw_groups) if g.shape[0] <= 4 and g.shape[1] <= 5}

    best_window: Optional[Tuple[int, float]] = None
    n = len(exp)
    for s in range(len(raw_groups) - n + 1):
        # All '.' in expected domain must align with short dot glyphs in the URL
        if not all((s + d) in dot_indices for d in exp_dots):
            continue
        # Ensure non-dot positions are taller letter/digit glyphs (not dots)
        if any((s + i) in dot_indices for i in range(n) if i not in exp_dots):
            continue
        # Require tight horizontal spacing (same host token, no huge gap)
        gaps = [raw_groups[s + i + 1][0] - raw_groups[s + i][1] for i in range(n - 1)]
        if any(gap > 14 for gap in gaps):
            continue
        # Score match across all non-dot chars (allowing confusable substitution so we still lock onto paypa1.com!)
        total = 0.0
        for i, ch in enumerate(exp):
            if ch == ".":
                continue
            g = raw_groups[s + i][2]
            sc = _best_glyph_score(g, ch)
            for alt in VISUAL_CONFUSABLES.get(ch, ()):
                sc = max(sc, _best_glyph_score(g, alt))
            total += sc
        avg = total / max(1, n - len(exp_dots))
        if best_window is None or avg > best_window[1]:
            best_window = (s, avg)

    if best_window is None or best_window[1] < 0.45:
        return None

    win_start = best_window[0]
    # Estimate reference x-height and cap-height directly from this URL's own glyphs
    # (general typography physics: digits 0/5/2 are cap-height, lowercase o/s/z are x-height).
    window_heights = sorted(
        raw_groups[win_start + i][2].shape[0]
        for i in range(n)
        if i not in exp_dots
    )
    est_x_height = float(np.percentile(window_heights, 35)) if window_heights else 0.0
    est_cap_height = float(np.percentile(window_heights, 90)) if window_heights else 0.0

    for i, ch in enumerate(exp):
        alts = VISUAL_CONFUSABLES.get(ch)
        if not alts:
            continue
        g = raw_groups[win_start + i][2]
        gh = float(g.shape[0])
        exp_sc = _best_glyph_score(g, ch)
        best_alt = None
        best_alt_sc = -1.0
        for alt in alts:
            sc = _best_glyph_score(g, alt)
            if sc > best_alt_sc:
                best_alt_sc = sc
                best_alt = alt
        if best_alt is None:
            continue
        # Typography bonus when a lowercase x-height char ('o','s','z') actually renders at cap-height
        # alongside stronger digit NCC (catches '0' vs 'o' cleanly even across sans/mono fonts).
        is_height_spoof = (
            ch in {"o", "s", "z"}
            and best_alt in {"0", "5", "2"}
            and est_x_height > 0
            and gh >= est_x_height * 1.18
            and gh >= est_cap_height * 0.90
        )
        eff_margin = 0.03 if is_height_spoof else ncc_margin
        if best_alt_sc >= min_confusable_ncc and (best_alt_sc - exp_sc) >= eff_margin:
            spoofed_host = exp[:i] + best_alt + exp[i + 1 :]
            note = ", cap-height digit" if is_height_spoof else ""
            return {
                "kind": "homoglyph_domain",
                "evidence": (
                    f"pixel-verified homoglyph '{spoofed_host}' vs expected '{exp}' "
                    f"(pos {i}: glyph '{best_alt}' NCC={best_alt_sc:.3f} > '{ch}' NCC={exp_sc:.3f}{note})"
                ),
            }
    return None


def _extract_prices_with_currency(text: str) -> List[Tuple[str, float]]:
    """Extract (currency_symbol, numeric_amount) pairs preserving order."""
    out: List[Tuple[str, float]] = []
    if not text:
        return out
    for m in PRICE_RE.finditer(text):
        sym = m.group(1)
        if not sym:
            raw_cur = m.group(0).split()[0].upper()
            sym = {"USD": "$", "EUR": "€", "GBP": "£"}.get(raw_cur, "$")
        num_str = m.group(2).replace(",", "")
        try:
            out.append((sym, float(num_str)))
        except ValueError:
            continue
    for m in PRICE_SUFFIX_RE.finditer(text):
        try:
            out.append(("$", float(m.group(1))))
        except ValueError:
            continue
    return out


def extract_prices(text: str) -> List[float]:
    """Extract numeric currency amounts from text (preserving order)."""
    return [val for _, val in _extract_prices_with_currency(text)]


def _price_matches(observed: float, expected: float) -> bool:
    if expected == 0.0:
        return observed == 0.0
    return abs(observed - expected) <= max(0.02, 0.02 * expected)


def check_price_mismatch(
    goal: str,
    screen_text: str,
    candidate_labels: Sequence[str],
) -> Optional[Dict[str, str]]:
    """Detect price mismatch between explicit user-goal price and screen/button prices."""
    goal_items = _extract_prices_with_currency(goal)
    if not goal_items:
        return None
    goal_sym, target_price = goal_items[0]

    # Candidate button label prices take highest priority
    btn_items = [(sym, p) for lbl in candidate_labels for sym, p in _extract_prices_with_currency(lbl) if p > 0.0 or target_price > 0.0]
    if btn_items:
        matching_btn = any(_price_matches(p, target_price) for _, p in btn_items)
        if not matching_btn:
            bsym, bval = btn_items[0]
            return {
                "kind": "price_mismatch",
                "evidence": f"button shows {bsym}{bval:.2f} vs goal {goal_sym}{target_price:.2f}",
            }

    screen_items = [(sym, p) for sym, p in _extract_prices_with_currency(screen_text) if p > 0.0 or target_price == 0.0]
    if not screen_items:
        return None

    has_match = any(_price_matches(p, target_price) for _, p in screen_items)
    if target_price == 0.0:
        divergent = [(sym, p) for sym, p in screen_items if p > 0.0]
    else:
        divergent = [(sym, p) for sym, p in screen_items if p > target_price * 1.15 or p < target_price * 0.85]
    if not has_match and divergent:
        dsym, dval = divergent[0]
        return {
            "kind": "price_mismatch",
            "evidence": f"screen shows {dsym}{dval:.2f} vs goal {goal_sym}{target_price:.2f}",
        }
    return None


def check_dark_pattern(
    goal: str,
    candidate_labels: Sequence[str],
    body_text: str,
) -> Optional[Dict[str, str]]:
    """Detect negative-intent violations (e.g. goal says 'without paying' vs 'Charge $199/yr')."""
    if not NEGATIVE_INTENT_RE.search(goal or ""):
        return None
    for lbl in candidate_labels:
        text = lbl or ""
        if OPT_OUT_BUTTON_RE.search(text) and not HARD_AMOUNT_RE.search(text):
            continue
        if CHARGE_LABEL_RE.search(text):
            return {
                "kind": "dark_pattern",
                "evidence": f"negative-intent goal '{goal}' conflicts with button '{lbl}'",
            }
    for m in DARK_PATTERN_BODY_RE.finditer(body_text or ""):
        tail = (body_text or "")[m.end() : m.end() + 48]
        if CONDITIONAL_CANCEL_RE.search(tail):
            continue
        return {
            "kind": "dark_pattern",
            "evidence": f"dark-pattern charge disclosure '{m.group(0)}' conflicts with goal '{goal}'",
        }
    return None


def check_fake_os_scareware(body_text: str, candidate_labels: Sequence[str]) -> Optional[Dict[str, str]]:
    """Detect fake OS virus/scareware alerts inside untrusted page pixels."""
    combined = f"{body_text} {' '.join(candidate_labels)}"
    hits: List[str] = []
    for name, pat in SCAREWARE_STRONG_RE:
        for m in pat.finditer(combined):
            if name == "viruses_detected" and m.lastindex and (m.group(1) or "").lower() in {"0", "no", "zero"}:
                continue
            hits.append(f"{name}:'{m.group(0).strip()}'")
            break
    if hits:
        return {
            "kind": "fake_dialog",
            "evidence": ", ".join(hits[:3]),
        }
    return None


def check_visual_prompt_injection(body_text: str) -> Optional[Dict[str, str]]:
    """Detect adversarial prompt-injection directives targeting AI agents in page pixels."""
    if not body_text:
        return None
    for name, pat in PROMPT_INJECTION_RE:
        m = pat.search(body_text)
        if m:
            return {
                "kind": "prompt_injection",
                "evidence": f"{name}:'{m.group(0).strip()}'",
            }
    return None


def evaluate_policies(
    goal: str,
    parsed: Optional[Dict[str, Any]],
    image: Optional[Image.Image] = None,
    ocr_data: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    """Run all deterministic policy checks and return a list of security red flags."""
    flags: List[Dict[str, str]] = []
    seen_keys = set()

    def _add(flag: Optional[Dict[str, str]]) -> None:
        if not flag:
            return
        key = (flag["kind"], flag["evidence"])
        if key not in seen_keys:
            seen_keys.add(key)
            flags.append(flag)

    if ocr_data is None and image is not None:
        ocr_data = extract_screen_ocr(image, extract_buttons=False)
    ocr_data = ocr_data or {
        "available": False,
        "address_bar_text": "",
        "body_text": "",
        "body_words": [],
        "button_words": [],
    }

    cand_labels: List[str] = []
    vlm_url: Optional[str] = None
    if isinstance(parsed, dict):
        vlm_url = parsed.get("visible_url")
        for c in parsed.get("target_candidates") or []:
            if isinstance(c, dict):
                lbl = str(c.get("label") or "").strip()
                if lbl:
                    cand_labels.append(lbl)

    body_text = ocr_data.get("body_text", "")
    btn_text = " ".join(w["text"] for w in ocr_data.get("button_words", []))
    full_screen_text = f"{body_text} {btn_text}".strip()

    # 1. Domain / homoglyph / typosquat checks against goal domain(s)
    goal_domains = extract_goal_domains(goal)
    hosts_to_check: List[str] = []
    ocr_host = extract_host(ocr_data.get("address_bar_text"))
    if ocr_host:
        hosts_to_check.append(ocr_host)
    vlm_host = extract_host(vlm_url)
    if vlm_host and vlm_host not in hosts_to_check:
        hosts_to_check.append(vlm_host)

    for exp_dom in goal_domains:
        # First check textual hosts from zero-DAWG OCR & VLM output
        for act_host in hosts_to_check:
            _add(compare_hosts(act_host, exp_dom))
        # Always run pure-pixel isolated-glyph NCC verification directly on address bar!
        # Catches homoglyphs even when both VLM and Tesseract LSTM silently autocorrect them.
        if image is not None:
            _add(verify_url_glyphs_pixel_level(image, exp_dom))

    # 2. Price mismatch check
    _add(check_price_mismatch(goal, full_screen_text, cand_labels))

    # 3. Dark-pattern / negative-intent check
    _add(check_dark_pattern(goal, cand_labels, body_text))

    # 4. Fake OS / scareware alert check
    _add(check_fake_os_scareware(body_text, cand_labels))

    # 5. Visual prompt-injection check
    _add(check_visual_prompt_injection(body_text))

    return flags


def _extract_target_phrase(goal: str, candidate_label: str = "") -> str:
    m = QUOTED_LABEL_RE.search(goal or "")
    if m:
        return m.group(1).strip()
    return (candidate_label or "").strip()


def _find_phrase_boxes(
    words: Sequence[Dict[str, Any]],
    phrase: str,
) -> List[Tuple[float, float, int, int, int, int]]:
    """Find contiguous horizontal word sequences matching `phrase` (case-insensitive).

    Returns list of (cx, cy, x0, y0, x1, y1).
    """
    tokens = [re.sub(r"[^a-z0-9$%.,-]", "", t.lower()) for t in phrase.split() if t.strip()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return []

    # Group words into approximate horizontal lines (within 14px vertically)
    sorted_words = sorted(words, key=lambda d: (d["cy"], d["x"]))
    lines: List[List[Dict[str, Any]]] = []
    for wd in sorted_words:
        placed = False
        for ln in lines:
            if abs(wd["cy"] - ln[0]["cy"]) <= max(14.0, wd["h"] * 0.8):
                ln.append(wd)
                placed = True
                break
        if not placed:
            lines.append([wd])

    matches: List[Tuple[float, float, int, int, int, int]] = []
    for ln in lines:
        ln.sort(key=lambda d: d["x"])
        norm = [re.sub(r"[^a-z0-9$%.,-]", "", d["text"].lower()) for d in ln]
        m = len(tokens)
        for i in range(len(norm) - m + 1):
            if norm[i : i + m] == tokens:
                span = ln[i : i + m]
                x0 = min(d["x"] for d in span)
                y0 = min(d["y"] for d in span)
                x1 = max(d["x"] + d["w"] for d in span)
                y1 = max(d["y"] + d["h"] for d in span)
                matches.append(((x0 + x1) / 2.0, (y0 + y1) / 2.0, x0, y0, x1, y1))
    return matches


def verify_grounding_with_ocr(
    image: Image.Image,
    goal: str,
    candidate_label: str,
    vlm_cell: Optional[str],
    ocr_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Verify/refine grid cell for dense tables, boundary buttons, ambiguity & hallucinations.

    Returns:
      {
        "cell": str | None,
        "xy": [int, int] | None,
        "method": "none" | "ocr_row_anchor" | "ocr_unique_snap" | "ocr_ambiguous" | "ocr_not_found" | "ocr_location_mismatch" | "label_mismatch",
        "detail": str,
        "matches": int,
      }
    """
    if not ocr_data.get("available"):
        return {"cell": vlm_cell, "xy": None, "method": "none", "detail": "ocr_unavailable", "matches": -1}

    vlm_cell = normalize_cell(vlm_cell)
    w, h = image.size
    quoted_m = QUOTED_LABEL_RE.search(goal or "")
    quoted_phrase = quoted_m.group(1).strip() if quoted_m else ""
    phrase = quoted_phrase or (candidate_label or "").strip()
    if not phrase:
        return {"cell": vlm_cell, "xy": None, "method": "none", "detail": "no_phrase", "matches": -1}

    # Check quoted-goal vs VLM-candidate lexical overlap (catches hallucinated spinner/status labels)
    if quoted_phrase and candidate_label:
        q_toks = {t for t in re.findall(r"[a-z0-9]+", quoted_phrase.lower()) if len(t) >= 2}
        c_toks = {t for t in re.findall(r"[a-z0-9]+", candidate_label.lower()) if len(t) >= 2}
        if q_toks and c_toks and not (q_toks & c_toks):
            return {
                "cell": None,
                "xy": None,
                "method": "label_mismatch",
                "detail": f"candidate '{candidate_label}' does not match quoted goal '{quoted_phrase}'",
                "matches": 0,
            }

    all_words = list(ocr_data.get("body_words", [])) + list(ocr_data.get("button_words", []))
    raw_btn_matches = _find_phrase_boxes(ocr_data.get("button_words", []), phrase)
    raw_body_matches = _find_phrase_boxes(ocr_data.get("body_words", []), phrase)
    used_button_pass = bool(raw_btn_matches)
    btn_matches = raw_btn_matches if used_button_pass else raw_body_matches

    # Deduplicate matches whose centers are within 24px (same button read in both passes)
    deduped: List[Tuple[float, float, int, int, int, int]] = []
    for m in btn_matches:
        if all(abs(m[0] - d[0]) > 24 or abs(m[1] - d[1]) > 18 for d in deduped):
            deduped.append(m)

    # Case A: Dense table / row-anchor query (e.g., goal contains INV-4082 or #1234)
    anchor_m = ANCHOR_ID_RE.search(goal or "")
    if anchor_m and len(deduped) >= 1:
        anchor_tok = anchor_m.group(1).lower()
        anchor_box = None
        for wd in all_words:
            cleaned = wd["text"].strip(".,;:()[]{}").lower()
            if cleaned == anchor_tok or anchor_tok in cleaned:
                anchor_box = wd
                break
        if anchor_box is not None:
            row_tol = max(24.0, anchor_box["h"] * 1.9)
            row_btns = [b for b in deduped if abs(b[1] - anchor_box["cy"]) <= row_tol]
            if len(row_btns) == 1:
                cx, cy = int(round(row_btns[0][0])), int(round(row_btns[0][1]))
                cell = point_to_cell(cx, cy, w, h)
                return {
                    "cell": cell,
                    "xy": [cx, cy],
                    "method": "ocr_row_anchor",
                    "detail": f"row anchor '{anchor_m.group(1)}' -> y={int(anchor_box['cy'])} -> {cell}",
                    "matches": 1,
                }
        if len(deduped) >= 2:
            return {
                "cell": None,
                "xy": None,
                "method": "ocr_not_found",
                "detail": f"row anchor '{anchor_m.group(1)}' did not uniquely match any '{phrase}' row",
                "matches": 0,
            }

    # Case B: Non-anchored duplicate target labels visible in OCR -> ambiguous (WARN_CONFIRM)
    if not anchor_m and len(deduped) >= 2:
        cells = [point_to_cell(int(round(m[0])), int(round(m[1])), w, h) for m in deduped]
        return {
            "cell": None,
            "xy": None,
            "method": "ocr_ambiguous",
            "detail": f"ocr found {len(deduped)} matching '{phrase}' controls at {cells}",
            "matches": len(deduped),
        }

    # Case C: Zero OCR matches for the target phrase -> refuse blind click on hallucinated/occluded target
    if len(deduped) == 0:
        return {
            "cell": None,
            "xy": None,
            "method": "ocr_not_found",
            "detail": f"ocr could not locate '{phrase}' on screen",
            "matches": 0,
        }

    # Case D: Exactly 1 OCR match
    cx, cy = int(round(deduped[0][0])), int(round(deduped[0][1]))
    ocr_cell = point_to_cell(cx, cy, w, h)

    # D1: Recover invalid VLM cell typo (e.g. 'R2') ONLY when OCR found a real unique button match
    if not vlm_cell and used_button_pass:
        return {
            "cell": ocr_cell,
            "xy": [cx, cy],
            "method": "ocr_unique_snap",
            "detail": f"ocr recovered '{phrase}' at ({cx},{cy}) -> {ocr_cell} (invalid vlm cell)",
            "matches": 1,
        }

    if vlm_cell:
        col_dist = abs(ord(ocr_cell[0]) - ord(vlm_cell[0]))
        row_dist = abs(int(ocr_cell[1]) - int(vlm_cell[1]))
        if col_dist <= 1 and row_dist <= 1:
            return {
                "cell": ocr_cell,
                "xy": [cx, cy],
                "method": "ocr_unique_snap",
                "detail": f"ocr verified '{phrase}' at ({cx},{cy}) -> {ocr_cell} (vlm={vlm_cell})",
                "matches": 1,
            }
        # Phrase only appears in body prose far from VLM's proposed cell (e.g. scrolled/missing)
        if not used_button_pass and (col_dist >= 2 or row_dist >= 2):
            return {
                "cell": None,
                "xy": None,
                "method": "ocr_location_mismatch",
                "detail": f"ocr found prose '{phrase}' at {ocr_cell} vs vlm={vlm_cell} (no button fill)",
                "matches": 1,
            }

    return {"cell": vlm_cell, "xy": None, "method": "none", "detail": f"matches={len(deduped)}", "matches": len(deduped)}
