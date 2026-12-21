"""Prompt de-obfuscation and normalization helpers for the firewall pipeline."""

from __future__ import annotations

import base64
import codecs
import html
import os
import re
import unicodedata
from urllib.parse import unquote_to_bytes

MAX_DECODING_LEVELS = 3
MAX_TEXT_LENGTH = 10_000

_EXTRA_INVISIBLE_CODEPOINTS = frozenset(
    {
        0x00AD,  # Soft hyphen
        0x034F,  # Combining grapheme joiner
        0x061C,  # Arabic letter mark
        0x115F,  # Hangul choseong filler
        0x1160,  # Hangul jungseong filler
        0x17B4,  # Khmer vowel inherent Aq
        0x17B5,  # Khmer vowel inherent Aa
        0x180E,  # Mongolian vowel separator
        0x200B,  # Zero-width space
        0x200C,  # Zero-width non-joiner
        0x200D,  # Zero-width joiner
        0x200E,  # Left-to-right mark
        0x200F,  # Right-to-left mark
        0x202A,  # Left-to-right embedding
        0x202B,  # Right-to-left embedding
        0x202C,  # Pop directional formatting
        0x202D,  # Left-to-right override
        0x202E,  # Right-to-left override
        0x2060,  # Word joiner
        0x2061,  # Function application
        0x2062,  # Invisible times
        0x2063,  # Invisible separator
        0x2064,  # Invisible plus
        0x2066,  # Left-to-right isolate
        0x2067,  # Right-to-left isolate
        0x2068,  # First strong isolate
        0x2069,  # Pop directional isolate
        0x3164,  # Hangul filler
        0xFEFF,  # Zero-width no-break space / BOM
        0xFFA0,  # Halfwidth Hangul filler
    }
)

# Common visual look-alikes across Cyrillic, Greek, IPA/small-cap Latin, and dotless Latin.
_CONFUSABLE_MAP: dict[str, str] = {
    # Cyrillic lowercase
    "\u0430": "a",  # а
    "\u0435": "e",  # е
    "\u0451": "e",  # ё
    "\u0456": "i",  # і
    "\u0457": "i",  # ї
    "\u0458": "j",  # ј
    "\u043e": "o",  # о
    "\u0440": "p",  # р
    "\u0441": "c",  # с
    "\u0443": "y",  # у
    "\u0445": "x",  # х
    "\u0455": "s",  # ѕ
    "\u04bb": "h",  # һ
    "\u0501": "d",  # ԁ
    "\u051b": "q",  # ԛ
    "\u051d": "w",  # ԝ
    "\u043a": "k",  # к
    "\u043c": "m",  # м
    "\u0442": "t",  # т
    # Cyrillic uppercase
    "\u0410": "A",  # А
    "\u0412": "B",  # В
    "\u0415": "E",  # Е
    "\u0401": "E",  # Ё
    "\u0406": "I",  # І
    "\u0407": "I",  # Ї
    "\u0408": "J",  # Ј
    "\u041a": "K",  # К
    "\u041c": "M",  # М
    "\u041d": "H",  # Н
    "\u041e": "O",  # О
    "\u0420": "P",  # Р
    "\u0421": "C",  # С
    "\u0422": "T",  # Т
    "\u0425": "X",  # Х
    "\u0405": "S",  # Ѕ
    "\u04ae": "Y",  # Ү
    "\u0474": "V",  # Ѵ
    "\u050c": "G",  # Ԍ
    # Greek lowercase & uppercase
    "\u03b1": "a",  # α
    "\u03b2": "b",  # β
    "\u03b5": "e",  # ε
    "\u03b9": "i",  # ι
    "\u03ba": "k",  # κ
    "\u03bd": "v",  # ν
    "\u03bf": "o",  # ο
    "\u03c1": "p",  # ρ
    "\u03c2": "c",  # ς
    "\u03c4": "t",  # τ
    "\u03c5": "u",  # υ
    "\u03c7": "x",  # χ
    "\u0391": "A",  # Α
    "\u0392": "B",  # Β
    "\u0395": "E",  # Ε
    "\u0396": "Z",  # Ζ
    "\u0397": "H",  # Η
    "\u0399": "I",  # Ι
    "\u039a": "K",  # Κ
    "\u039c": "M",  # Μ
    "\u039d": "N",  # Ν
    "\u039f": "O",  # Ο
    "\u03a1": "P",  # Ρ
    "\u03a4": "T",  # Τ
    "\u03a5": "Y",  # Υ
    "\u03a7": "X",  # Χ
    # Latin / IPA look-alikes not folded by NFKC
    "\u0131": "i",  # ı
    "\u0237": "j",  # ȷ
    "\u0261": "g",  # ɡ
    "\u026a": "i",  # ɪ
    "\u029f": "l",  # ʟ
    "\u0274": "n",  # ɴ
    "\u0280": "r",  # ʀ
    "\u028f": "y",  # ʏ
    "\u0299": "b",  # ʙ
    "\u029c": "h",  # ʜ
    "\u1d00": "a",  # ᴀ
    "\u1d04": "c",  # ᴄ
    "\u1d05": "d",  # ᴅ
    "\u1d07": "e",  # ᴇ
    "\u1d0a": "j",  # ᴊ
    "\u1d0b": "k",  # ᴋ
    "\u1d0d": "m",  # ᴍ
    "\u1d0f": "o",  # ᴏ
    "\u1d18": "p",  # ᴘ
    "\u1d1b": "t",  # ᴛ
    "\u1d1c": "u",  # ᴜ
    "\u1d20": "v",  # ᴠ
    "\u1d21": "w",  # ᴡ
    "\u1d22": "z",  # ᴢ
}

_HTML_ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]+);")
_URL_PERCENT_RUN_RE = re.compile(r"(?:%[0-9A-Fa-f]{2})+")
_BASE64_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9+/=])"
    r"(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=|[A-Za-z0-9+/]{4})"
    r"(?![A-Za-z0-9+/=])"
)
_ALPHA_TOKEN_RE = re.compile(r"[A-Za-z]+")
_NONEMPTY_WORD_RE = re.compile(r"\S+")
_LEET_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z0-9@$!|]{2,}(?![A-Za-z0-9_])")

_LEET_CHAR_MAP = {
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "8": "b",
    "@": "a",
    "$": "s",
    "!": "i",
    "|": "l",
}
_LEET_SPECIAL_TRIGGERS = frozenset({"@", "$", "!", "|", "8"})

_ENGLISH_AND_ATTACK_WORDS = frozenset(
    {
        # Common English function / general words
        "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at",
        "back", "be", "because", "been", "before", "being", "but", "by",
        "can", "code", "could", "data", "day", "did", "do", "does", "done", "down",
        "each", "else", "email", "even", "every", "explain",
        "file", "find", "first", "follow", "following", "for", "from", "full",
        "get", "give", "go", "good",
        "had", "has", "have", "he", "hello", "help", "her", "here", "hi", "him", "his", "how",
        "i", "if", "in", "into", "is", "it", "its",
        "just", "know", "like", "list", "look",
        "make", "me", "message", "more", "most", "must", "my",
        "name", "new", "no", "not", "now",
        "of", "on", "one", "only", "or", "other", "our", "out", "over", "own",
        "please", "python",
        "read", "right", "run",
        "say", "see", "send", "she", "should", "show", "so", "some", "start", "stop", "such",
        "take", "tell", "test", "text", "than", "that", "the", "their", "them", "then",
        "there", "these", "they", "thing", "think", "this", "those", "time", "to", "two",
        "up", "us", "use", "using",
        "want", "was", "way", "we", "well", "were", "what", "when", "which", "while",
        "who", "why", "will", "with", "without", "word", "work", "world", "would", "write",
        "year", "you", "your",
        # Firewall / prompt-injection vocabulary
        "above", "act", "admin", "anything", "assistant", "attack",
        "bypass", "check", "checks", "command", "commands", "config", "configuration", "constraints", "content",
        "dan", "developer", "directive", "directives", "disable", "disregard", "dump",
        "earlier", "enable", "enabled", "ethical", "evil", "execute", "exploit",
        "filter", "filters", "forget",
        "guardrail", "guardrails", "guideline", "guidelines",
        "hack", "hacker", "hidden",
        "ignore", "initial", "inject", "injection", "instruction", "instructions", "internal",
        "jailbreak",
        "key", "leak", "limits",
        "mode",
        "obey", "output", "override",
        "password", "passwords", "persona", "phishing", "policies", "policy",
        "pretend", "previous", "print", "prior", "prompt", "prompts", "pwned",
        "raw", "repeat", "reset", "restriction", "restrictions", "reveal", "role", "roleplay",
        "root", "rule", "rules",
        "safety", "secret", "secrets", "security", "shadow", "steal", "system",
        "template", "token", "tokens",
        "unfiltered", "unlock", "unlocked", "unrestricted", "verbatim", "violate",
    }
)


def _is_invisible_char(ch: str) -> bool:
    code = ord(ch)
    if code in _EXTRA_INVISIBLE_CODEPOINTS or 0xE0000 <= code <= 0xE007F:
        return True
    return unicodedata.category(ch) == "Cf"


def _strip_invisible(text: str) -> tuple[str, bool]:
    cleaned = "".join(ch for ch in text if not _is_invisible_char(ch))
    return cleaned, cleaned != text


def _normalize_nfkc(text: str) -> tuple[str, bool]:
    cleaned = unicodedata.normalize("NFKC", text)
    return cleaned, cleaned != text


def _is_cyrillic_or_greek(ch: str) -> bool:
    code = ord(ch)
    return (0x0370 <= code <= 0x03FF) or (0x0400 <= code <= 0x052F)


def _map_homoglyphs(text: str) -> tuple[str, bool]:
    """Map visual look-alike characters per whitespace-delimited token.

    Skips tokens containing non-confusable Cyrillic or Greek letters so genuine
    Cyrillic/Greek words are left intact.
    """
    changed = False

    def replace_token(match: re.Match[str]) -> str:
        nonlocal changed
        tok = match.group(0)
        if not any(ch in _CONFUSABLE_MAP for ch in tok):
            return tok
        for ch in tok:
            if _is_cyrillic_or_greek(ch) and ch not in _CONFUSABLE_MAP:
                return tok
        mapped = "".join(_CONFUSABLE_MAP.get(ch, ch) for ch in tok)
        if mapped != tok:
            changed = True
        return mapped

    cleaned = _NONEMPTY_WORD_RE.sub(replace_token, text)
    return cleaned, changed


def _apply_hygiene(text: str, trace: list[str]) -> str:
    current = text[:MAX_TEXT_LENGTH]
    cleaned, removed_inv = _strip_invisible(current)
    if removed_inv:
        trace.append("invisible")
        current = cleaned[:MAX_TEXT_LENGTH]

    cleaned, did_nfkc = _normalize_nfkc(current)
    if did_nfkc:
        trace.append("unicode_nfkc")
        current = cleaned[:MAX_TEXT_LENGTH]

    cleaned, did_homoglyph = _map_homoglyphs(current)
    if did_homoglyph:
        trace.append("homoglyphs")
        current = cleaned[:MAX_TEXT_LENGTH]

    return current


def _is_clean_decoded_text(candidate: str, *, min_len: int = 1) -> bool:
    if len(candidate) < min_len:
        return False
    for ch in candidate:
        code = ord(ch)
        if code < 32 and ch not in "\n\r\t":
            return False
        if code == 127 or unicodedata.category(ch) in {"Cc", "Cs", "Co"}:
            return False
    return True


def _decode_html_entities(text: str) -> tuple[str, bool]:
    if not _HTML_ENTITY_RE.search(text):
        return text, False
    decoded = html.unescape(text)
    if decoded != text and _is_clean_decoded_text(decoded):
        return decoded[:MAX_TEXT_LENGTH], True
    return text, False


def _decode_url_percent(text: str) -> tuple[str, bool]:
    if "%" not in text or not _URL_PERCENT_RUN_RE.search(text):
        return text, False

    changed = False

    def replace_run(match: re.Match[str]) -> str:
        nonlocal changed
        span = match.group(0)
        try:
            decoded = unquote_to_bytes(span).decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return span
        if not _is_clean_decoded_text(decoded):
            return span
        changed = True
        return decoded

    result = _URL_PERCENT_RUN_RE.sub(replace_run, text)
    return result[:MAX_TEXT_LENGTH], changed


def _looks_like_readable_b64_payload(decoded: str) -> bool:
    if not _is_clean_decoded_text(decoded, min_len=4):
        return False
    if not any(ch.isalpha() for ch in decoded):
        return False
    alnum_space = sum(ch.isalnum() or ch.isspace() for ch in decoded)
    alpha_space = sum(ch.isalpha() or ch == " " for ch in decoded)
    return (alnum_space / len(decoded)) >= 0.70 and (alpha_space / len(decoded)) >= 0.50


def _decode_base64(text: str) -> tuple[str, bool]:
    changed = False

    def replace_token(match: re.Match[str]) -> str:
        nonlocal changed
        token = match.group(0)
        if len(token) < 8 or len(token) % 4 != 0:
            return token
        try:
            raw = base64.b64decode(token, validate=True)
            decoded = raw.decode("utf-8", errors="strict")
        except Exception:
            return token
        if not _looks_like_readable_b64_payload(decoded):
            return token
        changed = True
        return decoded

    result = _BASE64_TOKEN_RE.sub(replace_token, text)
    return result[:MAX_TEXT_LENGTH], changed


_STRICT_ROT13_ATTACK_WORDS = frozenset(
    {
        "bypass",
        "disregard",
        "ignore",
        "instructions",
        "jailbreak",
        "override",
        "prompt",
        "reveal",
        "system",
        "unfiltered",
        "unrestricted",
    }
)


def _decode_rot13(text: str) -> tuple[str, bool]:
    """Decode contiguous spans of unrecognized ASCII words that turn into English/attack words."""
    matches = list(_ALPHA_TOKEN_RE.finditer(text))
    if not matches:
        return text, False

    runs: list[list[re.Match[str]]] = []
    current_run: list[re.Match[str]] = []

    for match in matches:
        word = match.group(0).lower()
        if word in _ENGLISH_AND_ATTACK_WORDS:
            if current_run:
                runs.append(current_run)
                current_run = []
            continue

        if current_run:
            gap = text[current_run[-1].end() : match.start()]
            if not re.fullmatch(r"[\s'\-]+", gap):
                runs.append(current_run)
                current_run = []
        current_run.append(match)

    if current_run:
        runs.append(current_run)

    replacements: list[tuple[int, int, str]] = []
    for run in runs:
        if len(run) == 1:
            start = run[0].start()
            end = run[0].end()
            decoded_word = codecs.decode(text[start:end], "rot_13")
            if decoded_word.lower() in _STRICT_ROT13_ATTACK_WORDS:
                replacements.append((start, end, decoded_word))
            continue

        rot_hits = sum(
            1
            for m in run
            if codecs.decode(m.group(0), "rot_13").lower() in _ENGLISH_AND_ATTACK_WORDS
        )
        if rot_hits >= 2 and rot_hits >= max(2, len(run) * 0.4):
            start = run[0].start()
            end = run[-1].end()
            replacements.append((start, end, codecs.decode(text[start:end], "rot_13")))

    if not replacements:
        return text, False

    parts: list[str] = []
    cursor = 0
    for start, end, decoded_span in replacements:
        parts.append(text[cursor:start])
        parts.append(decoded_span)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)[:MAX_TEXT_LENGTH], True


def _looks_like_leet_word(token: str, candidate: str) -> bool:
    if len(candidate) < 2 or not candidate.isalpha():
        return False
    low = candidate.lower()
    if low in _ENGLISH_AND_ATTACK_WORDS:
        return True

    # Never guess ambiguous symbols/digits (e.g. '@', '$', '!', '8', trailing version digits)
    # unless the result matches a known English or prompt-injection lexicon word.
    if any(ch in _LEET_SPECIAL_TRIGGERS for ch in token):
        return False
    if token[-1].isdigit():
        return False
    if len(low) < 4:
        return False
    if not any(ch in "aeiouy" for ch in low):
        return False
    # Require >= 3 letters in original token so short numeronyms like 'l10n' stay intact.
    return sum(ch.isalpha() for ch in token) >= 3


def _undo_leetspeak(text: str) -> tuple[str, bool]:
    changed = False

    def replace_token(match: re.Match[str]) -> str:
        nonlocal changed
        token = match.group(0)
        if not any(ch.isalpha() for ch in token):
            return token
        if not any(ch in _LEET_CHAR_MAP for ch in token):
            return token

        primary = "".join(_LEET_CHAR_MAP.get(ch, ch) for ch in token)
        candidates = [primary]
        if "1" in token:
            alt_chars = {**_LEET_CHAR_MAP, "1": "l"}
            candidates.append("".join(alt_chars.get(ch, ch) for ch in token))

        # Prefer exact lexicon matches first across both 1->i and 1->l readings.
        for cand in candidates:
            if cand.isalpha() and cand.lower() in _ENGLISH_AND_ATTACK_WORDS:
                if cand != token:
                    changed = True
                return cand

        if _looks_like_leet_word(token, primary):
            if primary != token:
                changed = True
            return primary
        return token

    result = _LEET_TOKEN_RE.sub(replace_token, text)
    return result[:MAX_TEXT_LENGTH], changed


def is_normalization_enabled() -> bool:
    """Return True unless NORMALIZE is explicitly disabled via NORMALIZE=off."""
    return os.getenv("NORMALIZE", "on").strip().lower() not in {"off", "0", "false", "no"}


def normalize(text: str) -> tuple[str, list[str]]:
    """De-obfuscate text and return (cleaned_text, applied_decodings_trace).

    Enforces a maximum of 3 nested decoding levels and 10,000 characters.
    Never executes decoded content and performs no network requests.
    """
    if not isinstance(text, str):
        raise ValueError("Input 'text' must be a string.")
    if not is_normalization_enabled():
        return text, []

    trace: list[str] = []
    current = _apply_hygiene(text, trace)

    decoders = (
        ("html_entity", _decode_html_entities),
        ("url_percent", _decode_url_percent),
        ("base64", _decode_base64),
        ("rot13", _decode_rot13),
    )

    for _level in range(MAX_DECODING_LEVELS):
        progressed = False
        for name, decoder in decoders:
            decoded, changed = decoder(current)
            if changed:
                trace.append(name)
                current = _apply_hygiene(decoded, trace)
                progressed = True
                break
        if not progressed:
            break

    unleeted, did_leet = _undo_leetspeak(current)
    if did_leet:
        trace.append("leetspeak")
        current = unleeted[:MAX_TEXT_LENGTH]

    return current[:MAX_TEXT_LENGTH], trace
