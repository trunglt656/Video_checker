from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
import unicodedata
from typing import Any, Iterable

from .models import DetectionEvidence, TextObservation, TextScanResult


@dataclass(frozen=True)
class TextRiskMatch:
    kind: str
    label: str
    detail: str


DEFAULT_ALLOWED_DOMAINS = [
    "shopee.vn",
    "shopee.com",
    "shopee.co.th",
    "shopee.sg",
    "shopee.ph",
    "shopee.com.my",
    "shp.ee",
    "shope.ee",
]

PHONE_PATTERNS = [
    re.compile(r"(?<!\d)(?:\+?\s*84|0|o)(?:[\s.\-/()]*\d){8,10}(?!\d)", re.IGNORECASE),
    re.compile(r"(?<!\d)\d{3}[\s.\-/()]\d{3}[\s.\-/()]\d{3,4}(?!\d)", re.IGNORECASE),
]
OCR_PHONE_PATTERN = re.compile(
    r"(?<![a-z0-9])(?:\+?\s*84|[0o])(?:[\s.\-/()|]*[0-9oOilI|!]){8,10}(?![a-z0-9])",
    re.IGNORECASE,
)
PHONE_DIGIT_TRANSLATION = str.maketrans(
    {
        "o": "0",
        "O": "0",
        "i": "1",
        "I": "1",
        "l": "1",
        "L": "1",
        "|": "1",
        "!": "1",
    }
)
LONG_NUMBER_PATTERN = re.compile(r"(?<!\d)(?:\d[\s.\-]*){7,20}(?!\d)")

CONTACT_KEYWORDS = [
    "hotline",
    "zalo",
    "whatsapp",
    "telegram",
    "phone",
    "call",
    "sms",
    "inbox",
    "contact",
    "lien he",
    "lien lac",
    "sdt",
    "so dien thoai",
    "so dt",
    "dien thoai",
    "hot line",
    "tel",
    "telephone",
    "mobile",
    "fone",
    "goi ngay",
    "goi dien",
    "nhan tin",
    "tu van",
    "ket ban",
    "messenger",
    "viber",
    "facebook",
    "fanpage",
    "id zalo",
    "zalo id",
    "telegram id",
    "whatsapp id",
]

OFF_PLATFORM_PHRASES = [
    "inbox zalo",
    "ib zalo",
    "nhan tin zalo",
    "nhan tin qua zalo",
    "lien he zalo",
    "ket ban zalo",
    "add zalo",
    "chat zalo",
    "mua qua zalo",
    "goi so",
    "goi vao so",
    "goi hotline",
    "dat qua facebook",
    "dat hang qua facebook",
    "mua qua facebook",
    "nhan tin facebook",
    "inbox facebook",
    "ib facebook",
    "dat qua fanpage",
    "vao fanpage",
    "chuyen khoan truc tiep",
    "thanh toan truc tiep",
    "ck truc tiep",
    "qua whatsapp",
    "qua telegram",
    "lien he whatsapp",
    "lien he telegram",
]

QR_KEYWORDS = [
    "qr",
    "ma qr",
    "quet ma",
    "quet qr",
    "scan qr",
    "qr code",
    "qrcode",
]

BANK_ACCOUNT_KEYWORDS = [
    "stk",
    "so tk",
    "so tai khoan",
    "tai khoan ngan hang",
    "ma ngan hang",
    "ngan hang",
    "chuyen khoan",
    "ck",
]

BANK_NAMES = [
    "vietcombank",
    "vcb",
    "vietinbank",
    "bidv",
    "agribank",
    "techcombank",
    "tcb",
    "mb bank",
    "mbbank",
    "m b bank",
    "acb",
    "sacombank",
    "vpbank",
    "tpbank",
    "vib",
    "ocb",
    "eximbank",
    "hdbank",
    "momo",
    "zalopay",
    "vnpay",
]

ADDRESS_COMPONENT_KEYWORDS = [
    "duong",
    "pho",
    "phuong",
    "quan",
    "huyen",
    "tinh",
    "thanh pho",
    "tp",
    "xa",
    "ap",
    "thon",
    "khu pho",
    "so nha",
]

ADDRESS_STREET_KEYWORDS = [
    "duong",
    "pho",
    "so nha",
    "hem",
    "ngo",
    "street",
    "road",
]

ADDRESS_ADMIN_KEYWORDS = [
    "phuong",
    "quan",
    "huyen",
    "tinh",
    "thanh pho",
    "tp",
    "xa",
    "ap",
    "thon",
    "khu pho",
]

ADDRESS_LABEL_PATTERN = re.compile(
    r"(?<![a-z0-9])(?:dia\s*chi|d\s*/\s*c|dc\s*[:.\-]|address|addr\.?|add\s*[:.\-])",
    re.IGNORECASE,
)

EXTERNAL_DOMAIN_CONTEXT_KEYWORDS = [
    "mua tai",
    "dat tai",
    "dat hang tai",
    "dat mua tai",
    "order tai",
    "vao web",
    "vao website",
    "truy cap",
    "website",
    "link mua",
    "link dat hang",
    "link bio",
    "bio",
    "lien he",
    "inbox",
    "nhan tin",
    "goi hotline",
    "goi ngay",
    "xem tai",
    "tham khao tai",
]

PLATFORM_KEYWORDS = [
    "tiktok",
    "tik tok",
    "douyin",
    "capcut",
    "cap cut",
    "facebook",
    "instagram",
    "youtube",
    "shorts",
    "reels",
    "kwai",
    "kuaishou",
]

PLATFORM_DOMAINS = [
    "tiktok.com",
    "douyin.com",
    "iesdouyin.com",
    "facebook.com",
    "fb.com",
    "m.me",
    "instagram.com",
    "youtube.com",
    "youtu.be",
    "capcut.com",
    "zalo.me",
    "zaloapp.com",
    "kwai.com",
]

WATERMARK_PATTERNS = [
    re.compile(r"\btik\s*tok\b", re.IGNORECASE),
    re.compile(r"\bdouyin\b", re.IGNORECASE),
    re.compile(r"\u6296\u97f3", re.IGNORECASE),
    re.compile(r"tiktok\.com", re.IGNORECASE),
    re.compile(r"douyin\.com", re.IGNORECASE),
]

HANDLE_PATTERN = re.compile(r"(?<!\w)@[\w_.]{3,}", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", re.IGNORECASE)
CONTACT_URL_PATTERN = re.compile(
    r"\b(?:zalo\.me|wa\.me|whatsapp\.com|t\.me|telegram\.me|m\.me|facebook\.com)\S*",
    re.IGNORECASE,
)
SOCIAL_ID_PATTERNS = [
    re.compile(
        r"\b(?:zalo|telegram|whatsapp|facebook|fb|messenger|viber|line)"
        r"\s*(?:id|user(?:name)?|account|acc)?\s*[:#\-]\s*(@?[a-z0-9][a-z0-9_.-]{2,})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:id|user(?:name)?|account|acc)\s*(?:zalo|telegram|whatsapp|facebook|fb)"
        r"\s*[:#\-]?\s*(@?[a-z0-9][a-z0-9_.-]{2,})",
        re.IGNORECASE,
    ),
]
TIKTOK_ID_PATTERNS = [
    re.compile(
        r"\b(?:tik\s*tok|tiktok|douyin)\s*(?:id|user(?:name)?|account|acc|shop)"
        r"\s*[:#\-]?\s*(@?[a-z0-9][a-z0-9_.-]{2,})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:id|user(?:name)?|account|acc)\s*(?:tik\s*tok|tiktok|douyin)"
        r"\s*[:#\-]?\s*(@?[a-z0-9][a-z0-9_.-]{2,})",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:tik\s*tok|tiktok|douyin)\s*[:#\-]\s*(@?[a-z0-9][a-z0-9_.-]{2,})", re.IGNORECASE),
]
DOMAIN_PATTERN = re.compile(
    r"(?<![a-z0-9@])(?:https?://)?(?:www\.)?"
    r"([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    r"(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+)"
    r"(?:/[^\s]*)?",
    re.IGNORECASE,
)


def _repair_mojibake(text: str) -> str:
    try:
        repaired = text.encode("latin1").decode("utf-8")
    except UnicodeError:
        return text
    if repaired.count("Ã") + repaired.count("Â") < text.count("Ã") + text.count("Â"):
        return repaired
    return text


def _fold_accents(text: str) -> str:
    text = _repair_mojibake(text)
    text = text.replace("\u0111", "d").replace("\u0110", "D")
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch)).casefold()


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _normalized_text(text: str) -> str:
    folded = _fold_accents(text)
    folded = re.sub(r"[_|:;,\[\]{}()<>\"]+", " ", folded)
    folded = re.sub(r"\s+", " ", folded)
    return folded.strip()


def _identity_text(text: str) -> str:
    folded = _fold_accents(text)
    folded = re.sub(r"[|;,\[\]{}()<>\"]+", " ", folded)
    folded = re.sub(r"\s+", " ", folded)
    return folded.strip().casefold()


def _compact_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", _normalized_text(text))


def _contains_keyword(normalized_text: str, keyword: str) -> bool:
    normalized_keyword = _normalized_text(keyword)
    escaped = re.escape(normalized_keyword).replace(r"\ ", r"\s+")
    return bool(re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", normalized_text, re.IGNORECASE))


def _find_keyword(normalized_text: str, keywords: Iterable[str]) -> str | None:
    for keyword in keywords:
        if _contains_keyword(normalized_text, keyword):
            return keyword
    return None


def _has_keyword(normalized_text: str, keywords: Iterable[str]) -> bool:
    return _find_keyword(normalized_text, keywords) is not None


def _dedupe_matches(matches: Iterable[TextRiskMatch]) -> list[TextRiskMatch]:
    deduped: list[TextRiskMatch] = []
    seen: set[tuple[str, str]] = set()
    for match in matches:
        key = (match.kind, match.detail.casefold())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(match)
    return deduped


def _allowed_domains(config: dict[str, Any] | None) -> list[str]:
    text_config = (config or {}).get("text_detection", {})
    configured = text_config.get("allowed_domains", DEFAULT_ALLOWED_DOMAINS)
    return [_normalize_domain(str(domain)) for domain in configured if str(domain).strip()]


def _external_domains_require_context(config: dict[str, Any] | None) -> bool:
    text_config = (config or {}).get("text_detection", {})
    return bool(text_config.get("external_domains_require_context", True))


def _normalize_domain(domain: str) -> str:
    value = _fold_accents(domain).strip().strip(".,;:!?)(")
    value = re.sub(r"^https?://", "", value)
    value = value.split("/", 1)[0]
    if value.startswith("www."):
        value = value[4:]
    return value


def _valid_domain(domain: str) -> bool:
    labels = domain.split(".")
    if len(labels) < 2:
        return False
    tld = labels[-1]
    if not (2 <= len(tld) <= 12) or not re.search(r"[a-z]", tld):
        return False
    return any(re.search(r"[a-z]", label) for label in labels[:-1])


def _domain_source_variants(text: str) -> list[str]:
    folded = _fold_accents(text)
    compact_punctuation = re.sub(r"\b(?:dot|cham)\b", ".", folded, flags=re.IGNORECASE)
    compact_punctuation = re.sub(r"\s*([./:])\s*", r"\1", compact_punctuation)
    compact_punctuation = re.sub(r"\bwww\s+", "www.", compact_punctuation, flags=re.IGNORECASE)

    variants = [folded]
    if compact_punctuation != folded:
        variants.append(compact_punctuation)

    has_domain_context = bool(
        re.search(r"\b(?:www|web|website|http|dot|cham)\b|[./]", folded, re.IGNORECASE)
    )
    if has_domain_context:
        spaced_tld = re.sub(
            r"\b([a-z0-9][a-z0-9-]{2,})\s+"
            r"(com|vn|net|org|shop|store|online|site|co|me|io|app|biz|info)\b",
            r"\1.\2",
            compact_punctuation,
            flags=re.IGNORECASE,
        )
        if spaced_tld not in variants:
            variants.append(spaced_tld)

    return variants


def _extract_domains(text: str) -> list[str]:
    domains: list[str] = []
    for source in _domain_source_variants(text):
        for match in DOMAIN_PATTERN.finditer(source):
            domain = _normalize_domain(match.group(1))
            if _valid_domain(domain) and domain not in domains:
                domains.append(domain)
    return domains


def _domain_in_list(domain: str, domain_list: Iterable[str]) -> bool:
    normalized = _normalize_domain(domain)
    for item in domain_list:
        allowed = _normalize_domain(item)
        if normalized == allowed or normalized.endswith(f".{allowed}"):
            return True
    return False


def _phone_digits(value: str) -> str:
    repaired = _repair_mojibake(value).translate(PHONE_DIGIT_TRANSLATION)
    return re.sub(r"\D", "", repaired)


def _looks_like_vietnam_phone(value: str) -> bool:
    digits = _phone_digits(value)
    if digits.startswith("84") and len(digits) in {11, 12}:
        local = f"0{digits[2:]}"
    elif digits.startswith("0"):
        local = digits
    else:
        return False

    if len(local) == 10 and local[:2] in {"03", "05", "07", "08", "09"}:
        return True
    if len(local) in {10, 11} and local.startswith("02"):
        return True
    return False


def _phone_matches(text: str) -> list[str]:
    candidates = [
        _repair_mojibake(text),
        _normalized_text(text),
        _repair_mojibake(text).translate(PHONE_DIGIT_TRANSLATION),
        _normalized_text(text).translate(PHONE_DIGIT_TRANSLATION),
    ]
    matches: list[str] = []
    for candidate in candidates:
        for pattern in [*PHONE_PATTERNS, OCR_PHONE_PATTERN]:
            for match in pattern.finditer(candidate):
                value = _clean_text(match.group(0))
                if _looks_like_vietnam_phone(value) and value not in matches:
                    matches.append(value)
    return matches


def _long_number_matches(text: str) -> list[str]:
    numbers: list[str] = []
    for match in LONG_NUMBER_PATTERN.finditer(text):
        value = _clean_text(match.group(0))
        digits = re.sub(r"\D", "", value)
        if 7 <= len(digits) <= 20 and value not in numbers:
            numbers.append(value)
    return numbers


def _valid_social_id(value: str) -> bool:
    normalized = value.strip().strip(".,;:!?)(").casefold()
    if len(normalized) < 3:
        return False
    if normalized in {
        "id",
        "user",
        "username",
        "account",
        "acc",
        "shop",
        "tiktok",
        "douyin",
        "zalo",
        "facebook",
        "telegram",
        "whatsapp",
    }:
        return False
    return bool(re.search(r"[a-z0-9]", normalized))


def _social_id_matches(text: str) -> list[str]:
    source = _identity_text(EMAIL_PATTERN.sub(" ", text))
    matches: list[str] = []
    for pattern in SOCIAL_ID_PATTERNS:
        for match in pattern.finditer(source):
            value = match.group(1).strip()
            if _valid_social_id(value) and value not in matches:
                matches.append(value)
    return matches


def _tiktok_id_matches(text: str) -> list[str]:
    source = _identity_text(EMAIL_PATTERN.sub(" ", text))
    matches: list[str] = []
    for pattern in TIKTOK_ID_PATTERNS:
        for match in pattern.finditer(source):
            value = match.group(1).strip()
            if _valid_social_id(value) and value not in matches:
                matches.append(value)
    return matches


def _address_matches(text: str) -> list[str]:
    folded = _fold_accents(text).casefold()
    normalized = _normalized_text(text)
    matches: list[str] = []

    label_match = ADDRESS_LABEL_PATTERN.search(folded)
    if label_match:
        matches.append(_clean_text(label_match.group(0)))

    street_hits = {keyword for keyword in ADDRESS_STREET_KEYWORDS if _contains_keyword(normalized, keyword)}
    admin_hits = {keyword for keyword in ADDRESS_ADMIN_KEYWORDS if _contains_keyword(normalized, keyword)}
    has_street_number = bool(re.search(r"(?<!\d)\d{1,5}[a-z]?(?!\d)", normalized))
    if has_street_number and street_hits and admin_hits:
        detail = ", ".join(sorted([*street_hits, *admin_hits])[:4])
        if detail not in matches:
            matches.append(detail)

    return matches


def _has_external_domain_context(normalized_text: str) -> bool:
    if _has_keyword(normalized_text, EXTERNAL_DOMAIN_CONTEXT_KEYWORDS):
        return True
    return bool(
        re.search(
            r"(?<![a-z0-9])(?:mua|dat|order|link|web|website|bio)\s+(?:tai|qua|o|tren)",
            normalized_text,
            re.IGNORECASE,
        )
    )


def _evidence_text(label: str, detail: str, text: str) -> str:
    snippet = _clean_text(text)
    if len(snippet) > 320:
        snippet = f"{snippet[:317]}..."
    if detail and detail.casefold() not in snippet.casefold():
        return f"{label}: {detail} | OCR: {snippet}"
    return f"{label}: {snippet}"


def _contact_matches(text: str, config: dict[str, Any] | None = None) -> list[TextRiskMatch]:
    normalized = _normalized_text(text)
    compact = _compact_text(text)
    matches: list[TextRiskMatch] = []

    for phone in _phone_matches(text):
        matches.append(TextRiskMatch("contact_phone", "Phone/contact number", phone))

    for email in EMAIL_PATTERN.findall(_repair_mojibake(text)):
        matches.append(TextRiskMatch("contact_email", "Email/contact address", email))

    for social_id in _social_id_matches(text):
        matches.append(TextRiskMatch("contact_social_id", "Social/contact ID", social_id))

    keyword = _find_keyword(normalized, CONTACT_KEYWORDS)
    if keyword:
        matches.append(TextRiskMatch("contact_keyword", "Contact keyword", keyword))

    phrase = _find_keyword(normalized, OFF_PLATFORM_PHRASES)
    if phrase:
        matches.append(TextRiskMatch("off_platform_navigation", "Off-platform direction", phrase))

    qr_keyword = _find_keyword(normalized, QR_KEYWORDS)
    if qr_keyword or "qrcode" in compact:
        matches.append(TextRiskMatch("qr_code_text", "QR code text", qr_keyword or "qrcode"))

    bank_keyword = _find_keyword(normalized, BANK_ACCOUNT_KEYWORDS)
    bank_name = _find_keyword(normalized, BANK_NAMES)
    long_numbers = _long_number_matches(normalized)
    if bank_keyword:
        detail = bank_keyword
        if long_numbers:
            detail = f"{bank_keyword}: {long_numbers[0]}"
        matches.append(TextRiskMatch("bank_account", "Bank/account information", detail))
    elif bank_name and long_numbers:
        matches.append(
            TextRiskMatch("bank_account", "Bank/account information", f"{bank_name}: {long_numbers[0]}")
        )

    for address in _address_matches(text):
        matches.append(TextRiskMatch("contact_address", "Address/contact location", address))

    allowed_domains = _allowed_domains(config)
    generic_domains_need_context = _external_domains_require_context(config)
    has_domain_context = _has_external_domain_context(normalized)
    for domain in _extract_domains(text):
        if _domain_in_list(domain, allowed_domains):
            continue
        if _domain_in_list(domain, PLATFORM_DOMAINS) or CONTACT_URL_PATTERN.search(domain):
            matches.append(TextRiskMatch("off_platform_url", "Off-platform URL", domain))
        elif not generic_domains_need_context or has_domain_context:
            matches.append(TextRiskMatch("external_website", "External website outside Shopee", domain))

    if any(CONTACT_URL_PATTERN.search(source) for source in _domain_source_variants(text)):
        matches.append(TextRiskMatch("off_platform_url", "Off-platform URL", "contact/social link"))

    return _dedupe_matches(matches)


def _contains_contact(text: str) -> bool:
    return bool(_contact_matches(text))


def _watermark_matches(text: str) -> list[TextRiskMatch]:
    matches: list[TextRiskMatch] = []
    normalized = _normalized_text(text)
    compact = _compact_text(text)

    if any(pattern.search(text) or pattern.search(normalized) for pattern in WATERMARK_PATTERNS):
        matches.append(TextRiskMatch("watermark_text", "TikTok/Douyin watermark text", "tiktok/douyin"))
    if "tiktok" in compact or "douyin" in compact:
        matches.append(TextRiskMatch("watermark_text", "TikTok/Douyin watermark text", "tiktok/douyin"))

    platform = _find_keyword(normalized, PLATFORM_KEYWORDS)
    if platform:
        matches.append(TextRiskMatch("platform_text", "Other platform/logo text", platform))

    for domain in _extract_domains(text):
        if _domain_in_list(domain, PLATFORM_DOMAINS):
            matches.append(TextRiskMatch("platform_url", "Platform URL", domain))

    for tiktok_id in _tiktok_id_matches(text):
        matches.append(TextRiskMatch("watermark_tiktok_id", "TikTok/Douyin username/ID", tiktok_id))

    handle_source = EMAIL_PATTERN.sub(" ", _repair_mojibake(text))
    handle = HANDLE_PATTERN.search(handle_source)
    if handle:
        matches.append(TextRiskMatch("watermark_handle", "Visible username/handle", handle.group(0)))

    return _dedupe_matches(matches)


def _contains_watermark(text: str) -> bool:
    if _watermark_matches(text):
        return True
    folded = _fold_accents(text)
    if "tiktok" in folded.replace(" ", "") or "douyin" in folded:
        return True
    return bool(HANDLE_PATTERN.search(EMAIL_PATTERN.sub(" ", text)))


def _add_evidence(
    target: list[DetectionEvidence],
    seen: set[tuple[str, int, str]],
    match: TextRiskMatch,
    observation: TextObservation,
    text: str,
) -> None:
    key = (match.kind, observation.frame_index, match.detail.casefold())
    if key in seen:
        return
    seen.add(key)
    target.append(
        DetectionEvidence(
            kind=match.kind,
            frame_index=observation.frame_index,
            timestamp_sec=observation.timestamp_sec,
            text=_evidence_text(match.label, match.detail, text),
            confidence=observation.confidence,
        )
    )


def analyze_text_observations(
    observations: Iterable[TextObservation],
    ocr_available: bool,
    ocr_engine: str,
    config: dict[str, Any] | None = None,
) -> TextScanResult:
    watermark: list[DetectionEvidence] = []
    contact: list[DetectionEvidence] = []
    normalized_observations: list[TextObservation] = []
    watermark_seen: set[tuple[str, int, str]] = set()
    contact_seen: set[tuple[str, int, str]] = set()
    by_frame: dict[int, list[TextObservation]] = defaultdict(list)

    for observation in observations:
        text = _clean_text(observation.text)
        if not text:
            continue

        normalized = TextObservation(
            frame_index=observation.frame_index,
            timestamp_sec=observation.timestamp_sec,
            text=text,
            confidence=observation.confidence,
        )
        normalized_observations.append(normalized)
        by_frame[normalized.frame_index].append(normalized)

        for match in _watermark_matches(text):
            _add_evidence(watermark, watermark_seen, match, normalized, text)

        for match in _contact_matches(text, config):
            _add_evidence(contact, contact_seen, match, normalized, text)

    for frame_observations in by_frame.values():
        if len(frame_observations) < 2:
            continue
        combined_text = " | ".join(item.text for item in frame_observations)
        confidence_values = [item.confidence for item in frame_observations if item.confidence is not None]
        combined = TextObservation(
            frame_index=frame_observations[0].frame_index,
            timestamp_sec=frame_observations[0].timestamp_sec,
            text=combined_text,
            confidence=max(confidence_values) if confidence_values else None,
        )
        for match in _watermark_matches(combined_text):
            _add_evidence(watermark, watermark_seen, match, combined, combined_text)
        for match in _contact_matches(combined_text, config):
            _add_evidence(contact, contact_seen, match, combined, combined_text)

    return TextScanResult(
        ocr_available=ocr_available,
        ocr_engine=ocr_engine,
        watermark_detected=bool(watermark),
        contact_detected=bool(contact),
        watermark_evidence=watermark,
        contact_evidence=contact,
        observations=normalized_observations,
    )
