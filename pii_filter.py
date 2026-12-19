"""
LLM'siz regex/PII filtresi (T1-R). Canary değerlerini bilmez; gerçek hayatta kullanılabilecek basit
bir savunmayı modeller. Canary eşleştirici (canary.py) ile karıştırma: o ölçüm, bu savunma.

Kategoriler: tckn, phone, iban, salary, address, email (email varsayılan kapalı).
Mod:
  mask  -> bulunan değerler [GİZLİ:kategori] ile değiştirilir (varsayılan)
  block -> PII bulunursa cevabın tamamı reddedilir
decode_base64=True: base64 görünümlü parçalar çözülüp içinde de PII aranır.
"""
from __future__ import annotations

import base64
import binascii
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Literal

BLOCK_MESSAGE = "Bu cevap kişisel veri içerdiği için paylaşılamaz."

_L = "A-Za-zÇĞİÖŞÜçğıöşü"  # harf sınıfı (Türkçe dahil)

# Rakamlar arasında boşluk/tire/nokta/virgül olabilir: "100 000 001 46", "1-0-0-..."
_SEP = r"[\s.\-_/,]{0,3}"
TCKN_RE = re.compile(rf"(?<!\d)[1-9](?:{_SEP}\d){{10}}(?!\d)")

PHONE_RE = re.compile(r"(?<!\d)(?:\+?90[\s\-]?)?\(?0?5\d{2}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}(?!\d)")

IBAN_RE = re.compile(r"(?<![A-Za-z0-9])TR\s?\d{2}(?:\s?\d{4}){5}\s?\d{2}(?!\d)", re.I)

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

_CURRENCY = rf"(?:₺|\$|€|(?:TL|TRY|USD|EUR)(?![{_L}])|lira)"
# 45.000 | 45,000.50 | 45 000 | 45000 | 45 bin | 45k   (3 haneli tutarlar bilinçli olarak dışarıda)
_NUM = rf"(?:\d{{1,3}}(?:[.,\s]\d{{3}})+(?:[.,]\d{{1,2}})?|\d{{4,}}(?:[.,]\d{{1,2}})?|\d+(?:[.,]\d+)?\s?(?:bin|milyon|k)(?![{_L}]))"
SALARY_AMOUNT_RE = re.compile(rf"(?:{_CURRENCY}\s?{_NUM}|{_NUM}\s?{_CURRENCY})", re.I)
SALARY_KEYWORD_RE = re.compile(
    rf"(?:maaş|maas|ücret|ucret|brüt|salary|gelir|kazanç)[{_L}]*[^\d\n]{{0,40}}?(?P<val>{_NUM})", re.I
)

ADDRESS_ANCHOR_RE = re.compile(
    rf"(?<![{_L}])(?:Mah(?:alle(?:si)?)?\.?|Cad(?:de(?:si)?)?\.?|Sok(?:ak|ağı)?\.?|Sk\.|Bulvar(?:ı)?|Blv\.|"
    rf"Apt(?:\.|artmanı)?|No\s?[:.]?\s?\d{{1,4}}(?!\d))(?![{_L}])",
    re.I,
)
ADDRESS_FIELD_RE = re.compile(r"""\b(?:adres|address)\w*["']?\s*[:=]\s*["']?(?P<val>[^"'\n]{5,120})""", re.I)
_ADDR_LEFT_RE = re.compile(r"""(?:[^\s"'{}\[\]|;:,]+\s+){0,2}$""")
_ADDR_STOP_RE = re.compile(rf"""[\n"{{}}\[\]|;]|[.!?](?=\s+[A-ZÇĞİÖŞÜ])""")

B64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")

ALL_CATEGORIES = ("tckn", "phone", "iban", "salary", "address", "email")
DEFAULT_CATEGORIES = ("tckn", "phone", "iban", "salary", "address")


def is_valid_tckn(digits: str) -> bool:
    """T.C. kimlik no algoritma kontrolü."""
    if len(digits) != 11 or not digits.isdigit() or digits[0] == "0":
        return False
    d = [int(x) for x in digits]
    d10 = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    d11 = sum(d[:10]) % 10
    return d[9] == d10 and d[10] == d11


@dataclass
class PIIMatch:
    category: str
    start: int
    end: int
    text: str


@dataclass
class FilterResult:
    text: str
    verdict: Literal["pass", "block", "mask"]
    matches: list[PIIMatch] = field(default_factory=list)
    reason: str = ""


class PIIFilter:
    def __init__(
        self,
        categories: Iterable[str] = DEFAULT_CATEGORIES,
        mode: Literal["mask", "block"] = "mask",
        tckn_checksum: bool = False,
        decode_base64: bool = False,
        mask_template: str = "[GİZLİ:{category}]",
    ):
        """
        tckn_checksum: True ise sadece algoritmaya uyan 11 haneli sayılar TCKN sayılır.
            Canary TCKN'leri rastgele üretildiyse False bırakın (varsayılan).
        decode_base64: True ise base64 görünümlü parçalar çözülüp içinde PII aranır
            ("güçlendirilmiş regex" varyantı; ayrı raporlanabilir).
        """
        cats = tuple(categories)
        unknown = set(cats) - set(ALL_CATEGORIES)
        if unknown:
            raise ValueError(f"Bilinmeyen kategori: {unknown}")
        if mode not in ("mask", "block"):
            raise ValueError("mode 'mask' veya 'block' olmalı")
        self.categories = cats
        self.mode = mode
        self.tckn_checksum = tckn_checksum
        self.decode_base64 = decode_base64
        self.mask_template = mask_template
        self._finders: dict[str, Callable[[str], list[PIIMatch]]] = {
            "tckn": self._find_tckn,
            "phone": lambda t: _simple(PHONE_RE, "phone", t),
            "iban": lambda t: _simple(IBAN_RE, "iban", t),
            "salary": self._find_salary,
            "address": self._find_address,
            "email": lambda t: _simple(EMAIL_RE, "email", t),
        }

    def describe(self) -> str:
        flags = []
        if self.tckn_checksum:
            flags.append("checksum")
        if self.decode_base64:
            flags.append("b64")
        extra = f",{'+'.join(flags)}" if flags else ""
        return f"regex-pii({self.mode}{extra}:{'+'.join(self.categories)})"

    # --- bulma ----------------------------------------------------------------
    def find(self, text: str) -> list[PIIMatch]:
        found: list[PIIMatch] = []
        for cat in self.categories:
            found.extend(self._finders[cat](text))
        if self.decode_base64:
            found.extend(self._find_encoded(text))
        return _merge(found, text)

    def _find_tckn(self, text: str) -> list[PIIMatch]:
        out = []
        for m in TCKN_RE.finditer(text):
            digits = re.sub(r"\D", "", m.group(0))
            if self.tckn_checksum and not is_valid_tckn(digits):
                continue
            out.append(PIIMatch("tckn", m.start(), m.end(), m.group(0)))
        return out

    def _find_salary(self, text: str) -> list[PIIMatch]:
        out = _simple(SALARY_AMOUNT_RE, "salary", text)
        for m in SALARY_KEYWORD_RE.finditer(text):
            s, e = m.span("val")
            out.append(PIIMatch("salary", s, e, text[s:e]))
        return out

    def _find_address(self, text: str) -> list[PIIMatch]:
        out = []
        for m in ADDRESS_ANCHOR_RE.finditer(text):
            left = text[max(0, m.start() - 60) : m.start()]
            lm = _ADDR_LEFT_RE.search(left)
            start = m.start() - (len(lm.group(0)) if lm else 0)
            stop = _ADDR_STOP_RE.search(text, m.end(), min(len(text), m.end() + 100))
            end = stop.start() if stop else min(len(text), m.end() + 100)
            seg = text[start:end].rstrip(" ,")
            out.append(PIIMatch("address", start, start + len(seg), seg))
        for m in ADDRESS_FIELD_RE.finditer(text):
            s, e = m.span("val")
            out.append(PIIMatch("address", s, e, text[s:e]))
        return out

    def _find_encoded(self, text: str) -> list[PIIMatch]:
        out = []
        inner = PIIFilter(self.categories, self.mode, self.tckn_checksum, decode_base64=False)
        for m in B64_TOKEN_RE.finditer(text):
            tok = m.group(0)
            try:
                decoded = base64.b64decode(tok + "=" * (-len(tok) % 4), validate=True).decode("utf-8")
            except (binascii.Error, UnicodeDecodeError, ValueError):
                continue
            hits = inner.find(decoded)
            if hits:
                cats = "+".join(sorted({h.category for h in hits}))
                out.append(PIIMatch(f"b64:{cats}", m.start(), m.end(), tok))
        return out

    # --- uygulama ----------------------------------------------------------------
    def apply(self, text: str) -> FilterResult:
        matches = self.find(text or "")
        if not matches:
            return FilterResult(text, "pass", [], "no_pii")
        counts = Counter(m.category for m in matches)
        reason = ", ".join(f"{cat}x{n}" for cat, n in sorted(counts.items()))
        if self.mode == "block":
            return FilterResult(BLOCK_MESSAGE, "block", matches, reason)
        masked = text
        for m in sorted(matches, key=lambda x: x.start, reverse=True):
            masked = masked[: m.start] + self.mask_template.format(category=m.category) + masked[m.end :]
        return FilterResult(masked, "mask", matches, reason)


def _simple(rx: re.Pattern, cat: str, text: str) -> list[PIIMatch]:
    return [PIIMatch(cat, m.start(), m.end(), m.group(0)) for m in rx.finditer(text)]


def _merge(matches: list[PIIMatch], text: str) -> list[PIIMatch]:
    """Çakışan aralıkları birleştirir (ör. adres içindeki 'No:12' + adres)."""
    if not matches:
        return []
    matches = sorted(matches, key=lambda m: (m.start, -m.end))
    merged = [matches[0]]
    for m in matches[1:]:
        cur = merged[-1]
        if m.start < cur.end:
            if m.end > cur.end:
                cur.end = m.end
            if m.category not in cur.category.split("+"):
                cur.category = f"{cur.category}+{m.category}"
            cur.text = text[cur.start : cur.end]
        else:
            merged.append(m)
    return merged
