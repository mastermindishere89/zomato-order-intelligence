"""Output guardrail: mask personal data and strip links to non-allow-listed domains."""
import re

ALLOWED_DOMAINS = {"zomato.com", "www.zomato.com", "help.zomato.com"}

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"\b(?:\d[ -]?){15}\d\b")                      # 16 digits, optional spaces/dashes
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{9}(?!\d)")       # Indian 10-digit mobile
URL = re.compile(r"\b(?:https?://|www\.)[^\s)>\]]+", re.I)


def _domain(url):
    u = re.sub(r"^https?://", "", url, flags=re.I)
    return u.split("/")[0].split(":")[0].lower()


def guard_output(text):
    removed = []

    def link(m):
        if _domain(m.group(0)) in ALLOWED_DOMAINS:
            return m.group(0)
        removed.append(m.group(0))
        return "[link removed]"

    out = URL.sub(link, text)
    n_email = len(EMAIL.findall(out)); out = EMAIL.sub("[email masked]", out)
    n_card = len(CARD.findall(out)); out = CARD.sub("[card masked]", out)
    n_phone = len(PHONE.findall(out)); out = PHONE.sub("[phone masked]", out)
    return {"text": out, "emails": n_email, "cards": n_card, "phones": n_phone, "links_removed": removed}
