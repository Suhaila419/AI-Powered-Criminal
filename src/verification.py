import re
from typing import List, Dict, Set

# -----------------------------
# Digit normalization
# -----------------------------

ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
WESTERN_DIGITS = "0123456789"

DIGIT_TRANSLATION = str.maketrans(ARABIC_INDIC_DIGITS, WESTERN_DIGITS)


def normalize_digits(text: str) -> str:
    return text.translate(DIGIT_TRANSLATION)


# -----------------------------
# Normalization helpers
# -----------------------------

def normalize_article_number(text: str) -> str:
    """
    Normalize article representation:
    - remove spaces
    - remove "المادة / مادة"
    - normalize digits
    - unify 'مكرر'
    """
    text = normalize_digits(str(text))
    text = text.replace("المادة", "").replace("مادة", "")
    text = re.sub(r"\s+", "", text)
    text = text.replace("مكرر", "مكرر")
    return text


# -----------------------------
# Patterns
# -----------------------------

ARTICLE_PATTERN = re.compile(
    r"(?:المادة|مادة)\s*\(?\s*(\d+)\s*\)?\s*(مكرر)?",
    re.UNICODE
)

MONEY_PATTERN = re.compile(
    r"(\d[\d,]*)\s*(?:جنيه|جنيهًا|جنيها)",
    re.UNICODE
)

DURATION_PATTERN = re.compile(
    r"(\d+)\s*(?:سنة|سنوات|سنتين|شهر|أشهر|يوم|أيام)",
    re.UNICODE
)


# -----------------------------
# Extraction
# -----------------------------

def extract_article_numbers(text: str) -> List[str]:
    matches = ARTICLE_PATTERN.findall(text)
    results = []

    for num, suffix in matches:
        num = normalize_digits(num)
        if suffix:
            results.append(f"{num}مكرر")
        else:
            results.append(num)

    return results


def extract_numeric_claims(text: str) -> List[str]:
    text = normalize_digits(text)

    money = MONEY_PATTERN.findall(text)
    durations = DURATION_PATTERN.findall(text)

    return money + durations


# -----------------------------
# Core verifier
# -----------------------------

def verify_answer(answer: str, articles: List[Dict]) -> Dict:
    """
    Citation grounding verifier for legal RAG.
    """

    # -------------------------
    # Context processing
    # -------------------------
    context_article_numbers: Set[str] = set()
    context_text_blob = ""

    for art in articles:
        raw_num = art.get("article_number", "")
        norm_num = normalize_article_number(raw_num)

        if norm_num:
            context_article_numbers.add(norm_num)

        context_text_blob += " " + str(art.get("text", ""))

    # -------------------------
    # Answer extraction
    # -------------------------
    answer_articles = extract_article_numbers(answer)
    answer_numeric_claims = extract_numeric_claims(answer)

    context_numeric_claims = extract_numeric_claims(context_text_blob)

    # -------------------------
    # Article verification
    # -------------------------
    unsupported_articles = [
        a for a in answer_articles
        if normalize_article_number(a) not in context_article_numbers
    ]

    # -------------------------
    # Numeric verification
    # -------------------------
    unsupported_numeric = [
        n for n in answer_numeric_claims
        if n not in context_numeric_claims
    ]

    # -------------------------
    # Score
    # -------------------------
    total_claims = len(answer_articles) + len(answer_numeric_claims)
    total_unsupported = len(unsupported_articles) + len(unsupported_numeric)

    support_ratio = (
        1.0 if total_claims == 0
        else 1.0 - (total_unsupported / total_claims)
    )

    return {
        "answer_articles": answer_articles,
        "context_articles": list(context_article_numbers),
        "unsupported_articles": unsupported_articles,

        "answer_numeric_claims": answer_numeric_claims,
        "context_numeric_claims": context_numeric_claims,
        "unsupported_numeric_claims": unsupported_numeric,

        "is_fully_supported": total_unsupported == 0,
        "support_ratio": support_ratio,
    }


# -----------------------------
# Policy layer
# -----------------------------

DISCLAIMER = (
    "\n\n⚠️ تنبيه: توجد إشارات إلى مواد أو عقوبات غير مطابقة حرفيًا "
    "للنصوص القانونية المسترجعة. يُرجى التحقق من المصدر الرسمي."
)


def apply_verification_policy(
    answer: str,
    report: Dict,
    policy: str = "warn",
) -> str:

    if report["is_fully_supported"]:
        return answer

    if policy == "warn":
        return answer + DISCLAIMER

    if policy == "block":
        return (
            "❌ لا يمكن التحقق من أن الإجابة مدعومة بالكامل بالنصوص القانونية "
            "المرفقة. يرجى إعادة الصياغة باستخدام المصادر فقط."
        )

    if policy == "strip":
        sentences = re.split(r"(?<=[.؟!])\s+", answer)

        bad = set(report["unsupported_articles"])
        cleaned = []

        for s in sentences:
            arts = set(extract_article_numbers(s))
            if any(normalize_article_number(a) in bad for a in arts):
                continue
            cleaned.append(s)

        result = " ".join(cleaned).strip()

        if not result:
            result = "لا يوجد دعم صريح في النصوص المرفقة."

        return result + DISCLAIMER

    return answer