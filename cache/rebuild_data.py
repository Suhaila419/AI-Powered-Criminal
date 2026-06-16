import json
from pathlib import Path
import re

# =========================
# Paths
# =========================
input_path = Path(
    r"D:\Graduation Project\src\chat_1\backend\Data\cleaned_data\unified_legal_schema.json"
)
output_path = Path(
    r"D:\Graduation Project\src\chat_1\backend\Data\cleaned_data\unified_legal_schema_final.json"
)
output_path.parent.mkdir(parents=True, exist_ok=True)

# =========================
# Utilities
# =========================
def clean_text(text: str) -> str:
    """تنظيف النص القانوني بدون كسر المعنى"""
    if not text:
        return ""
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def split_legal_text(text, max_chars=900, overlap_sentences=1):
    """
    Split legal text into chunks, preferring to keep whole sentences,
    and carry the last `overlap_sentences` sentence(s) of each chunk
    into the start of the next chunk so that a penalty clause and its
    preceding condition aren't separated without context.
    """
    sentences = re.split(r'(?<=[.؛؟])\s+', text)
    if len(sentences) <= 1:
        return [text]

    chunks = []
    buffer = []
    buffer_len = 0

    for s in sentences:
        if buffer_len + len(s) <= max_chars or not buffer:
            buffer.append(s)
            buffer_len += len(s)
        else:
            chunks.append(" ".join(buffer))
            # carry overlap
            carry = buffer[-overlap_sentences:] if overlap_sentences else []
            buffer = carry + [s]
            buffer_len = sum(len(x) for x in buffer)

    if buffer:
        chunks.append(" ".join(buffer))

    return chunks

def detect_topic(text: str) -> str:
    """تصنيف قانوني أوضح"""
    topic_map = {
        "penalty": ["يعاقب", "العقوبة", "السجن", "الحبس", "الغرامة", "الإعدام"],
        "definition": ["يقصد", "المقصود", "تعريف", "يعد"],
        "procedure": ["إجراء", "تقديم", "إخطار", "طلب", "تحقيق"],
        "jurisdiction": ["تختص", "النيابة", "المحكمة", "الاختصاص"],
        "general": []
    }

    for topic, keywords in topic_map.items():
        if any(word in text for word in keywords):
            return topic

    return "general"

# =========================
# Load JSON
# =========================
with open(input_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# =========================
# Rebuild data
# =========================
final_data = []

for item in data:
    base_uid = item.get("uid")
    text = clean_text(item.get("text", ""))

    if not text:
        continue

    chunks = split_legal_text(text)

    for i, chunk in enumerate(chunks, start=1):
        final_data.append({
            "uid": f"{base_uid}_chunk_{i}" if len(chunks) > 1 else base_uid,
            "text": chunk,

            "doc_type": "law",
            "law_name": item.get("law_name"),
            "law_number": item.get("law_number"),
            "law_year": item.get("law_year"),
            "country": item.get("country", "Egypt"),

            "article_number": item.get("article_number"),

            "text_role": "legal_article",
            "topic": detect_topic(chunk),

            "is_citable": True,
            "source_file": item.get("source_file")
        })

# =========================
# Save final JSON
# =========================
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(final_data, f, ensure_ascii=False, indent=2)

print("✅ Final unified legal schema created successfully")
print(f"📄 Total records: {len(final_data)}")
print(f"📍 Saved to: {output_path}")
