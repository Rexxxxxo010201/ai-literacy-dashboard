import json
import re
import time
from pathlib import Path
from typing import Any

from docx import Document
from dotenv import load_dotenv
from openai import OpenAI


STUDENTS_TO_FIX = ["S1"]

PASS_3_SYSTEM_PROMPT = """You are a qualitative research coder analysing student interviews
about generative AI use in a university course.

Return a single JSON object with two keys: "themes" and "quotes".
No markdown, no explanation.

For "themes", extract open ended observations from the student
across these four areas: strengths of AI tools, limitations of
AI tools, ethical considerations, and recommendations for
curriculum improvement. Also extract their reason for preferring
one tool over another.

For each observation provide:
- "raw": a short phrase in the student's own words
- "coded": your own short snake_case label
- "novel": true if this observation does not fit common categories
  like hallucinated_references, plagiarism_risk, efficiency,
  brainstorming, grammar, fact_checking, intro_workshop etc.
  Set novel to false if it fits a common category.

Return themes in this structure:
{
  "themes": {
    "q3_strengths": [
      {"raw": "...", "coded": "...", "novel": true or false}
    ],
    "q4_limitations": [
      {"raw": "...", "coded": "...", "novel": true or false}
    ],
    "q6_ethics": [
      {"raw": "...", "coded": "...", "novel": true or false}
    ],
    "q7_recommendations": [
      {"raw": "...", "coded": "...", "novel": true or false}
    ],
    "preferred_tool_reason": {
      "raw": "...", "coded": "...", "novel": true or false
    }
  }
}

For "quotes", extract all meaningful and representative quotes
from this student. Only include quotes where the student said
something substantive. Skip filler, very short responses, and
interviewer text. Each quote must be verbatim from the transcript.

Return quotes in this structure:
{
  "quotes": [
    {
      "student_id": "string",
      "question": "Q1 to Q8",
      "theme": "short snake_case label",
      "quote": "verbatim text from transcript"
    }
  ]
}"""

SPEAKER_PATTERN = re.compile(
    r"^\s*\*{0,2}(S\d+|Interviewer)\*{0,2}\s*[:\-]?\s*(.*)\s*$",
    flags=re.IGNORECASE,
)
TIMESTAMP_ONLY_PATTERN = re.compile(r"^\s*\d{1,2}:\d{2}\s*$")
TIMESTAMP_AT_START_PATTERN = re.compile(r"^\s*\d{1,2}:\d{2}\s*")
TIMESTAMP_TOKEN_PATTERN = re.compile(r"(?<!\S)\d{1,2}:\d{2}(?!\S)")
SHORT_WORD_PATTERN = re.compile(r"^[A-Za-z]{1,5}[.!?]?$")
ALLOWED_SHORT_WORDS = {
    "yes", "no", "ok", "good", "yeah", "sure", "fine",
    "both", "none", "true", "some", "more", "less", "high", "low",
}


def read_docx_text(path: Path) -> str:
    document = Document(path)
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs]
    return "\n".join(line for line in paragraphs if line)


def clean_student_line(line: str) -> str:
    if TIMESTAMP_ONLY_PATTERN.match(line):
        return ""
    cleaned = TIMESTAMP_AT_START_PATTERN.sub("", line)
    cleaned = TIMESTAMP_TOKEN_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    normalized_word = cleaned.rstrip(".!?").lower()
    if SHORT_WORD_PATTERN.match(cleaned) and normalized_word not in ALLOWED_SHORT_WORDS:
        return ""
    return cleaned


def extract_students_from_text(text: str) -> dict[str, str]:
    student_chunks: dict[str, list[str]] = {}
    current_speaker: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        match = SPEAKER_PATTERN.match(line)
        if match:
            speaker = match.group(1)
            content = match.group(2).strip()
            speaker_upper = speaker.upper()

            if speaker_upper == "INTERVIEWER":
                current_speaker = None
                continue

            current_speaker = speaker_upper
            student_chunks.setdefault(current_speaker, [])
            cleaned_content = clean_student_line(content)
            if cleaned_content:
                student_chunks[current_speaker].append(cleaned_content)
            continue

        if current_speaker:
            cleaned_line = clean_student_line(line)
            if cleaned_line:
                student_chunks.setdefault(current_speaker, []).append(cleaned_line)

    return {
        student_id: " ".join(chunks).strip()
        for student_id, chunks in student_chunks.items()
        if chunks and " ".join(chunks).strip()
    }


def get_message_text(response: Any) -> str:
    content = response.choices[0].message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(item.get("text", ""))
            elif hasattr(item, "type") and getattr(item, "type", None) == "text":
                text_parts.append(getattr(item, "text", ""))
        return "".join(text_parts).strip()
    return str(content).strip()


def call_pass3(client: OpenAI, student_id: str, session_id: str, transcript: str) -> dict[str, Any]:
    user_prompt = (
        f"student_id: {student_id}\n"
        f"session_id: {session_id}\n"
        f"transcript:\n{transcript}"
    )

    def attempt() -> dict[str, Any]:
        response = client.chat.completions.create(
            model="gpt-5.4",
            max_completion_tokens=16000,
            messages=[
                {"role": "system", "content": PASS_3_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = get_message_text(response).replace("```json", "").replace("```", "").strip()
        return json.loads(content)

    try:
        return attempt()
    except Exception as exc:
        print(f"  First attempt failed ({exc}), retrying in 3s...")
        time.sleep(3)
        return attempt()


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    data_path = project_root / "data" / "extracted" / "data.json"
    quotes_path = project_root / "data" / "extracted" / "quotes.json"

    load_dotenv(project_root / ".env")

    records: list[dict[str, Any]] = json.loads(data_path.read_text(encoding="utf-8"))
    existing_quotes: list[dict[str, Any]] = json.loads(quotes_path.read_text(encoding="utf-8"))

    transcripts: dict[str, str] = {}
    for docx_path in sorted(raw_dir.glob("*.docx")):
        text = read_docx_text(docx_path)
        students = extract_students_from_text(text)
        transcripts.update(students)

    print(f"Loaded {len(records)} records from data.json")
    print(f"Loaded transcripts for {len(transcripts)} students")
    print(f"Processing: {STUDENTS_TO_FIX}\n")

    try:
        client = OpenAI()
    except Exception as exc:
        print(f"Failed to initialize OpenAI client: {exc}")
        return

    session_lookup = {
        str(r.get("student_id", "")).strip(): str(r.get("session_id", "")).strip()
        for r in records
    }

    new_quotes: list[dict[str, Any]] = []
    updated_themes: dict[str, dict[str, Any]] = {}

    for student_id in STUDENTS_TO_FIX:
        transcript = transcripts.get(student_id, "")
        if not transcript:
            print(f"{student_id}: no transcript found — skipping")
            continue

        session_id = session_lookup.get(student_id, "")
        print(f"{student_id}: running Pass 3...")

        try:
            result = call_pass3(client, student_id, session_id, transcript)

            themes = result.get("themes", {})
            quotes = result.get("quotes", [])
            if not isinstance(quotes, list):
                quotes = []

            theme_count = sum(
                len(v) if isinstance(v, list) else (1 if v else 0)
                for v in themes.values()
            )
            print(f"  themes extracted: {theme_count}")
            print(f"  quotes extracted: {len(quotes)}")

            updated_themes[student_id] = themes
            new_quotes.extend(quotes)

        except Exception as exc:
            print(f"  Failed: {exc}")

        time.sleep(2)

    # Update data.json themes
    themes_updated = 0
    for record in records:
        sid = str(record.get("student_id", "")).strip()
        if sid in updated_themes:
            record["themes"] = updated_themes[sid]
            themes_updated += 1

    data_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    # Update quotes.json — remove old entries for these students, add new ones
    filtered_quotes = [
        q for q in existing_quotes
        if str(q.get("student_id", "")).strip() not in STUDENTS_TO_FIX
    ]
    filtered_quotes.extend(new_quotes)
    quotes_path.write_text(json.dumps(filtered_quotes, indent=2) + "\n", encoding="utf-8")

    print(f"\nFinal summary:")
    print(f"  Students with themes updated: {themes_updated}")
    print(f"  New quotes added: {len(new_quotes)}")
    print(f"  Total quotes in quotes.json: {len(filtered_quotes)}")


if __name__ == "__main__":
    main()
