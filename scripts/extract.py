"""Pass 1 reads DOCX transcripts and groups student speech by speaker ID.
Pass 2 sends each student's transcript to an LLM for closed-ended structured coding.
Pass 3 sends each student's transcript to an LLM for open-ended themes and verbatim quotes.
"""

import json
import re
import time
from pathlib import Path
from typing import Any

from docx import Document
from dotenv import load_dotenv
from openai import OpenAI


PASS_2_SYSTEM_PROMPT = """You are a qualitative research coder. Given interview transcript
excerpts from a student discussing their experience with generative
AI tools in a university course, extract structured data and return
only valid JSON, no markdown, no explanation.

For the following fields use ONLY the allowed values listed.
Do not invent new values for these fields:

"literacy_end":
- Allowed values: basic, intermediate, advanced, no_change
- Instruction: Judge based on the full arc of the interview.
  If the student explicitly says they learned nothing new or
  their level did not change, code as no_change regardless of
  their current level. If they describe specific new behaviours,
  skills or understanding they did not have before, that is
  evidence of progression. Do not upgrade a level without
  clear evidence of new capability.

"overall_sentiment":
- Allowed values: positive, neutral, mixed, negative
- Instruction: Judge the overall arc of the entire interview
  not individual statements. If the student repeatedly reframes
  benefits as problems, expresses frustration, or ends on a
  negative note, code as negative even if some positive
  statements appear. Mixed means genuinely balanced with
  significant positive and negative content. Positive means
  the dominant tone is optimistic about AI in education.

"student_background":
- Allowed values: domestic, international, unknown
- Instruction: Infer from the full transcript. Set to
  international if the student mentions a home country,
  cultural background, native language other than English,
  parents from another culture, language barriers, or
  explicitly identifies as international. Set to domestic
  only if there is clear evidence such as being Australian
  or explicitly saying domestic student. Set to unknown only
  if there is genuinely no signal at all.

"prior_ai_context":
- Allowed values: none, personal_only, professional_only, both
- Instruction: Personal means social, hobby, daily life or
  personal queries. Professional means workplace or paid work
  context. Online courses count as academic not professional.
  Hobby use like drawing or gaming counts as personal.
  Code both only if there is clear evidence of use in two
  distinct contexts before the course.

"tutor_role":
- Allowed values: positively_credited, negatively_noted,
  mentioned_neutral, not_mentioned
- Instruction: Code as positively_credited if the student
  credits tutors for their learning, mentions tutor guidance
  helped them, or says the template or feedback from tutors
  was useful even indirectly. Code as negatively_noted if
  the student criticises tutors or says guidance was
  insufficient. Code as not_mentioned only if tutors are
  genuinely never referenced in any form.

"avoided_ai_in_course":
- Allowed values: true, false
- Instruction: Only code as true if the student explicitly
  says they chose not to use AI or deliberately avoided it
  on principle. Minimal or cautious use does not count as
  avoidance. There must be a clear intentional decision.

"template_helpful":
- Allowed values: yes, no, not_mentioned
- Instruction: The template refers to the Week 2 guidelines
  or answer template provided in the course for weekly
  tutorial submissions. Code as yes if the student mentions
  the template or guidelines being helpful at any point in
  the interview even if mentioned briefly or late. Code as
  not_mentioned only if the template is never referenced.

{
  "student_id": "string e.g. S1",
  "session_id": "string - source filename without extension",
  "literacy_start": "one of: none, basic, intermediate, advanced",
  "literacy_start_reasoning": "one sentence explaining why this value was chosen based on the transcript",
  "literacy_end": "one of: basic, intermediate, advanced, no_change",
  "literacy_end_reasoning": "one sentence explaining the specific evidence used to choose this value",
  "overall_sentiment": "one of: positive, neutral, mixed, negative",
  "overall_sentiment_reasoning": "one sentence citing the dominant evidence for this choice",
  "prior_ai_context": "one of: none, personal_only, professional_only, both",
  "prior_ai_context_reasoning": "one sentence citing the specific evidence",
  "student_background": "one of: domestic, international, unknown",
  "student_background_reasoning": "one sentence citing the specific signal used",
  "preferred_tool": "one of: ChatGPT_free, ChatGPT_plus, Copilot,
                    Perplexity, no_preference, not_mentioned",
  "tutor_role": "one of: positively_credited, negatively_noted,
                 mentioned_neutral, not_mentioned",
  "tutor_role_reasoning": "one sentence citing the specific evidence",
  "template_helpful": "one of: yes, no, not_mentioned",
  "template_helpful_reasoning": "one sentence citing the evidence",
  "group_vs_individual_difference": "one of: more_in_group,
                                     more_in_individual,
                                     same, not_mentioned",
  "tools_used": "array, values only from: ChatGPT_free,
                 ChatGPT_plus, Copilot, Perplexity,
                 GitHub_Copilot, Other",
  "prior_use_cases": "array, values only from: personal_queries,
                      work_tasks, translation, social_info, other",
  "academic_use_cases": "array, values only from: brainstorming,
                         grammar_polish, summarising, research,
                         translation, reference_finding,
                         idea_validation, weekly_tasks,
                         individual_assignment, group_assignment",
  "human_in_loop_mentioned": "true or false",
  "cultural_shift_mentioned": "true or false",
  "avoided_ai_in_course": "true or false",
  "avoided_ai_in_course_reasoning": "one sentence citing the evidence",
  "prompt_engineering_mentioned": "true or false",
  "cross_tool_verification": "true or false",
  "ai_replaces_thinking_concern": "true or false",
  "language_support_user": "true or false",
  "ai_for_language_not_ideas": "true or false"
}"""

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
    "yes",
    "no",
    "ok",
    "good",
    "yeah",
    "sure",
    "fine",
    "both",
    "none",
    "true",
    "some",
    "more",
    "less",
    "high",
    "low",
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


def run_pass_1(raw_dir: Path) -> list[dict[str, Any]]:
    student_records: list[dict[str, Any]] = []

    for docx_path in sorted(raw_dir.glob("*.docx")):
        transcript_text = read_docx_text(docx_path)
        students = extract_students_from_text(transcript_text)
        session_id = docx_path.stem

        print(f"Pass 1: {docx_path.name} -> {len(students)} students found")

        for student_id, student_text in students.items():
            student_records.append(
                {
                    "student_id": student_id,
                    "session_id": session_id,
                    "transcript": student_text,
                }
            )

    return student_records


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


def call_chat_completion(
    client: OpenAI,
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:
    try:
        response = client.chat.completions.create(
            model="gpt-5.4-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = get_message_text(response)
        content = content.replace("```json", "").replace("```", "").strip()
        return json.loads(content)
    finally:
        time.sleep(2)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    extracted_dir = project_root / "data" / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)

    load_dotenv(project_root / ".env")

    errors: list[str] = []
    pass_1_records = run_pass_1(raw_dir)

    if not pass_1_records:
        print("No student transcripts found in data/raw/.")
        data_output_path = extracted_dir / "data.json"
        quotes_output_path = extracted_dir / "quotes.json"
        data_output_path.write_text("[]\n", encoding="utf-8")
        quotes_output_path.write_text("[]\n", encoding="utf-8")
        print("Final summary: total students processed=0, total quotes extracted=0, errors encountered=0")
        return

    try:
        client = OpenAI()
    except Exception as exc:
        errors.append(f"Failed to initialize OpenAI client: {exc}")
        client = None

    merged_records: list[dict[str, Any]] = []
    all_quotes: list[dict[str, Any]] = []

    for record in pass_1_records:
        student_id = record["student_id"]
        session_id = record["session_id"]
        transcript = record["transcript"]

        pass_2_result: dict[str, Any] = {}
        pass_3_result: dict[str, Any] = {}

        if client is not None:
            pass_2_user_prompt = (
                f"student_id: {student_id}\n"
                f"session_id: {session_id}\n"
                f"transcript:\n{transcript}"
            )
            try:
                pass_2_result = call_chat_completion(
                    client=client,
                    system_prompt=PASS_2_SYSTEM_PROMPT,
                    user_prompt=pass_2_user_prompt,
                )
                print(f"Pass 2 done: {student_id}")
            except Exception as exc:
                error_message = f"Pass 2 failed for {session_id}/{student_id}: {exc}"
                errors.append(error_message)
                print(error_message)

            pass_3_user_prompt = (
                f"student_id: {student_id}\n"
                f"session_id: {session_id}\n"
                f"transcript:\n{transcript}"
            )
            try:
                pass_3_result = call_chat_completion(
                    client=client,
                    system_prompt=PASS_3_SYSTEM_PROMPT,
                    user_prompt=pass_3_user_prompt,
                )
                print(f"Pass 3 done: {student_id}")
            except Exception as exc:
                error_message = f"Pass 3 failed for {session_id}/{student_id}: {exc}"
                errors.append(error_message)
                print(error_message)
        else:
            errors.append(f"Skipping {session_id}/{student_id}: OpenAI client unavailable.")

        merged_record = {
            **pass_2_result,
            "student_id": student_id,
            "session_id": session_id,
            "themes": pass_3_result.get("themes", {}),
        }
        merged_records.append(merged_record)

        quotes = pass_3_result.get("quotes", [])
        if isinstance(quotes, list):
            all_quotes.extend(quotes)
        else:
            errors.append(f"Pass 3 quotes were not a list for {session_id}/{student_id}.")

    data_output_path = extracted_dir / "data.json"
    quotes_output_path = extracted_dir / "quotes.json"
    data_output_path.write_text(json.dumps(merged_records, indent=2) + "\n", encoding="utf-8")
    quotes_output_path.write_text(json.dumps(all_quotes, indent=2) + "\n", encoding="utf-8")

    print(
        f"Final summary: total students processed={len(merged_records)}, "
        f"total quotes extracted={len(all_quotes)}, errors encountered={len(errors)}"
    )
    if errors:
        print("Errors:")
        for error in errors:
            print(f"- {error}")


if __name__ == "__main__":
    main()
