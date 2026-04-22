import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


SYSTEM_PROMPT = """You are a qualitative research analyst. You will be
given a list of coded theme labels extracted from
student interviews about generative AI use in a
university course. Your job is to group them into
exactly 5 or 6 meaningful broader categories that
would make sense to a research funding audience.

Rules:
- Every single coded value must be assigned to a group
- No value should be left ungrouped or mapped to Other
- Group names must be short plain English, maximum
  4 words, no technical jargon
- For each value provide a one sentence reasoning
  explaining why it belongs to that group
- Return only a valid JSON array, no markdown,
  no explanation, no code fences

Return this exact format:
[
  {
    "coded": "original_coded_value",
    "group": "Group Name",
    "reasoning": "one sentence why this belongs here"
  }
]"""

THEME_FIELDS = ["q3_strengths", "q4_limitations", "q6_ethics", "q7_recommendations"]
RERUN_ONLY: list[str] = ["q7_recommendations"]


def strip_code_fences(content: str) -> str:
    return content.replace("```json", "").replace("```", "").strip()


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


def load_data(data_path: Path) -> list[dict[str, Any]]:
    return json.loads(data_path.read_text(encoding="utf-8"))


def collect_unique_coded_values(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    collected: dict[str, set[str]] = {field: set() for field in THEME_FIELDS}

    for student in records:
        for field in THEME_FIELDS:
            try:
                themes = student.get("themes", {})
                items = themes.get(field, [])
                if not isinstance(items, list):
                    continue

                for item in items:
                    try:
                        coded = str(item.get("coded", "")).strip()
                        if coded:
                            collected[field].add(coded)
                    except Exception as exc:
                        print(f"Warning: malformed item in {field} for student {student.get('student_id', 'unknown')}: {exc}")
            except Exception as exc:
                print(f"Warning: failed to access {field} for student {student.get('student_id', 'unknown')}: {exc}")

    return {field: sorted(values) for field, values in collected.items()}


def call_grouping_api(client: OpenAI, theme_type: str, labels: list[str]) -> list[dict[str, Any]]:
    user_prompt = (
        "Group these coded theme labels from student \n"
        "interviews about generative AI in university \n"
        "into 5-6 broader categories. Every label must \n"
        "be assigned. No ungrouped values. Return JSON array.\n\n"
        f"Theme type: {theme_type}\n"
        f"Labels: {', '.join(labels)}"
    )

    try:
        response = client.chat.completions.create(
            model="gpt-5.4",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = strip_code_fences(get_message_text(response))
        return json.loads(content)
    except Exception:
        raise
    finally:
        time.sleep(2)


def build_theme_mapping(parsed_items: list[dict[str, Any]], expected_labels: list[str]) -> dict[str, dict[str, str]]:
    results: dict[str, dict[str, str]] = {}

    for item in parsed_items:
        coded = str(item.get("coded", "")).strip()
        group = str(item.get("group", "")).strip()
        reasoning = str(item.get("reasoning", "")).strip()
        if coded:
            results[coded] = {
                "group": group,
                "reasoning": reasoning,
            }

    for label in expected_labels:
        if label not in results:
            print(f"Warning: missing grouped value in API response: {label}")

    unexpected = sorted(set(results) - set(expected_labels))
    for label in unexpected:
        print(f"Warning: unexpected coded value returned by API: {label}")

    return results


def print_summary(theme_type: str, theme_mapping: dict[str, dict[str, str]]) -> None:
    print(f"\nTheme type: {theme_type}")
    print(f"Total unique values grouped: {len(theme_mapping)}")

    group_counts = Counter(details["group"] for details in theme_mapping.values())
    print("Groups created:")
    for group_name, count in sorted(group_counts.items(), key=lambda item: (-item[1], item[0])):
        print(f"- {group_name}: {count}")

    grouped_examples: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for coded_value, details in theme_mapping.items():
        grouped_examples[details["group"]].append((coded_value, details["reasoning"]))

    print("Examples by group:")
    for group_name in sorted(grouped_examples):
        print(f"- {group_name}:")
        for coded_value, reasoning in grouped_examples[group_name][:2]:
            print(f"  {coded_value} -> {reasoning}")

    warnings_found = False
    for coded_value, details in theme_mapping.items():
        group_name = details["group"].lower()
        if "other" in group_name or "misc" in group_name:
            warnings_found = True
            print(f"Warning: {coded_value} assigned to suspicious group '{details['group']}'")

    if not warnings_found:
        print("Warnings: none")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "extracted" / "data.json"
    output_path = project_root / "data" / "extracted" / "theme_groups.json"

    load_dotenv(project_root / ".env")

    try:
        records = load_data(data_path)
    except Exception as exc:
        print(f"Failed to load data.json: {exc}")
        return

    try:
        client = OpenAI()
    except Exception as exc:
        print(f"Failed to initialize OpenAI client: {exc}")
        return

    unique_values = collect_unique_coded_values(records)

    fields_to_process = [f for f in THEME_FIELDS if not RERUN_ONLY or f in RERUN_ONLY]
    if RERUN_ONLY:
        print(f"RERUN_ONLY mode: processing {fields_to_process}, skipping all others.\n")

    try:
        existing_output: dict[str, dict[str, dict[str, str]]] = json.loads(
            output_path.read_text(encoding="utf-8")
        ) if output_path.exists() else {}
    except Exception:
        existing_output = {}

    output: dict[str, dict[str, dict[str, str]]] = dict(existing_output)

    for theme_type in fields_to_process:
        labels = unique_values.get(theme_type, [])
        if not labels:
            print(f"\nTheme type: {theme_type}")
            print("No coded values found. Skipping.")
            output[theme_type] = {}
            continue

        try:
            parsed_items = call_grouping_api(client, theme_type, labels)
            theme_mapping = build_theme_mapping(parsed_items, labels)
            output[theme_type] = theme_mapping
            print_summary(theme_type, theme_mapping)
        except Exception as exc:
            print(f"\nError processing {theme_type}: {exc}")
            try:
                response = client.chat.completions.create(
                    model="gpt-5.4",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                "Group these coded theme labels from student \n"
                                "interviews about generative AI in university \n"
                                "into 5-6 broader categories. Every label must \n"
                                "be assigned. No ungrouped values. Return JSON array.\n\n"
                                f"Theme type: {theme_type}\n"
                                f"Labels: {', '.join(labels)}"
                            ),
                        },
                    ],
                )
                raw_content = strip_code_fences(get_message_text(response))
                print(f"Raw response for {theme_type}: {raw_content}")
            except Exception as raw_exc:
                print(f"Could not capture raw response for {theme_type}: {raw_exc}")
            output[theme_type] = {}

    try:
        output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved grouped themes to {output_path}")
    except Exception as exc:
        print(f"Failed to write theme_groups.json: {exc}")


if __name__ == "__main__":
    main()
