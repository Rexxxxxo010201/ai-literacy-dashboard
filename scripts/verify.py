import json
from collections import Counter
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def format_table(rows: list[list[str]], headers: list[str]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    def format_row(row: list[str]) -> str:
        return " | ".join(value.ljust(widths[index]) for index, value in enumerate(row))

    separator = "-+-".join("-" * width for width in widths)
    lines = [format_row(headers), separator]
    lines.extend(format_row(row) for row in rows)
    return "\n".join(lines)


def get_theme_keys(themes: dict[str, Any]) -> str:
    return ", ".join(sorted(themes.keys())) if themes else "-"


def iter_novel_entries(record: dict[str, Any]) -> list[tuple[str, str, str]]:
    themes = record.get("themes", {})
    novel_entries: list[tuple[str, str, str]] = []

    for field_name, value in themes.items():
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict) and item.get("novel") is True:
                    novel_entries.append(
                        (
                            field_name,
                            str(item.get("raw", "")),
                            str(item.get("coded", "")),
                        )
                    )
        elif isinstance(value, dict) and value.get("novel") is True:
            novel_entries.append(
                (
                    field_name,
                    str(value.get("raw", "")),
                    str(value.get("coded", "")),
                )
            )

    return novel_entries


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "extracted" / "data.json"
    quotes_path = project_root / "data" / "extracted" / "quotes.json"

    if not data_path.exists() or not quotes_path.exists():
        print("Missing extracted files. Expected both data/extracted/data.json and data/extracted/quotes.json.")
        return

    records = load_json(data_path)
    quotes = load_json(quotes_path)

    table_rows: list[list[str]] = []
    missing_literacy: list[tuple[str, str]] = []

    for record in records:
        student_id = str(record.get("student_id", ""))
        session_id = str(record.get("session_id", ""))
        literacy_start = str(record.get("literacy_start", ""))
        literacy_end = str(record.get("literacy_end", ""))
        overall_sentiment = str(record.get("overall_sentiment", ""))
        tools_used = record.get("tools_used", [])
        academic_use_cases = record.get("academic_use_cases", [])
        themes = record.get("themes", {})

        if not literacy_start or not literacy_end:
            missing_literacy.append((student_id, session_id))

        table_rows.append(
            [
                student_id,
                session_id,
                literacy_start or "-",
                literacy_end or "-",
                overall_sentiment or "-",
                str(len(tools_used) if isinstance(tools_used, list) else 0),
                str(len(academic_use_cases) if isinstance(academic_use_cases, list) else 0),
                get_theme_keys(themes if isinstance(themes, dict) else {}),
            ]
        )

    headers = [
        "student_id",
        "session_id",
        "literacy_start",
        "literacy_end",
        "overall_sentiment",
        "len(tools_used)",
        "len(academic_use_cases)",
        "themes keys present",
    ]
    print(format_table(table_rows, headers))

    print()
    print(f"Total students: {len(records)}")
    print(f"Total quotes: {len(quotes)}")

    quotes_per_student = Counter()
    for quote in quotes:
        student_id = str(quote.get("student_id", "unknown"))
        quotes_per_student[student_id] += 1

    print("Quotes per student:")
    for student_id in sorted(quotes_per_student):
        print(f"- {student_id}: {quotes_per_student[student_id]}")

    print()
    print("Novel theme entries:")
    found_novel = False
    for record in records:
        student_id = str(record.get("student_id", ""))
        for field_name, raw, coded in iter_novel_entries(record):
            found_novel = True
            print(
                f"- student_id={student_id}, field={field_name}, raw={raw}, coded={coded}"
            )
    if not found_novel:
        print("- None")

    print()
    print("Missing literacy fields:")
    if missing_literacy:
        for student_id, session_id in missing_literacy:
            print(f"- student_id={student_id}, session_id={session_id}")
    else:
        print("- None")


if __name__ == "__main__":
    main()
