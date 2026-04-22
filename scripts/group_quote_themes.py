import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


SYSTEM_PROMPT = """You are a qualitative research analyst. \
You will be given a list of theme labels from student interview quotes \
about generative AI use in a university course.

Your job is to group them into exactly 8 to 10 meaningful broader categories \
that would make sense to a research funding audience.

Rules:
- Every single theme must be assigned to a group
- No theme should be left ungrouped
- Group names must be short plain English, maximum 4 words
- No technical jargon
- Return only a valid JSON object where keys are original theme values \
and values are the group name
- No markdown, no explanation, no code fences"""


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    quotes_path = project_root / "data" / "extracted" / "quotes.json"
    output_path = project_root / "data" / "extracted" / "quote_theme_groups.json"

    load_dotenv(project_root / ".env")

    try:
        quotes: list[dict] = json.loads(quotes_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"quotes.json not found at {quotes_path}")
        return
    except Exception as exc:
        print(f"Failed to load quotes.json: {exc}")
        return

    quote_themes = list({q.get("theme", "") for q in quotes if q.get("theme", "")})
    print(f"Total unique quote themes: {len(quote_themes)}")

    try:
        client = OpenAI()
    except Exception as exc:
        print(f"Failed to initialize OpenAI client: {exc}")
        return

    user_prompt = (
        "Group these quote theme labels from student interviews about generative AI "
        "in a university course into 8-10 broader categories. Every theme must be "
        "assigned. Return JSON object mapping theme to group name.\n\n"
        f"Themes: {', '.join(sorted(quote_themes))}"
    )

    try:
        response = client.chat.completions.create(
            model="gpt-5.4",
            max_completion_tokens=8000,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content or ""
        content = content.replace("```json", "").replace("```", "").strip()
        result: dict[str, str] = json.loads(content)
    except Exception as exc:
        print(f"API call failed: {exc}")
        return

    missing = [t for t in quote_themes if t not in result]
    unexpected = [k for k in result if k not in quote_themes]

    if missing:
        print(f"Warning: {len(missing)} themes not returned by API: {missing}")
    if unexpected:
        print(f"Warning: {len(unexpected)} unexpected themes in response: {unexpected}")

    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    from collections import Counter
    group_counts = Counter(result.values())
    print(f"\nTotal themes grouped: {len(result)}")
    print(f"Groups created ({len(group_counts)}):")
    for group, count in sorted(group_counts.items(), key=lambda x: -x[1]):
        print(f"  {group}: {count} themes")

    suspicious = [t for t, g in result.items() if "other" in g.lower() or "misc" in g.lower()]
    if suspicious:
        print(f"\nSuspicious group mappings:")
        for t in suspicious:
            print(f"  {t} -> {result[t]}")
    else:
        print("\nNo suspicious group mappings found.")

    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
