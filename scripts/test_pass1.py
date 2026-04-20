from pathlib import Path

from extract import extract_students_from_text, read_docx_text


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"

    docx_files = sorted(raw_dir.glob("*.docx"))
    if not docx_files:
        print("No .docx files found in data/raw/.")
        return

    for docx_path in docx_files:
        print(f"File: {docx_path.name}")
        text = read_docx_text(docx_path)
        students = extract_students_from_text(text)

        if not students:
            print("  No student speakers found.")
            continue

        for student_id, student_text in students.items():
            preview = student_text[:200]
            print(f"  {student_id}")
            print(f"  Preview: {preview.strip()}")


if __name__ == "__main__":
    main()
