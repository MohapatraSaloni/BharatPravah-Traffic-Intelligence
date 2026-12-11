
from pathlib import Path
from zipfile import ZipFile
import json

ROOT = Path(__file__).resolve().parent
ZIP_PATH = ROOT.parent / "bharatpravah-code-only.zip"
OUTPUT_PATH = ROOT / "bharatpravah-source-dump.txt"

extensions = {
    ".py", ".ipynb", ".html", ".htm",
    ".css", ".js", ".jsx", ".ts", ".tsx",
    ".json", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".txt", ".md",
    ".sql", ".xml", ".sh", ".ps1", ".bat"
}

excluded_terms = {
    ".env", "secret", "credential",
    "private_key", "api_key"
}

with ZipFile(ZIP_PATH, "r") as archive:
    with open(OUTPUT_PATH, "w", encoding="utf-8") as out:

        for info in archive.infolist():

            if info.is_dir():
                continue

            path = Path(info.filename)
            name = path.name.lower()

            if path.suffix.lower() not in extensions:
                continue

            if any(term in name for term in excluded_terms):
                continue

            if info.file_size > 2_000_000:
                continue

            raw = archive.read(info)

            out.write(
                f"\n\n{'=' * 80}\n"
                f"FILE: {info.filename}\n"
                f"{'=' * 80}\n\n"
            )

            try:
                if path.suffix.lower() == ".ipynb":
                    notebook = json.loads(raw.decode("utf-8"))

                    for cell in notebook.get("cells", []):
                        cell_type = cell.get("cell_type", "")
                        source = "".join(cell.get("source", []))

                        if cell_type in {"code", "markdown"}:
                            out.write(f"\n--- {cell_type.upper()} CELL ---\n")
                            out.write(source + "\n")

                else:
                    out.write(raw.decode("utf-8"))
                    out.write("\n")

                print("Included:", info.filename)

            except (UnicodeDecodeError, json.JSONDecodeError):
                print("Skipped unreadable file:", info.filename)

print("\nSource dump created:", OUTPUT_PATH)
