import re
from pathlib import Path

input_file = Path("data/transcription.md")
output_file = Path("data/transcription.txt")

text = input_file.read_text(encoding="utf-8")

cleaned_text = re.sub(r"\*\*\[\d{2}:\d{2}(:\d{2})?\]\*\*", "", text)

output_file.write_text(cleaned_text, encoding="utf-8")

print(f"Zapisano: {output_file}")
