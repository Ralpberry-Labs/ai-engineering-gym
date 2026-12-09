"""Regenerate the exercise tables and counts in README.md between markers."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aigym.catalog import load_tracks  # noqa: E402

tracks = load_tracks()
total = sum(len(t.exercises) for t in tracks)
mutants = sum(len(e.mutants()) for t in tracks for e in t.exercises)
checks = sum(e.read("tests.py").count("\ndef test_") for t in tracks for e in t.exercises)
hours = round(sum(e.meta["minutes"] for t in tracks for e in t.exercises) / 60)
DOT = {"easy": "🟢", "medium": "🟡", "hard": "🔴"}
SITE = "https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/"
out = []
for t in tracks:
    out.append(f"<details>\n<summary><b>{t.icon} {t.title}</b> · {len(t.exercises)} exercises</summary>\n")
    out.append("| | Exercise | What you build | Time |\n|---|---|---|---|")
    for e in t.exercises:
        out.append(f"| {DOT[e.difficulty]} | [{e.title}]({SITE}{e.id}) | {e.meta['summary']} | {e.meta['minutes']}m |")
    out.append("\n</details>\n")
table = "\n".join(out)
readme = (ROOT / "README.md").read_text()
readme = re.sub(r"<!-- table -->.*<!-- /table -->", f"<!-- table -->\n{table}\n<!-- /table -->", readme, flags=re.S)
stats = {"total": total, "mutants": mutants, "checks": checks, "hours": hours}
for k, v in stats.items():
    readme = re.sub(rf"<!-- {k} -->[^<]*<!-- /{k} -->", f"<!-- {k} -->{v}<!-- /{k} -->", readme)
(ROOT / "README.md").write_text(readme)
print(stats)
