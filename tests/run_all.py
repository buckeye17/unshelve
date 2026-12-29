"""All tests, in groups that run at the same time.

    uv run python -m tests.run_all [groups] [words for pytest ...]

The files are dealt out by how long they took the last time, the longest
first. Ends with what failed. More than 4 groups take more memory than they
save time: many tests start processes of their own.
"""
import json
import re
import subprocess
import sys
from pathlib import Path


TOOK = Path(__file__).parent.parent / ".pytest_cache" / "took.json"
_LINE = re.compile(r"^([\d.]+)s (?:call|setup|teardown) +(?:tests.)?(\w+\.py)")


def main() -> int:
    words = sys.argv[1:]
    groups = int(words.pop(0)) if words and words[0].isdigit() else 4
    try:
        took = json.loads(TOOK.read_text("utf-8"))
    except (OSError, ValueError):
        took = {}

    def cost(file: Path) -> float:
        return took.get(file.name, file.stat().st_size / 4000)
    files = sorted(Path(__file__).parent.glob("test_*.py"), key=cost,
                   reverse=True)
    dealt = [[0, []] for _ in range(groups)]
    for file in files:
        least = min(dealt, key=lambda group: group[0])
        least[0] += cost(file)
        least[1].append(str(file))
    running = [subprocess.Popen(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "--tb=short", "--durations=0", *names, *words], text=True, encoding="utf-8",
        errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for _, names in dealt if names]
    failed, now = 0, {}
    for run in running:
        said = run.communicate()[0]
        for line in said.splitlines():
            if match := _LINE.match(line):
                now[match[2]] = now.get(match[2], 0) + float(match[1])
        if run.returncode:
            failed += 1
            print(said)
        else:
            print(said.strip().splitlines()[-1])
    if not words:       # all of them were run
        TOOK.parent.mkdir(exist_ok=True)
        TOOK.write_text(json.dumps(now), "utf-8")
    print(f"{failed} of {len(running)} groups failed" if failed else
          "All passed")
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
