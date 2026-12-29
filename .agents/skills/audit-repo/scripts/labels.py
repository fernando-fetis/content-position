'''Checks the references from code, configs and READMEs to the texts of docs/: every cited label (`def:...`, `prop:...`, `cor:...`, `sec:...`, `eq:...`, `fig:...`, `tab:...`, ..., in backticks) must be defined in the document (<label> in a .typ file) or in the paper (\\label{...} in a .tex file), no label may be defined twice in one of them, and no statement may be cited by number ("Proposition 7"), which goes stale when the numbering changes. Prints every problem; exits 1 if any.

Usage: .venv/bin/python .agents/skills/audit-repo/scripts/labels.py'''
from __future__ import annotations

import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
LABEL = r'(?:def|prop|thm|lem|cor|rem|sec|eq|fig|tab):[A-Za-z0-9-]+'
DEFINITION = {'.typ': rf'<({LABEL})>', '.tex': rf'\\label\{{({LABEL})\}}'}
NUMBERED = re.compile(r'\b(Definition|Proposition|Theorem|Lemma|Corollary|Remark)s? \d+\b')


def main() -> None:
    defined: set[str] = set()
    bad = 0
    for suffix, pattern in DEFINITION.items():
        counts = Counter(l for f in sorted((ROOT / 'docs').rglob(f'*{suffix}')) for l in re.findall(pattern, f.read_text()))
        defined |= set(counts)
        for label in (l for l, n in counts.items() if n > 1):
            print(f'DUPLICATE {label}: defined {counts[label]} times in the {suffix} files of docs/')
            bad += 1
    files = subprocess.run(['git', 'ls-files', '-co', '--exclude-standard'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split('\n')
    for f in sorted(set(filter(None, files))):
        path = ROOT / f
        if f.startswith(('src/data/', '.agents/', '.claude/')) or path.suffix not in ('.py', '.yaml', '.md', '.sbatch', '.ini') or not path.is_file():
            continue
        for i, line in enumerate(path.read_text().split('\n'), 1):
            for label in re.findall(rf'`({LABEL})`', line):
                if label not in defined:
                    print(f'MISSING {f}:{i}: `{label}` is defined in no text')
                    bad += 1
            for m in NUMBERED.finditer(line):
                print(f'NUMBER {f}:{i}: "{m.group(0)}": cite the statement by its label')
                bad += 1
    print(f'{bad} problems ({len(defined)} labels defined)')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
