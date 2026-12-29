'''Checks that the figures and the texts of docs/ agree: every PDF of a figures/ folder is included by the document or the paper, every included PDF exists, and a figure is named paper_<name>.pdf exactly when only the paper includes it. Prints every problem; exits 1 if any.

Usage: .venv/bin/python .agents/skills/figures/scripts/inclusion.py'''
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PAPER_ROOTS = ('docs/figures', 'experiments')  # the \graphicspath of the paper


def main() -> None:
    folders = [ROOT / 'docs' / 'figures', *sorted(ROOT.glob('experiments/*/figures'))]
    figures = {str(f.relative_to(ROOT)) for folder in folders for f in folder.glob('*.pdf')}
    uncommented = lambda path, mark: '\n'.join(re.split(mark, line)[0] for line in path.read_text().split('\n'))
    notes = {m for f in (ROOT / 'docs' / 'notes').glob('*.typ') for m in re.findall(r'image\(\s*"/([^"]+\.pdf)"', uncommented(f, r'(?<!:)//'))}
    cited = {m for f in (ROOT / 'docs' / 'paper').glob('*.tex') for m in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', uncommented(f, r'(?<!\\)%'))}
    paper = {next((p for r in PAPER_ROOTS if (ROOT / (p := f'{r}/{name}')).exists()), name) for name in cited}
    problems = [f'NOT INCLUDED {f}' for f in sorted(figures - notes - paper)]
    problems += [f'MISSING {f}' for f in sorted((notes | paper) - figures)]
    for f in sorted(figures & (notes | paper)):
        if (Path(f).name.startswith('paper_')) != (f not in notes):
            problems.append(f'NAME {f}: ' + ('the document includes it' if f in notes else 'only the paper includes it'))
    print('\n'.join([*problems, f'{len(problems)} problems ({len(figures)} figures)']))
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
