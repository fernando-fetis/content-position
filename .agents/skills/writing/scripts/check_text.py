'''Compiles the document and the paper and checks what a compiler does not: forbidden characters in the sources, broken references and overflows, the page where the body of the paper ends, the measured numbers of the document, the labels, and which pages differ from the committed PDF (rendered to .temp/pages/<text>/ to look at them). Exits 1 if there is a problem; changed pages are not one.

Usage: .venv/bin/python .agents/skills/writing/scripts/check_text.py [notes] [paper] [--base HEAD]'''
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
TEXTS = {'notes': 'docs/notes', 'paper': 'docs/paper'}
SOURCES = {'notes': '*.typ', 'paper': '*.tex'}
FORBIDDEN = re.compile('[\u2010-\u2015\u2212\u2026\u201c\u201d\u2018\u2019\u2190-\u2194\u00d7\u00ad\u00a0\u200b-\u200d\ufeff\u2009\u202f]')
BODY_PAGES = 8  # the limit of ICML
OVERFLOW = 5.0  # points; less is not visible


def run(*cmd: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, errors='replace')


def pages(pdf: Path, tmp: Path) -> list[bytes]:
    '''Every page in gray at 50 dpi, without the margin that holds its number.'''
    tmp.mkdir()
    subprocess.run(['pdftoppm', '-r', '50', '-gray', str(pdf), str(tmp / 'p')], check=True)
    out = []
    for f in sorted(tmp.glob('*.pgm')):
        _, size, _, data = f.read_bytes().split(b'\n', 3)
        w, h = map(int, size.split())
        out.append(np.frombuffer(data, np.uint8).reshape(h, w)[:int(0.92 * h)].tobytes())
    return out


def compare(text: str, base: str) -> str:
    pdf = ROOT / TEXTS[text] / 'main.pdf'
    old = subprocess.run(['git', 'show', f'{base}:{TEXTS[text]}/main.pdf'], cwd=ROOT, capture_output=True)
    if old.returncode:
        return f'no PDF at {base}'
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        (tmp / 'old.pdf').write_bytes(old.stdout)
        a, b = pages(tmp / 'old.pdf', tmp / 'a'), pages(pdf, tmp / 'b')
    changed = [j + 1 for op, _, _, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op != 'equal' for j in range(j1, j2)]
    folder = ROOT / '.temp' / 'pages' / text
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for n in changed:
        subprocess.run(['pdftoppm', '-r', '80', '-png', '-f', str(n), '-l', str(n), str(pdf), str(folder / 'page')], check=True)
    return f'{len(a)} pages at {base}, {len(b)} now; changed: {", ".join(map(str, changed)) or "none"}' + (f' (rendered in {folder.relative_to(ROOT)})' if changed else '')


def check(text: str, base: str) -> list[str]:
    folder = ROOT / TEXTS[text]
    problems = [f'{f.relative_to(ROOT)}:{i}: forbidden character U+{ord(m.group()):04X}' for f in sorted(folder.glob(SOURCES[text])) for i, line in enumerate(f.read_text().split('\n'), 1) for m in FORBIDDEN.finditer(line)]
    out = run('make', '-B', 'docs') if text == 'notes' else run('make', 'paper')
    if out.returncode:
        return [*problems, f'{text} does not compile:\n{(out.stdout + out.stderr)[-2000:]}']
    if text == 'notes':
        problems += [line for line in out.stderr.split('\n') if line.startswith('warning')]
        numbers = run(sys.executable, 'docs/notes/notes_numbers.py')
        if numbers.returncode:
            problems += [line.strip() for line in numbers.stdout.split('\n') if 'STALE' in line] or [numbers.stderr[-500:]]
    else:
        log = (folder / 'build' / 'main.log').read_text(errors='replace').replace('\n', ' ')
        problems += sorted(set(re.findall(r"(?:Reference|Citation) `[^']+' .{0,30}undefined", log)))
        problems += [m.group() for m in re.finditer(r'Overfull \\[hv]box \(([\d.]+)pt too (?:wide|high)\).{0,40}', log) if float(m[1]) > OVERFLOW]
        end = re.search(r'\\newlabel\{body-end\}\{\{.*?\}\{(\d+)\}', (folder / 'build' / 'main.aux').read_text())
        if end is None:
            problems.append('no \\label{body-end} at the end of the body')
        elif int(end[1]) > BODY_PAGES:
            problems.append(f'the body ends on page {end[1]}, over the limit of {BODY_PAGES}')
        else:
            print(f'paper: the body ends on page {end[1]} of at most {BODY_PAGES}')
    print(f'{text}: {compare(text, base)}')
    return problems


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('texts', nargs='*', help='notes, paper (default: both)')
    p.add_argument('--base', default='HEAD', help='git revision whose PDFs are compared')
    a = p.parse_args()
    if unknown := set(a.texts) - set(TEXTS):
        p.error(f'unknown text: {", ".join(sorted(unknown))}')
    problems = [q for text in a.texts or TEXTS for q in check(text, a.base)]
    labels = run(sys.executable, '.agents/skills/audit-repo/scripts/labels.py')
    if labels.returncode:
        problems += labels.stdout.strip().split('\n')[:-1]
    print(f'{len(problems)} problems' + ''.join(f'\n  {q}' for q in problems))
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
