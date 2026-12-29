'''Downloads models of src/models.yaml at their revisions into the Hugging Face cache and checks that they load offline, so jobs can run with HF_HUB_OFFLINE=1: python .agents/skills/remote/scripts/prefetch.py [model ...] (default: every model).'''
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoConfig, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from src import ROOT, registry


def download(name: str, token: str) -> str:
    '''One model: safetensors when the repository has them, else .bin; returns its size on disk.'''
    spec = registry()[name]
    files = HfApi().list_repo_files(spec['hf'], revision=spec['revision'], token=token)
    skip = ['original/*', 'consolidated*', '*.pth', '*.gguf', '*.msgpack', '*.h5', *(['*.bin'] if any(f.endswith('.safetensors') for f in files) else [])]
    path = snapshot_download(spec['hf'], revision=spec['revision'], token=token, ignore_patterns=skip)
    AutoConfig.from_pretrained(spec['hf'], revision=spec['revision'], local_files_only=True)
    if len(AutoTokenizer.from_pretrained(spec['hf'], revision=spec['revision'], local_files_only=True)('The cat sat.', add_special_tokens=False).input_ids) < 2:
        raise SystemExit(f'{name}: the tokenizer encodes nothing offline (its files are missing)')
    return f'{name}: {sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 2 ** 30:.1f} GiB, loads offline'


def main() -> None:
    load_dotenv(ROOT / '.env')
    token = os.environ.get('HF_TOKEN') or sys.exit('HF_TOKEN missing: copy .env with HF_TOKEN=... to the checkout')
    for name in sys.argv[1:] or list(registry()):
        print(download(name, token), flush=True)


if __name__ == '__main__':
    main()
