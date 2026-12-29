'''Short GPU pilot inside the disposable Modal container. Never run in a working checkout.'''
import os
import subprocess
import sys
from pathlib import Path

import torch
import yaml


def main() -> None:
    if not os.getenv('MODAL_TASK_ID') or Path.cwd() != Path('/repo'):
        raise RuntimeError('Use the Modal GPU entry point')
    print(torch.cuda.get_device_name(), torch.cuda.mem_get_info())
    from huggingface_hub import hf_hub_download
    models = yaml.safe_load(Path('src/models.yaml').read_text())
    for name, spec in models.items():
        hf_hub_download(spec['hf'], 'config.json', revision=spec['revision'])
        print(name, 'access OK')
    qwen = 'qwen2.5-1.5b'
    both = [qwen, 'llama-3.2-1b-base']
    common = dict(models=both, device='cuda')
    trials = {
        '01_measure': dict(**common, tasks={'text': [64], 'category': [12, 16384]}, n={12: 2, 16384: 2}, text_n=2,
                           calibration=dict(source='wikitext_test', span=[0., .5], tokens=[128, 4096, 16000], windows={128: 1, 4096: 1, 16000: 1}, queries=3, elitekv_from=0, elitekv_tokens=[128])),
        '03_causal': dict(**common, tasks={'category': [12]}, n={12: 1}, text_n=1),
        '04_planes': dict(**common, calibration_tokens=128, tasks={'category': [12]}, n={12: 1}, text_n=2, single_layers=False, chunk={'default': 256}),
        '05_finetune': dict(models=[qwen], device='cuda', runs={qwen: ['intact', 'variance']}, seq=2048, tokens=65536, batch=32, micro={'default': 4}, train_dtype='bfloat16', eval_tokens=[0, 65536], data=yaml.safe_load(Path('experiments/05_finetune/config.yaml').read_text())['data']),
    }
    failed = []
    for name, cfg in trials.items():
        flags = [arg for k, v in cfg.items() for arg in ('--' + k, yaml.safe_dump(v, default_flow_style=True))]
        for stage in ('compute', 'summarize', 'check'):
            print('GPU pilot', name, stage, flush=True)
            for selected in ([[model] for model in cfg['models']] if stage == 'check' else [cfg['models']]):
                r = subprocess.run([sys.executable, '-u', 'src/run.py', name, stage, '--smoke', *flags, '--models', str(selected)])
                if r.returncode:
                    failed.append((name, stage, selected))
            if stage == 'compute' and r.returncode:
                break
    if failed:
        raise RuntimeError(f'Failed GPU stages: {failed}')
    print('GPU pilot passed')


if __name__ == '__main__':
    main()
