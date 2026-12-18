#!/usr/bin/env python3
"""Check a local model; optionally prepare the public Qwen translator explicitly."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_REPO = "Qwen/Qwen3.5-9B"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default=str(ROOT / 'configs/default.json'))
    actions = p.add_mutually_exclusive_group(required=True)
    actions.add_argument('--check', action='store_true')
    if DOWNLOAD_REPO is not None:
        actions.add_argument('--download', action='store_true', help='explicitly download Qwen/Qwen3.5-9B')
    args = p.parse_args()
    c = Path(args.config).resolve()
    cfg = json.loads(c.read_text(encoding='utf-8'))
    role = 'checkpoint' if 'checkpoint' in cfg else 'model'
    model = Path(cfg[role]).expanduser()
    model = (c.parent / model).resolve() if not model.is_absolute() else model.resolve()
    if getattr(args, 'download', False):
        if model.exists() and any(model.iterdir()):
            raise ValueError('refusing to download over a non-empty model directory; use --check or a new path')
        from huggingface_hub import snapshot_download
        snapshot_download(DOWNLOAD_REPO, local_dir=model,
                          allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja', 'LICENSE*', 'README*'])
    if not (model / 'config.json').is_file():
        raise ValueError('model directory has no config.json')
    indexes = list(model.glob('*.safetensors.index.json')) + list(model.glob('*.bin.index.json'))
    files = set()
    for index in indexes:
        files.update(json.loads(index.read_text(encoding='utf-8'))['weight_map'].values())
    if not files:
        files = {f.name for f in model.glob('*.safetensors')} | {f.name for f in model.glob('pytorch_model*.bin')}
    if not files:
        raise ValueError('model directory has no weights')
    for name in files:
        f = (model / name).resolve()
        if not f.is_relative_to(model) or not f.is_file() or f.stat().st_size == 0:
            raise ValueError('model weight shard is missing, empty or outside its directory')
    if not (model / 'tokenizer_config.json').is_file() or not any((model / n).is_file() for n in ('tokenizer.json', 'tokenizer.model')):
        raise ValueError('model tokenizer files are missing')
    if role == 'checkpoint' and not any((model / n).is_file() for n in ('preprocessor_config.json', 'processor_config.json')):
        raise ValueError('diagnostic model processor files are missing')
    print('Local model files are ready.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        raise SystemExit(2)
