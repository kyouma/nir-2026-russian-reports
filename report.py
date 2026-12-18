#!/usr/bin/env python3
"""Translate diagnostic findings and assemble a Russian JSON/TXT report."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default=str(ROOT / 'configs/default.json'))
    p.add_argument('--findings', required=True)
    p.add_argument('--visualization', required=True, help='overview JSON written by visualization.py')
    p.add_argument('--output', required=True, help='report JSON')
    p.add_argument('--text-output', required=True, help='report TXT')
    p.add_argument('--translations', help='use a saved EN-to-RU JSON dictionary for report assembly')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args(argv)
    from engine.io import config, relative, rules, read_json, number, findings_document, json_bytes, check_outputs, write_outputs
    from engine.assembly import validate_profile, assemble, text_report
    from engine.translate import Translator, model_chat, valid
    from PIL import Image
    cp, cfg = config(args.config, {'rules', 'model', 'max_new_tokens', 'max_input_tokens'})
    for key in ('max_new_tokens', 'max_input_tokens'):
        number(cfg[key], key, low=1, integer=True)
    rp = relative(cp.parent, cfg['rules'])
    protected = [cp, rp, args.findings, args.visualization, args.translations]
    check_outputs([args.output, args.text_output], protected, args.overwrite)
    rcfg = rules(rp)
    d = findings_document(read_json(args.findings))
    validate_profile(d, rcfg)
    v = read_json(args.visualization)
    expected_keys = {'id', 'path', 'image_size', 'element_ids', 'displayed_element_ids'}
    if not isinstance(v, dict) or set(v) != expected_keys or v['id'] != 'overview':
        raise ValueError('invalid overview JSON')
    ids = [f['id'] for f in d['findings']]
    if v['image_size'] != d['image_size'] or v['element_ids'] != ids:
        raise ValueError('overview image size/finding IDs differ from diagnostic output')
    if not isinstance(v['displayed_element_ids'], list) or not all(isinstance(s, str) for s in v['displayed_element_ids']) or len(set(v['displayed_element_ids'])) != len(v['displayed_element_ids']) or set(v['displayed_element_ids']) - set(ids):
        raise ValueError('invalid displayed_element_ids')
    image = relative(Path(args.visualization).resolve().parent, v['path'])
    protected.append(image)
    check_outputs([args.output, args.text_output], protected, args.overwrite)
    with Image.open(image) as im:
        if im.format != 'JPEG' or list(im.size) != d['image_size']:
            raise ValueError('overview must be a JPEG matching the diagnostic image dimensions')
        im.verify()
    fs = d['findings']
    texts = [None] * len(fs)
    pending = []
    for i, f in enumerate(fs):
        if f['kind'] == 'normal' and f['text_en'] == rcfg.report.normal_text_en:
            texts[i] = rcfg.report.normal_text
        else:
            pending.append(i)
    if pending:
        phrases = [fs[i]['text_en'] for i in pending]
        if args.translations:
            saved = read_json(args.translations)
            if not isinstance(saved, dict) or not all(isinstance(k, str) and valid(t) for k, t in saved.items()):
                raise ValueError('translations must be an EN-to-RU string dictionary')
            translated = [saved[x] for x in phrases]
        else:
            chat = model_chat(relative(cp.parent, cfg['model']), cfg)
            translated = Translator(chat, rcfg.report.glossary, cfg['max_new_tokens']).en_ru(phrases)
        for i, text in zip(pending, translated):
            texts[i] = text
    try:
        v['path'] = Path(os.path.relpath(image, Path(args.output).resolve().parent)).as_posix()
    except ValueError:
        v['path'] = image.as_posix()
    result = assemble(d, texts, v, rcfg)
    write_outputs({Path(args.output): json_bytes(result), Path(args.text_output): text_report(result).encode('utf-8')}, protected, args.overwrite)
    print(f'Report saved: {args.output}; {args.text_output}', file=sys.stderr)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        raise SystemExit(2)
