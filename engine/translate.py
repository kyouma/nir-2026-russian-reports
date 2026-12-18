"""Glossary-guided sentence translation, numbered parsing and individual retry."""
import os
import re
from pathlib import Path

SYS_EN_RU = (
    'Ты — профессиональный медицинский переводчик. Переведи предложения из описания рентгенограммы органов грудной '
    'клетки с английского языка на русский, используя терминологию российских протоколов лучевой диагностики. '
    'Сохраняй смысл, сторону (right — справа/правый, left — слева/левый), локализацию и степень уверенности; ничего '
    'не добавляй и не опускай. Ответ — только нумерованный список переводов в том же порядке, по одному на строку, '
    'без пояснений.')
LATIN = re.compile(r'[A-Za-z]{4,}')
CYRILLIC = re.compile(r'[А-Яа-яЁё]')


def numbered(xs):
    return '\n'.join(f'{i}. {x}' for i, x in enumerate(xs, 1))


def unnumber(text, n):
    got = {}
    for line in text.splitlines():
        if m := re.match(r'^\s*(\d+)[.)]\s*(.+?)\s*$', line):
            got.setdefault(int(m.group(1)), m.group(2))
    return [got.get(i) for i in range(1, n + 1)]


def valid(text):
    return isinstance(text, str) and bool(text.strip()) and not LATIN.search(text) and bool(CYRILLIC.search(text))


class Translator:
    def __init__(self, chat, glossary, max_new_tokens=1024):
        self.chat, self.limit, self.cache = chat, max_new_tokens, {}
        self.system = SYS_EN_RU + '\n\nГлоссарий (EN — RU):\n' + '\n'.join(f'- {k} — {v}' for k, v in glossary.items())

    def en_ru(self, xs):
        todo = [x for x in dict.fromkeys(xs) if x not in self.cache]
        if todo:
            got = unnumber(self.chat(self.system, numbered(todo), self.limit), len(todo))
            staged = {}
            for i, (x, y) in enumerate(zip(todo, got), 1):
                if not valid(y):
                    y = unnumber(self.chat(self.system, numbered([x]), 256), 1)[0]
                if not valid(y):
                    raise ValueError(f'no complete Russian translation for sentence {i} after retry')
                staged[x] = y.strip()
            self.cache.update(staged)
        return [self.cache[x] for x in xs]


def model_chat(path, cfg):
    p = Path(path)
    if not (p / 'config.json').is_file():
        raise ValueError('translator model directory must contain config.json and weights')
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    if torch.cuda.device_count() != 1:
        raise ValueError('select exactly one GPU with CUDA_VISIBLE_DEVICES')
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16, local_files_only=True)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(p, dtype=torch.bfloat16, local_files_only=True)
    model.to('cuda:0').eval()

    def chat(system, user, max_new):
        enc = tok.apply_chat_template([{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                                     add_generation_prompt=True, enable_thinking=False, tokenize=True,
                                     return_dict=True, return_tensors='pt').to('cuda:0')
        if enc['input_ids'].shape[1] > cfg['max_input_tokens']:
            raise ValueError('translation prompt exceeds max_input_tokens; no truncation was applied')
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None)
        return tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    return chat
