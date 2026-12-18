import copy
from pathlib import Path
import subprocess
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.io import rules, read_json
from engine.assembly import conclusion, validate_profile, text_report
from engine.translate import Translator, unnumber


@pytest.fixture
def example(tmp_path):
    p = tmp_path / 'fixture'
    subprocess.run([sys.executable, '-B', str(ROOT / 'examples/make_example.py'), '--output', str(p)], check=True)
    return p


def test_numbered_retry_and_cache():
    replies = iter(['2. Осталось English\n1) Выпот справа.', '1. Сердце увеличено.'])
    calls = []
    def chat(system, user, limit):
        calls.append((system, user, limit)); return next(replies)
    t = Translator(chat, {'effusion': 'выпот'})
    assert t.en_ru(['Effusion.', 'Heart.', 'Effusion.']) == ['Выпот справа.', 'Сердце увеличено.', 'Выпот справа.']
    assert len(calls) == 2 and calls[1][2] == 256
    assert t.en_ru(['Heart.']) == ['Сердце увеличено.'] and len(calls) == 2
    assert unnumber('2. Б\n1) А\n1. Повтор\n', 3) == ['А', 'Б', None]
    with pytest.raises(ValueError):
        Translator(lambda *_: '1. English remains', {}).en_ru(['Test.'])


def test_conclusion_multilabel_bilateral_and_other(example):
    c = rules(ROOT / 'configs/rules.json')
    d = read_json(example / 'findings.json'); validate_profile(d, c)
    fs = copy.deepcopy(d['findings']); translations = read_json(example / 'translations.json')
    for f in fs:
        f['text'] = translations[f['text_en']]
    extra = copy.deepcopy(fs[0]); extra['localization']['side'] = 'left'; extra['id'] = 'd6'
    out = conclusion(fs + [extra], c)
    assert 'Плевральный выпот (с обеих сторон)' in out[0]
    assert 'Кардиомегалия' in out[0] and 'Удлинение' in out[0]
    assert 'сколиоз' in out[1] and 'хронические изменения' in out[1]
    assert conclusion([], c) == [c.report.normal_conclusion]
    fs[0]['categories'].append('atelectasis')
    assert 'Ателектаз (справа)' in conclusion(fs, c)[0]


def test_profile_mismatch(example):
    c = rules(ROOT / 'configs/rules.json'); d = read_json(example / 'findings.json')
    d['findings'][0]['categories'] = ['unknown']
    with pytest.raises(ValueError):
        validate_profile(d, c)


def test_cli_preserves_hidden_and_fields(example, tmp_path):
    out, text = tmp_path / 'json/report.json', tmp_path / 'text/report.txt'
    cmd = [sys.executable, '-B', str(ROOT / 'report.py'), '--findings', str(example / 'findings.json'), '--visualization', str(example / 'overview.json'), '--translations', str(example / 'translations.json'), '--output', str(out), '--text-output', str(text)]
    subprocess.run(cmd, check=True, cwd=tmp_path)
    r = read_json(out)
    assert set(r) == {'sections', 'visualizations'}
    desc = r['sections'][0]['elements']
    assert len(desc) == 5 and desc[1]['support'] == 0.125 and desc[1]['boxes']
    assert all(f['visualization_ids'] == ['overview'] for f in desc)
    assert 'text_en' not in desc[0]
    assert (out.parent / r['visualizations'][0]['path']).resolve() == (example / 'overview.jpg').resolve()
    txt = text.read_text(encoding='utf-8')
    assert 'Локализация:' in txt
    assert 'ВИЗУАЛИЗАЦИЯ' not in txt and 'overview' not in txt and '.jpg' not in txt
    assert [line for line in txt.splitlines() if line.endswith(':')] == ['ОПИСАНИЕ:', 'ЗАКЛЮЧЕНИЕ:']
    assert r['visualizations'][0]['id'] == 'overview'
    assert r['visualizations'][0]['element_ids'] == [f['id'] for f in desc]
    original = out.read_bytes()
    assert subprocess.run(cmd, capture_output=True).returncode == 2 and out.read_bytes() == original
    subprocess.run(cmd + ['--overwrite'], check=True)
    assert out.read_bytes() == original


def test_text_report_does_not_depend_on_visualization_links(example, tmp_path):
    # Render one structured result with two different overview paths: TXT must not change.
    out, text = tmp_path / 'report.json', tmp_path / 'report.txt'
    subprocess.run([sys.executable, '-B', str(ROOT / 'report.py'), '--findings', str(example / 'findings.json'),
                    '--visualization', str(example / 'overview.json'), '--translations', str(example / 'translations.json'),
                    '--output', str(out), '--text-output', str(text)], check=True)
    r = read_json(out)
    original = copy.deepcopy(r)
    expected = text_report(r)
    r['visualizations'][0]['path'] = 'another/overview.jpg'
    unchanged = copy.deepcopy(r)
    assert text_report(r) == expected == text.read_text(encoding='utf-8')
    assert r == unchanged
    assert 'ВИЗУАЛИЗАЦИЯ' not in expected
    # The formatter is read-only and does not strip links from structured data.
    assert original['visualizations'][0]['path'] != r['visualizations'][0]['path']
