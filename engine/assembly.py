"""Dictionary-based field formatting and rule-based report assembly."""
from .translate import valid


def validate_profile(d, cfg):
    cats = {c.id: c for c in cfg.categories}
    order = {c.id: i for i, c in enumerate(cfg.categories)}
    a = cfg.anatomy
    for f in d['findings']:
        codes, loc = f['categories'], f['localization']
        if set(codes) - set(cats):
            raise ValueError(f"{f['id']}: unknown category; use matching diagnostic/report rules")
        if codes != sorted(codes, key=order.get):
            raise ValueError('category order differs from configured order')
        expected = cats[codes[0]].region if codes else cfg.report.other_region
        if loc['region'] != expected:
            raise ValueError(f"{f['id']}: localization region does not match the first category")
        if loc['side'] and loc['region'] not in a.sided or loc['zone'] and loc['region'] not in a.zoned:
            raise ValueError(f"{f['id']}: side/zone is not permitted for this region")


def conclusion(fs, cfg):
    cats, a = {c.id: c for c in cfg.categories}, cfg.anatomy
    items = []
    for c in (c for c in cfg.categories if c.target):
        matched = [f for f in fs if c.id in f['categories']]
        if not matched:
            continue
        sides = {f['localization']['side'] for f in matched} - {None}
        side = 'bilateral' if 'bilateral' in sides or {'left', 'right'} <= sides else next(iter(sides), None)
        items.append(c.name + (f' ({a.sides[side]})' if side and c.region in a.sided else ''))
    other = []
    for f in fs:
        if f['kind'] == 'other':
            s = f['text'].rstrip('.')
            other.append(s[:1].lower() + s[1:])
        elif f['kind'] == 'category' and not any(cats[x].target for x in f['categories']):
            other.append(cats[f['categories'][0]].name.lower())
    out = (['. '.join(items) + '.'] if items else [])
    if other:
        out.append(cfg.report.conclusion_other.format(items=', '.join(dict.fromkeys(other))))
    return out or [cfg.report.normal_conclusion]


def assemble(d, texts, visualization, cfg):
    if len(texts) != len(d['findings']) or not all(valid(t) for t in texts):
        raise ValueError('every finding requires a complete Russian text')
    cats, a = {c.id: c for c in cfg.categories}, cfg.anatomy
    names = {'normal': cfg.report.normal_name, 'other': cfg.report.other_name}
    desc = []
    for f, text in zip(d['findings'], texts):
        loc = dict(f['localization'])
        parts = [a.regions[loc['region']]] + ([a.sides[loc['side']]] if loc['side'] else []) + ([a.zones[loc['zone']]] if loc['zone'] else [])
        loc['text'] = ', '.join(parts)
        code = f['categories'][0] if f['categories'] else f['kind']
        name = cats[code].name if f['categories'] else names[code]
        if not valid(loc['text']) or not valid(name):
            raise ValueError('type/localization dictionaries must contain Russian names')
        desc.append(dict(id=f['id'], text=text, kind=f['kind'], type=code,
                         type_name=name, categories=list(f['categories']),
                         localization=loc, boxes=[list(b) for b in f['boxes']], support=f['support'],
                         visualization_ids=[visualization['id']]))
    conc = [dict(id=f'c{i}', text=t) for i, t in enumerate(conclusion(desc, cfg), 1)]
    for item in desc + conc:
        if not valid(item['text']):
            raise ValueError('non-Russian or empty report text')
    return {'sections': [{'id': 'description', 'title': 'Описание', 'elements': desc},
                         {'id': 'conclusion', 'title': 'Заключение', 'elements': conc}],
            'visualizations': [visualization]}


def text_report(result):
    lines = []
    for s in result['sections']:
        lines += [s['title'].upper() + ':']
        for f in s['elements']:
            lines.append(f"[{f['id']}] {f['text']}")
            if s['id'] == 'description':
                support = f" Поддержка: {round(f['support'] * 100)} %." if f['support'] is not None else ''
                lines.append(f"  Тип: {f['type_name']}. Локализация: {f['localization']['text']}.{support}")
        lines.append('')
    return '\n'.join(lines) + '\n'
