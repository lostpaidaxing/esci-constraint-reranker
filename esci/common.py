import hashlib
import html
import json
import re
from pathlib import Path

from . import ROOT

GAINS = {'E': 1.0, 'S': 0.1, 'C': 0.01, 'I': 0.0}
ASPECTS = ['product_type', 'brand', 'compatible_model', 'specification']
STATUS = {'match': 0, 'conflict': 1, 'unknown': 2}
FIELDS = ['product_title', 'product_brand', 'product_bullet_point', 'product_description', 'product_color']

def path(value):
    p = Path(value)
    if p.is_absolute():
        if not p.is_relative_to(ROOT):
            return p
        p = p.relative_to(ROOT)
    # Saved experiment configs and exported flat-layout kits use these historical names.
    if (ROOT / 'results').is_dir():
        if p.parts[:1] in (('runs',), ('reports',)) and p.parts[:2] != ('runs', 'v2_resume_timer'):
            return ROOT / 'results' / p
        if p.parts[:3] == ('data', 'teacher', 'pilot') and len(p.parts) > 3 and p.parts[3].startswith('local_'):
            return ROOT / 'results' / 'teacher' / Path(*p.parts[3:])
    return ROOT / p

def log_directory(output):
    folder = path(output)
    results = ROOT / 'results'
    if folder.is_relative_to(results):
        return ROOT / 'logs' / folder.relative_to(results)
    return folder

def write_json(file, obj):
    p = path(file)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def read_json(file):
    return json.loads(path(file).read_text(encoding='utf-8'))

def sha256(file):
    h = hashlib.sha256()
    with path(file).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def clean(value):
    if value is None:
        return ''
    if isinstance(value, (list, tuple)):
        return ' '.join(clean(x) for x in value)
    text = html.unescape(str(value))
    if text in ('nan', '<NA>', 'None'):
        return ''
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]*>', ' ', text)).strip()

def query_key(text):
    return clean(text).casefold()

def stable_hash(text):
    return hashlib.sha256(str(text).encode()).hexdigest()

def product_text(row):
    # Explicit field budgets avoid a long title/description starving other attributes.
    budgets = [('product_title', 100), ('product_brand', 20), ('product_color', 15),
               ('product_bullet_point', 120), ('product_description', 150)]
    return '\n'.join(f'{name}: {" ".join(clean(row.get(name)).split()[:budget])}'
                     for name, budget in budgets if clean(row.get(name)))

def slices(query):
    q = query.casefold()
    result = []
    if re.search(r'\b[a-z]+[- ]?\d+[a-z0-9-]*\b|\b\d+\s*(pro|max|plus|mini)\b', q):
        result.append('model_number_query')
    if re.search(r'\b\d+(?:\.\d+)?\s*(gb|tb|ml|mm|cm|inch|inches|oz|pack|count|watt|volt)\b', q):
        result.append('specification_query')
    if re.search(r'\b(case|cover|charger|adapter|replacement|compatible|refill)\b', q):
        result.append('accessory_query')
    return result
