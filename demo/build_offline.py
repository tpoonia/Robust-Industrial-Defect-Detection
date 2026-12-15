"""Record real backend responses into demo/demo_offline.html (no server needed).

    python demo/build_offline.py

The offline page replays genuine model outputs for a fixed set of bottles and
lighting conditions. Use it as a backup if Python can't run on the presentation machine.
"""
import base64, io, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server as S  # noqa: E402  (loads paths, torch, etc.)
from PIL import Image

SAMPLES = ['good/000', 'good/001', 'good/002', 'good/003', 'broken_large/000', 'broken_large/001',
           'broken_small/000', 'broken_small/001', 'contamination/000', 'contamination/001']
CONDITIONS = ['clean', 'shadow', 'combined', 'uneven_illumination', 'underexposure', 'overexposure']

def thumb(sid):
    d, s = sid.split('/')
    buf = io.BytesIO(); Image.open(S.DATA / 'test' / d / f'{s}.png').convert('RGB').resize((96, 96)).save(buf, 'JPEG', quality=72)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()

def main():
    S.load_models()
    S.inspect('good/000', 'clean')  # warm-up
    index = {s['id']: s for s in S.list_samples()}
    samples = [{**index[s], 'thumb': thumb(s)} for s in SAMPLES if s in index]
    cache = {}
    for s in samples:
        for c in CONDITIONS:
            before = S._log_seq
            r = S.inspect(s['id'], c, 0.45, 17)
            r['images'].pop('original', None)
            r['_log'] = [{'level': l['level'], 'msg': l['msg']} for l in S.LOG if l['seq'] > before]
            cache[f"{s['id']}|{c}"] = r
    health = {'status': 'ok', 'device': S.DEVICE, 'torch': S.torch.__version__, 'models': S.INFO, 'conditions': S.CONDITIONS}
    payload = {'health': health, 'samples': samples, 'metrics': S.research_metrics(), 'conditions': CONDITIONS, 'cache': cache}
    html = (S.ROOT / 'demo/index.html').read_text()
    inject = '<script>window.OFFLINE=' + json.dumps(payload, separators=(',', ':')) + ';</script>\n<script>'
    out = S.ROOT / 'demo/demo_offline.html'
    out.write_text(html.replace('<script>', inject, 1))
    print(f'wrote {out} ({out.stat().st_size/1e6:.1f} MB, {len(cache)} recorded inspections)')

if __name__ == '__main__':
    main()
