"""Live demo backend for the class presentation.

Serves demo/index.html and a small JSON API that runs the two trained
PatchCore checkpoints (Model A = clean baseline, Model B = lighting-robust)
on MVTec AD Bottle test images, with per-stage timings and a live log stream.

Run from the project root:
    python demo/server.py            # opens the browser; uses the next free port if 8000 is busy
Only the Python standard library is added on top of requirements.txt.
"""
import argparse, base64, collections, hashlib, io, json, os, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance
from torchvision import transforms

from src.augmentation.lighting_augmentation import apply_lighting
from src.models.patchcore import checkpoint_load

DATA = ROOT / 'data/raw/mvtec_ad/bottle'
CHECKPOINTS = {
    'baseline': ROOT / 'models/baseline/bottle/patchcore_bottle.pt',
    'robust': ROOT / 'models/robust/bottle/patchcore_bottle_robust.pt',
}
LABELS = {'baseline': 'Model A · clean-trained', 'robust': 'Model B · lighting-robust'}
# Same condition definitions as src/evaluation/compare_models.py (evaluation used severity 0.45).
CONDITIONS = ['clean', 'brightness_10', 'brightness_25', 'brightness_50', 'brightness_up', 'overexposure',
              'underexposure', 'gamma_variation', 'contrast_low', 'shadow', 'uneven_illumination', 'combined']
_AUG_NAME = {'brightness_up': 'brightness_up', 'overexposure': 'overexposure', 'underexposure': 'underexposure',
             'gamma_variation': 'gamma_random', 'contrast_low': 'contrast_low', 'shadow': 'shadow_soft',
             'uneven_illumination': 'uneven_illumination', 'combined': 'random_combo'}
HEAT_MIN, HEAT_MAX = 10.0, 40.0  # shared absolute colour scale so A and B are directly comparable

# ---------------------------------------------------------------- logging
LOG = collections.deque(maxlen=400)
_log_seq = 0
_log_lock = threading.Lock()

def log(level, msg):
    global _log_seq
    with _log_lock:
        _log_seq += 1
        LOG.append({'seq': _log_seq, 't': time.strftime('%H:%M:%S') + f'.{int(time.time()*1000)%1000:03d}', 'level': level, 'msg': msg})
    print(f'[{level}] {msg}', flush=True)

# ---------------------------------------------------------------- lighting
def lighting(image, condition, severity=0.45, seed=17):
    image = image.convert('RGB')
    if condition == 'clean':
        return image
    if condition in ('brightness_10', 'brightness_25', 'brightness_50'):
        return ImageEnhance.Brightness(image).enhance({'brightness_10': .90, 'brightness_25': .75, 'brightness_50': .50}[condition])
    return apply_lighting(image, _AUG_NAME[condition], float(severity), int(seed))

# ---------------------------------------------------------------- models
MODELS, STATES, INFO = {}, {}, {}
DEVICE = 'cpu'  # CPU is ~150 ms/image and is the device all reported results used; override with --device
TO_TENSOR = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])

def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def load_models():
    for name, path in CHECKPOINTS.items():
        t = time.perf_counter()
        model, state = checkpoint_load(path, DEVICE)
        MODELS[name], STATES[name] = model, state
        cfg = json.loads((path.parent / 'config.json').read_text())
        INFO[name] = {
            'name': name, 'label': LABELS[name], 'checkpoint': str(path.relative_to(ROOT)),
            'size_mb': round(path.stat().st_size / 1e6, 1), 'sha256': sha256(path)[:16],
            'memory_vectors': int(model.memory_bank.shape[0]), 'feature_dim': int(model.memory_bank.shape[1]),
            'image_threshold': float(state['calibration']['image_threshold']),
            'pixel_threshold': float(state['calibration']['pixel_threshold']),
            'backbone': cfg.get('backbone', 'ResNet50'), 'train_images': cfg.get('train_images_for_memory'),
            'calibration_images': cfg.get('normal_calibration_images'),
            'augmented_samples': cfg.get('augmented_training_samples', 0),
            'clean_vectors': cfg.get('clean_memory_vectors', cfg.get('memory_vectors')),
            'augmented_vectors': cfg.get('augmented_memory_vectors', 0),
            'training_seconds': round(cfg.get('total_training_seconds', cfg.get('training_seconds', 0)), 1),
        }
        la = path.parent / 'calibration_lighting.json'
        if la.exists():
            lj = json.loads(la.read_text())
            INFO[name]['lighting_image_threshold'] = float(lj['image_threshold'])
            INFO[name]['lighting_pixel_threshold'] = float(lj['pixel_threshold'])
        else:
            log('WARN', f'{name}: no calibration_lighting.json — run scripts/calibrate_lighting_thresholds.py')
        log('INFO', f'loaded {name} checkpoint {path.name} ({INFO[name]["size_mb"]} MB) '
                    f'memory={INFO[name]["memory_vectors"]}x{INFO[name]["feature_dim"]} '
                    f'threshold={INFO[name]["image_threshold"]:.2f} in {time.perf_counter()-t:.2f}s on {DEVICE}')

def list_samples():
    rows = []
    for sub in sorted(p for p in (DATA / 'test').iterdir() if p.is_dir()):
        for f in sorted(sub.glob('*.png')):
            mask = DATA / 'ground_truth' / sub.name / f'{f.stem}_mask.png'
            rows.append({'id': f'{sub.name}/{f.stem}', 'defect_type': sub.name, 'label': int(sub.name != 'good'),
                         'has_mask': mask.exists()})
    return rows

# ---------------------------------------------------------------- imaging helpers
def b64_jpeg(im, size=320, q=82):
    im = im.convert('RGB').resize((size, size), Image.BILINEAR)
    buf = io.BytesIO(); im.save(buf, 'JPEG', quality=q)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()

def jet(norm):
    # matplotlib-free jet colormap, norm in [0,1]
    r = np.clip(1.5 - np.abs(4 * norm - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * norm - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * norm - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)

def overlay(base, amap, pixel_threshold, mask=None):
    base = base.convert('RGB').resize((256, 256))
    norm = np.clip((amap - HEAT_MIN) / (HEAT_MAX - HEAT_MIN), 0, 1)
    heat = Image.fromarray(jet(norm))
    alpha = Image.fromarray((np.clip(norm * 1.3, .15, .75) * 255).astype(np.uint8))
    out = Image.composite(heat, base, alpha)
    # outline predicted anomalous region (pixels above calibrated pixel threshold)
    pred = (amap >= pixel_threshold)
    edge = pred & ~(np.roll(pred, 1, 0) & np.roll(pred, -1, 0) & np.roll(pred, 1, 1) & np.roll(pred, -1, 1))
    arr = np.asarray(out).copy(); arr[edge] = (255, 255, 255)
    if mask is not None:
        m = np.asarray(mask.convert('L').resize((256, 256), Image.NEAREST)) > 127
        medge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        medge = medge | np.roll(medge, 1, 0) | np.roll(medge, 1, 1)  # 2 px so it survives JPEG
        arr[medge] = (255, 61, 240)
    return Image.fromarray(arr)

# ---------------------------------------------------------------- inference
def run_model(name, x):
    """Same maths as PatchMemory.anomaly_map/score_from_map, split into timed stages."""
    model, info = MODELS[name], INFO[name]
    timings = {}
    with torch.inference_mode():
        t = time.perf_counter(); feat = model.encoder(x); timings['feature_extraction_ms'] = (time.perf_counter() - t) * 1000
        b, c, h, w = feat.shape
        t = time.perf_counter()
        q = feat.permute(0, 2, 3, 1).reshape(-1, c).float(); bank = model.memory_bank.float()
        nearest = [torch.cdist(q[s:s + 256][None], bank[None]).squeeze(0).min(dim=1).values for s in range(0, q.shape[0], 256)]
        patch = torch.cat(nearest).reshape(b, 1, h, w)
        timings['knn_search_ms'] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        amap_t = F.interpolate(patch, size=(model.image_size, model.image_size), mode='bilinear', align_corners=False)
        score = float(model.score_from_map(amap_t)[0])
        timings['scoring_ms'] = (time.perf_counter() - t) * 1000
    amap = amap_t[0, 0].cpu().numpy()
    thr = info['image_threshold']
    calibs = {'clean': (thr, info['pixel_threshold'])}
    if 'lighting_image_threshold' in info:
        calibs['lighting_aware'] = (info['lighting_image_threshold'], info['lighting_pixel_threshold'])
    decisions = {k: {'threshold': round(t, 3), 'pixel_threshold': round(p, 3), 'margin': round(score - t, 3),
                     'decision': 'REJECT' if score >= t else 'PASS', 'predicted_label': int(score >= t),
                     'anomalous_pixel_fraction': round(float((amap >= p).mean()), 4)} for k, (t, p) in calibs.items()}
    return {
        'model': name, 'label': info['label'], 'score': round(score, 3), 'threshold': round(thr, 3),
        'margin': round(score - thr, 3), 'decision': 'REJECT' if score >= thr else 'PASS',
        'predicted_label': int(score >= thr),
        'anomalous_pixel_fraction': round(float((amap >= info['pixel_threshold']).mean()), 4),
        'feature_map_shape': [int(c), int(h), int(w)], 'patches_queried': int(h * w),
        'distance_comparisons': int(h * w * bank.shape[0]),
        'timings': {k: round(v, 1) for k, v in timings.items()},
        'decisions': decisions,
    }, amap

def inspect(sample_id=None, condition='clean', severity=0.45, seed=17, upload=None):
    rid = uuid.uuid4().hex[:8]
    t0 = time.perf_counter()
    if condition not in CONDITIONS:
        raise ValueError(f'unknown condition {condition}')
    mask = None
    if upload:
        raw = base64.b64decode(upload.split(',', 1)[-1])
        original = Image.open(io.BytesIO(raw)).convert('RGB'); label = None; defect = 'uploaded'; sid = 'upload'
    else:
        defect, stem = sample_id.split('/')
        path = (DATA / 'test' / defect / f'{stem}.png').resolve()
        if DATA.resolve() not in path.parents or not path.exists():
            raise ValueError('unknown sample')
        original = Image.open(path).convert('RGB'); label = int(defect != 'good'); sid = sample_id
        mp = DATA / 'ground_truth' / defect / f'{stem}_mask.png'
        if mp.exists(): mask = Image.open(mp)
    log('INFO', f'[{rid}] POST /api/inspect sample={sid} condition={condition} severity={severity} seed={seed}')
    t = time.perf_counter(); lit = lighting(original, condition, severity, seed); t_light = (time.perf_counter() - t) * 1000
    t = time.perf_counter(); x = TO_TENSOR(lit).unsqueeze(0).to(DEVICE); t_pre = (time.perf_counter() - t) * 1000
    log('DEBUG', f'[{rid}] lighting transform {t_light:.1f} ms · resize 900→256 + tensor {t_pre:.1f} ms · input {list(x.shape)}')
    results, overlays = [], {}
    for name in ('baseline', 'robust'):
        r, amap = run_model(name, x)
        r['timings'] = {'lighting_ms': round(t_light, 1), 'preprocess_ms': round(t_pre, 1), **r['timings']}
        r['timings']['total_ms'] = round(sum(r['timings'].values()), 1)
        for d in [r] + list(r['decisions'].values()):
            if label is not None:
                d['correct'] = d['predicted_label'] == label
                d['outcome'] = ('true reject' if label else 'false alarm') if d['predicted_label'] else ('missed defect' if label else 'true pass')
        for k, d in r['decisions'].items():
            overlays[f'{name}_{k}'] = b64_jpeg(overlay(lit, amap, d['pixel_threshold'], mask))
        overlays[name] = overlays[f'{name}_clean']
        log('INFO', f'[{rid}] {name:8s} features {r["feature_map_shape"]} → kNN over {INFO[name]["memory_vectors"]} vectors '
                    f'({r["distance_comparisons"]:,} distances) · score {r["score"]:.2f}')
        for k, d in r['decisions'].items():
            log('INFO' if d.get('correct', True) else 'WARN',
                f'[{rid}]   {name} @ {k} threshold {d["threshold"]:.2f} → {d["decision"]}' + (f' ({d["outcome"]})' if label is not None else ''))
        results.append(r)
    total = (time.perf_counter() - t0) * 1000
    log('INFO', f'[{rid}] 200 OK in {total:.0f} ms')
    return {
        'request_id': rid, 'sample_id': sid, 'defect_type': defect, 'ground_truth': label,
        'condition': condition, 'severity': severity, 'seed': seed, 'device': DEVICE,
        'images': {'original': b64_jpeg(original), 'lit': b64_jpeg(lit), **{f'heat_{k}': v for k, v in overlays.items() if k.count('_') >= 1 or k not in ('baseline', 'robust')}},
        'results': results, 'server_ms': round(total, 1),
    }

def research_metrics():
    p = ROOT / 'experiments/results/robustness_comparison.json'
    d = json.loads(p.read_text())
    keep = ('model', 'condition', 'image_auroc', 'pixel_auroc', 'image_accuracy', 'image_f1', 'confusion_matrix', 'mean_inference_ms_per_image')
    out = {'conditions': d['conditions'], 'rows': [{k: r[k] for k in keep} for r in d['results']]}
    tc = ROOT / 'experiments/results/threshold_calibration_comparison.json'
    if tc.exists():
        t = json.loads(tc.read_text())
        ck = ('model', 'calibration', 'condition', 'image_threshold', 'false_alarms', 'missed_defects', 'balanced_accuracy', 'f1')
        out['calibration'] = {'summary': t['summary'], 'rows': [{k: r[k] for k in ck} for r in t['results']]}
    return out

# ---------------------------------------------------------------- http
STARTED = time.time()
THUMBS = {}

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, code, body, ctype='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data))); self.send_header('Cache-Control', 'no-store')
        self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path); qs = parse_qs(u.query)
        try:
            if u.path in ('/', '/index.html'):
                return self._send(200, (ROOT / 'demo/index.html').read_bytes(), 'text/html; charset=utf-8')
            if u.path == '/api/health':
                return self._send(200, {'status': 'ok', 'device': DEVICE, 'torch': torch.__version__,
                                        'uptime_s': round(time.time() - STARTED), 'models': INFO, 'conditions': CONDITIONS})
            if u.path == '/api/samples':
                return self._send(200, list_samples())
            if u.path == '/api/metrics':
                return self._send(200, research_metrics())
            if u.path == '/api/logs':
                since = int(qs.get('since', ['0'])[0])
                with _log_lock: rows = [r for r in LOG if r['seq'] > since]
                return self._send(200, rows)
            if u.path == '/api/thumb':
                sid = qs['id'][0]
                if sid not in THUMBS:
                    defect, stem = sid.split('/')
                    p = (DATA / 'test' / defect / f'{stem}.png').resolve()
                    if DATA.resolve() not in p.parents: raise ValueError('bad id')
                    buf = io.BytesIO(); Image.open(p).convert('RGB').resize((96, 96)).save(buf, 'JPEG', quality=75)
                    THUMBS[sid] = buf.getvalue()
                return self._send(200, THUMBS[sid], 'image/jpeg')
            self._send(404, {'error': 'not found'})
        except Exception as e:
            log('ERROR', f'GET {u.path}: {e}'); self._send(400, {'error': str(e)})

    def do_POST(self):
        u = urlparse(self.path)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            if u.path == '/api/inspect':
                return self._send(200, inspect(body.get('sample_id'), body.get('condition', 'clean'),
                                               float(body.get('severity', .45)), int(body.get('seed', 17)), body.get('upload')))
            self._send(404, {'error': 'not found'})
        except Exception as e:
            log('ERROR', f'POST {u.path}: {e}'); self._send(400, {'error': str(e)})

def bind_server(host, port, tries=20):
    """Bind before the slow model load so a busy port fails fast; fall back to the next free port."""
    for p in range(port, port + tries):
        try:
            return ThreadingHTTPServer((host, p), Handler), p
        except OSError as e:
            if e.errno not in (48, 98):  # EADDRINUSE on macOS / Linux
                raise
            print(f'  port {p} is already in use by another program, trying {p + 1}…', flush=True)
    raise SystemExit(f'No free port between {port} and {port + tries - 1}. Close other local servers and retry.')

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=8000); ap.add_argument('--host', default='127.0.0.1'); ap.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    ap.add_argument('--no-browser', action='store_true', help='do not open the browser automatically')
    a = ap.parse_args()
    global DEVICE; DEVICE = a.device
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    httpd, port = bind_server(a.host, a.port)
    url = f'http://localhost:{port}'
    log('INFO', f'starting demo backend · torch {torch.__version__} · device {DEVICE} · port {port}')
    load_models()
    n = len(list_samples()); log('INFO', f'indexed {n} MVTec AD bottle test images')
    log('INFO', 'warm-up inference…'); inspect('good/000', 'clean'); LOG.clear()
    log('INFO', f'backend ready · {n} test images · 2 models · listening on {url}')
    print(f'\n  Demo running → open {url}\n  (press Ctrl+C to stop)\n', flush=True)
    if not a.no_browser:
        import webbrowser; threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('\n  demo stopped', flush=True)

if __name__ == '__main__':
    main()
