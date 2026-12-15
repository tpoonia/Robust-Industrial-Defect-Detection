"""Interactive Three.js inspection-line scene rendered inside a Streamlit component iframe.

The scene is illustrative: it visualises the research setup (conveyor, camera gantry,
changing illumination). Real model outputs are shown separately in the dashboard.
"""
import json

import streamlit as st

THREE_VERSION = "0.170.0"

# Lighting presets: (key intensity, hemi intensity, key colour, key elevation, side light, occluder)
LIGHTING = {
    "clean":               dict(label="Clean",               key=2.6, hemi=0.9, color="#ffffff", elev=1.00, side=0.0, shadow=0),
    "brightness_down":     dict(label="Brightness ↓",        key=0.9, hemi=0.3, color="#dfe7ff", elev=1.00, side=0.0, shadow=0),
    "brightness_10":       dict(label="Brightness −10%",     key=2.3, hemi=0.8, color="#ffffff", elev=1.00, side=0.0, shadow=0),
    "brightness_25":       dict(label="Brightness −25%",     key=1.9, hemi=0.65, color="#f4f6ff", elev=1.00, side=0.0, shadow=0),
    "brightness_50":       dict(label="Brightness −50%",     key=1.2, hemi=0.42, color="#e8edff", elev=1.00, side=0.0, shadow=0),
    "brightness_up":       dict(label="Brightness ↑",        key=4.2, hemi=1.4, color="#fffaf0", elev=1.00, side=0.0, shadow=0),
    "overexposure":        dict(label="Overexposure",        key=6.5, hemi=2.2, color="#fff6e0", elev=1.00, side=0.0, shadow=0),
    "high_exposure":       dict(label="High exposure",       key=5.5, hemi=1.9, color="#fff6e0", elev=1.00, side=0.0, shadow=0),
    "underexposure":       dict(label="Underexposure",       key=0.55, hemi=0.18, color="#c9d6ff", elev=1.00, side=0.0, shadow=0),
    "gamma_random":        dict(label="Gamma shift",         key=2.4, hemi=0.7, color="#ffd9a8", elev=0.95, side=0.0, shadow=0),
    "gamma_variation":     dict(label="Gamma shift",         key=2.4, hemi=0.7, color="#ffd9a8", elev=0.95, side=0.0, shadow=0),
    "contrast_low":        dict(label="Low contrast",        key=1.0, hemi=1.6, color="#e6ecf5", elev=1.00, side=0.0, shadow=0),
    "shadow_soft":         dict(label="Shadow",              key=2.8, hemi=0.35, color="#ffffff", elev=0.55, side=0.0, shadow=1),
    "shadow":              dict(label="Shadow",              key=2.8, hemi=0.35, color="#ffffff", elev=0.55, side=0.0, shadow=1),
    "uneven_illumination": dict(label="Uneven illumination", key=0.8, hemi=0.3, color="#ffffff", elev=1.00, side=9.0, shadow=0),
    "brightness_gamma":    dict(label="Brightness + gamma",  key=1.4, hemi=0.5, color="#ffcf9e", elev=0.95, side=0.0, shadow=0),
    "combined":            dict(label="Combined shift",      key=1.3, hemi=0.4, color="#ffcf9e", elev=0.6, side=5.0, shadow=1),
}
CYCLE = ["clean", "brightness_50", "overexposure", "shadow", "uneven_illumination", "underexposure", "gamma_variation", "combined"]

_TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8">
<style>
html,body{margin:0;height:100%;background:transparent;overflow:hidden;font-family:Inter,system-ui,sans-serif}
#wrap{position:relative;width:100%;height:100%;border-radius:18px;overflow:hidden;
 background:radial-gradient(120% 90% at 70% 0%,#13213a 0%,#0a111d 55%,#070b12 100%);border:1px solid rgba(148,163,184,.14)}
canvas{display:block;width:100%;height:100%;outline:none}
.hud{position:absolute;font:600 11px 'JetBrains Mono',ui-monospace,monospace;letter-spacing:.12em;color:#cfe3f1;pointer-events:none}
.tl{top:14px;left:16px}.tr{top:14px;right:16px;text-align:right}.bl{bottom:12px;left:16px;color:#7f93a8;font-weight:500}
.pill{display:inline-block;padding:6px 10px;border-radius:999px;background:rgba(10,17,29,.72);border:1px solid rgba(148,163,184,.2);backdrop-filter:blur(8px)}
.dot{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:7px;vertical-align:1px;background:#2DD4BF;box-shadow:0 0 10px #2DD4BF}
#light{color:#fff}
.row{margin-top:8px}
.g{color:#2DD4BF}.r{color:#F43F5E}
@media (max-width:640px){.tr{display:none}.bl{display:none}.hud{font-size:10px}}
#fallback{display:none;position:absolute;inset:0;align-items:center;justify-content:center;color:#8A9BB0;font-size:14px}
</style>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@__V__/build/three.module.min.js",
"three/addons/":"https://cdn.jsdelivr.net/npm/three@__V__/examples/jsm/"}}</script>
</head><body><div id="wrap">
<div class="hud tl"><span class="pill"><span class="dot"></span>LIVE · LIGHTING <span id="light">—</span></span>
 <div class="row"><span class="pill">INSPECTED <span id="n">0</span> · <span class="g">PASS <span id="p">0</span></span> · <span class="r">FLAG <span id="f">0</span></span></span></div></div>
<div class="hud tr"><span class="pill">__TAG__</span></div>
<div class="hud bl">DRAG TO ORBIT · ILLUSTRATIVE SCENE</div>
<div id="fallback">3D view unavailable in this browser.</div>
</div>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';

const CFG = __CFG__;
const wrap = document.getElementById('wrap');
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

let renderer;
try { renderer = new THREE.WebGLRenderer({antialias:true, alpha:true, powerPreference:'high-performance'}); }
catch(e){ document.getElementById('fallback').style.display='flex'; throw e; }
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
wrap.prepend(renderer.domElement);

const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0x070b12, 16, 34);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.35;

const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100);
camera.position.set(CFG.compact ? 7.5 : 9.5, CFG.compact ? 4.6 : 5.4, CFG.compact ? 8.5 : 10.5);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 1.1, 0);
controls.enableDamping = true; controls.enableZoom = false; controls.enablePan = false;
controls.minPolarAngle = 0.35; controls.maxPolarAngle = 1.38;
controls.autoRotate = !reduce; controls.autoRotateSpeed = 0.45;

// ---------- lights ----------
const hemi = new THREE.HemisphereLight(0xbfd9ff, 0x0b1220, 0.9); scene.add(hemi);
const key = new THREE.DirectionalLight(0xffffff, 2.6);
key.castShadow = true; key.shadow.mapSize.set(1024, 1024);
Object.assign(key.shadow.camera, {left:-9, right:9, top:6, bottom:-6, near:1, far:30});
key.shadow.bias = -0.0005; key.shadow.radius = 4;
scene.add(key); scene.add(key.target);
const side = new THREE.PointLight(0xffe2b0, 0, 14, 1.6); side.position.set(-6.5, 2.4, 1.5); scene.add(side);
const rim = new THREE.DirectionalLight(0x818cf8, 0.8); rim.position.set(-6, 5, -8); scene.add(rim);

// ---------- floor ----------
const floor = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.MeshStandardMaterial({color:0x0b1220, roughness:.92, metalness:.05}));
floor.rotation.x = -Math.PI/2; floor.receiveShadow = true; scene.add(floor);
const grid = new THREE.GridHelper(60, 60, 0x1d4b52, 0x13233a); grid.position.y = 0.002;
grid.material.transparent = true; grid.material.opacity = .45; scene.add(grid);

// ---------- conveyor ----------
const L = 14, W = 1.9, H = 0.9;
const frameMat = new THREE.MeshStandardMaterial({color:0x2a3646, metalness:.75, roughness:.35});
const accentMat = new THREE.MeshStandardMaterial({color:0x2dd4bf, emissive:0x2dd4bf, emissiveIntensity:.55, metalness:.3, roughness:.4});
const bed = new THREE.Mesh(new THREE.BoxGeometry(L, .22, W), frameMat); bed.position.y = H; bed.castShadow = bed.receiveShadow = true; scene.add(bed);
for (const z of [-W/2-.06, W/2+.06]) {
  const rail = new THREE.Mesh(new THREE.BoxGeometry(L, .14, .08), frameMat); rail.position.set(0, H+.16, z); rail.castShadow = true; scene.add(rail);
  const strip = new THREE.Mesh(new THREE.BoxGeometry(L, .025, .085), accentMat); strip.position.set(0, H+.245, z); scene.add(strip);
}
for (let x = -L/2+.6; x <= L/2-.6; x += 2.2) for (const z of [-W/2+.15, W/2-.15]) {
  const leg = new THREE.Mesh(new THREE.BoxGeometry(.12, H, .12), frameMat); leg.position.set(x, H/2, z); leg.castShadow = true; scene.add(leg);
}
const bc = document.createElement('canvas'); bc.width = 512; bc.height = 64; const g2 = bc.getContext('2d');
g2.fillStyle = '#1a222d'; g2.fillRect(0,0,512,64);
for (let i = 0; i < 16; i++) { g2.fillStyle = i%2 ? '#202a37' : '#18202a'; g2.fillRect(i*32,0,32,64); g2.fillStyle='#2b3746'; g2.fillRect(i*32,0,2,64); }
const beltTex = new THREE.CanvasTexture(bc); beltTex.wrapS = beltTex.wrapT = THREE.RepeatWrapping; beltTex.repeat.set(6, 1); beltTex.colorSpace = THREE.SRGBColorSpace;
const belt = new THREE.Mesh(new THREE.PlaneGeometry(L, W), new THREE.MeshStandardMaterial({map:beltTex, roughness:.85, metalness:.1}));
belt.rotation.x = -Math.PI/2; belt.position.y = H+.112; belt.receiveShadow = true; scene.add(belt);
const rollers = [];
for (const x of [-L/2, L/2]) { const r = new THREE.Mesh(new THREE.CylinderGeometry(.16,.16,W+.1,24), frameMat); r.rotation.x = Math.PI/2; r.position.set(x, H, 0); scene.add(r); rollers.push(r); }

// ---------- inspection gantry ----------
const gantry = new THREE.Group(); scene.add(gantry);
const postMat = new THREE.MeshStandardMaterial({color:0x334155, metalness:.8, roughness:.3});
for (const z of [-W/2-.45, W/2+.45]) { const p = new THREE.Mesh(new THREE.BoxGeometry(.16, 3.6, .16), postMat); p.position.set(0, 1.8, z); p.castShadow = true; gantry.add(p); }
const beam = new THREE.Mesh(new THREE.BoxGeometry(.24, .24, W+1.1), postMat); beam.position.set(0, 3.6, 0); beam.castShadow = true; gantry.add(beam);
const camBody = new THREE.Mesh(new THREE.BoxGeometry(.5, .38, .42), new THREE.MeshStandardMaterial({color:0x0f172a, metalness:.6, roughness:.3}));
camBody.position.set(0, 3.3, 0); gantry.add(camBody);
const lens = new THREE.Mesh(new THREE.CylinderGeometry(.13, .16, .22, 32), new THREE.MeshStandardMaterial({color:0x111827, metalness:.9, roughness:.15}));
lens.position.set(0, 3.03, 0); gantry.add(lens);
const lensGlow = new THREE.Mesh(new THREE.CircleGeometry(.1, 32), new THREE.MeshBasicMaterial({color:0x2dd4bf}));
lensGlow.rotation.x = Math.PI/2; lensGlow.position.set(0, 2.915, 0); gantry.add(lensGlow);
const coneMat = new THREE.MeshBasicMaterial({color:0x2dd4bf, transparent:true, opacity:.10, blending:THREE.AdditiveBlending, depthWrite:false, side:THREE.DoubleSide});
const cone = new THREE.Mesh(new THREE.ConeGeometry(.95, 1.85, 48, 1, true), coneMat); cone.position.set(0, 1.99, 0); gantry.add(cone);
const scanRing = new THREE.Mesh(new THREE.TorusGeometry(.52, .025, 12, 64), new THREE.MeshBasicMaterial({color:0x2dd4bf, transparent:true, opacity:0}));
scanRing.rotation.x = Math.PI/2; scene.add(scanRing);
const spot = new THREE.SpotLight(0x9ff5ea, 0, 6, .5, .6, 1.2); spot.position.set(0, 2.9, 0); spot.target.position.set(0, H, 0); scene.add(spot, spot.target);

// occluder panel that casts the "shadow" condition across the belt
const occ = new THREE.Mesh(new THREE.BoxGeometry(2.6, .05, 1.6), new THREE.MeshStandardMaterial({color:0x111827, roughness:.8}));
occ.position.set(-2.4, 4.6, .6); occ.castShadow = true; occ.visible = false; scene.add(occ);

// ---------- bottles ----------
const prof = [[0,0],[.36,0],[.4,.04],[.4,.95],[.36,1.1],[.22,1.28],[.15,1.42],[.15,1.62],[.18,1.66],[.18,1.74],[0,1.74]].map(([x,y]) => new THREE.Vector2(x,y));
const bottleGeo = new THREE.LatheGeometry(prof, 48);
const capGeo = new THREE.CylinderGeometry(.19, .19, .14, 32);
const defectGeo = new THREE.SphereGeometry(.1, 16, 12);
const N = 7, spacing = L / N, bottles = [];
const pattern = [0,1,0,0,1,0,1];
for (let i = 0; i < N; i++) {
  const grp = new THREE.Group();
  const mat = new THREE.MeshPhysicalMaterial({color:0x8fd1c3, metalness:0, roughness:.08, transmission:.0, transparent:true, opacity:.62,
    clearcoat:1, clearcoatRoughness:.05, ior:1.45, emissive:0x000000});
  const b = new THREE.Mesh(bottleGeo, mat); b.castShadow = true; grp.add(b);
  const cap = new THREE.Mesh(capGeo, new THREE.MeshStandardMaterial({color:0x1f2937, metalness:.5, roughness:.4})); cap.position.y = 1.78; grp.add(cap);
  const d = new THREE.Mesh(defectGeo, new THREE.MeshStandardMaterial({color:0x3b1a12, roughness:.9})); d.scale.set(1.4,.6,1); d.position.set(.3,.55,.22); d.visible = !!pattern[i]; grp.add(d);
  grp.position.set(-L/2 + .6 + i*spacing, H+.112, 0);
  grp.userData = {mat, defect: !!pattern[i], scanned:false, flash:0};
  scene.add(grp); bottles.push(grp);
}

// ---------- lighting state ----------
const P = CFG.presets;
const cur = {key:2.6, hemi:.9, side:0, elev:1, col:new THREE.Color('#ffffff'), shadow:0};
let target = P[CFG.mode === 'cycle' ? CFG.cycle[0] : CFG.mode] || P.clean;
let cycleIdx = 0, cycleT = 0;
const lightEl = document.getElementById('light');
function setTarget(name){ target = P[name] || P.clean; lightEl.textContent = target.label.toUpperCase(); }
setTarget(CFG.mode === 'cycle' ? CFG.cycle[0] : CFG.mode);

let nI = 0, nP = 0, nF = 0;
const nEl = document.getElementById('n'), pEl = document.getElementById('p'), fEl = document.getElementById('f');

// ---------- loop ----------
const clock = new THREE.Clock();
let running = true;
function resize(){ const w = wrap.clientWidth, h = wrap.clientHeight; renderer.setSize(w, h, false); camera.aspect = w/h; camera.updateProjectionMatrix(); }
new ResizeObserver(resize).observe(wrap); resize();
new IntersectionObserver(([e]) => { running = e.isIntersecting; if (running) clock.getDelta(); }).observe(wrap);

const tmpC = new THREE.Color();
function frame(){
  requestAnimationFrame(frame);
  if (!running) return;
  const dt = Math.min(clock.getDelta(), .05);
  const v = reduce ? 0 : 0.9 * CFG.speed;

  if (CFG.mode === 'cycle' && !reduce) { cycleT += dt; if (cycleT > 4.2) { cycleT = 0; cycleIdx = (cycleIdx+1) % CFG.cycle.length; setTarget(CFG.cycle[cycleIdx]); } }
  const k = 1 - Math.exp(-dt*3.2);
  cur.key += (target.key - cur.key)*k; cur.hemi += (target.hemi - cur.hemi)*k; cur.side += (target.side - cur.side)*k;
  cur.elev += (target.elev - cur.elev)*k; cur.shadow += (target.shadow - cur.shadow)*k; cur.col.lerp(tmpC.set(target.color), k);
  key.intensity = cur.key; key.color.copy(cur.col); hemi.intensity = cur.hemi; side.intensity = cur.side;
  const ang = 0.35 + 0.9*cur.elev; key.position.set(4.5*Math.cos(ang), 9*Math.sin(ang), 3.5); key.target.position.set(0, H, 0);
  occ.visible = cur.shadow > .05; occ.position.y = 4.6 + (1-cur.shadow)*3;
  renderer.toneMappingExposure = 0.85 + 0.06*cur.key;

  beltTex.offset.x -= v*dt/ (L/6);
  for (const r of rollers) r.rotation.y -= v*dt/.16;

  let scanning = false;
  for (const b of bottles) {
    b.position.x += v*dt;
    if (b.position.x > L/2 - .4) { b.position.x -= L - .4; b.userData.scanned = false; }
    const u = b.userData;
    if (!u.scanned && Math.abs(b.position.x) < .08) {
      u.scanned = true; u.flash = 1; nI++; if (u.defect) nF++; else nP++;
      nEl.textContent = nI; pEl.textContent = nP; fEl.textContent = nF;
      scanRing.material.color.set(u.defect ? 0xf43f5e : 0x2dd4bf); scanRing.userData.t = 0;
    }
    if (Math.abs(b.position.x) < .75) scanning = true;
    u.flash = Math.max(0, u.flash - dt*1.2);
    u.mat.emissive.set(u.defect ? 0xf43f5e : 0x2dd4bf).multiplyScalar(u.flash*.6);
  }
  if (scanRing.userData.t !== undefined) {
    const t = scanRing.userData.t += dt*1.4;
    scanRing.position.set(0, H + .11 + 1.8*Math.min(t,1), 0); scanRing.material.opacity = Math.max(0, 1 - t);
    scanRing.scale.setScalar(1 + .15*t);
  }
  const pulse = scanning ? .2 : .08;
  coneMat.opacity += (pulse - coneMat.opacity)*k*2; spot.intensity = scanning ? 18 : 4;

  controls.update(dt);
  renderer.render(scene, camera);
}
if (reduce) { for (const b of bottles) b.userData.scanned = true; }
frame();
</script></body></html>
"""


def inspection_scene(mode="cycle", speed=1.0, height=460, compact=False, tag="PATCHCORE · RESNET-50"):
    """Render the 3D inspection line. ``mode`` is 'cycle' or a lighting-condition name."""
    cfg = {"mode": mode if (mode == "cycle" or mode in LIGHTING) else "clean", "speed": float(speed),
           "compact": bool(compact), "presets": LIGHTING, "cycle": CYCLE}
    page = (_TEMPLATE.replace("__V__", THREE_VERSION).replace("__CFG__", json.dumps(cfg))
            .replace("__TAG__", tag))
    if hasattr(st, "iframe"):
        st.iframe(page, height=height)
    else:  # Streamlit < 1.52
        import streamlit.components.v1 as components
        components.html(page, height=height, scrolling=False)
