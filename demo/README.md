# Class demo — frontend + backend views together

One page, two halves:

- **Frontend (left): operator station.** Pick a bottle, change the factory lighting, press **Inspect**. You see the camera image, both models' anomaly heatmaps, PASS/REJECT, and whether each call was right.
- **Backend (right): engineering console.** The same request seen from the server: per-stage latency through the pipeline, the live server log, the raw API request/response JSON, the model registry, and the research results chart.

Use **Split view / Frontend only / Backend only** (top right) to switch between them on the projector.

## Start it

Double-click `demo/start_demo.command`, or from the project root:

```sh
source .venv/bin/activate
python demo/server.py          # opens your browser automatically (uses 8001, 8002… if 8000 is busy)
```

The first launch takes about 10 s while both checkpoints load. Every inspection after that runs real inference with the trained models (~0.3 s on CPU).

**Backup:** if Python won't start on the presentation machine, open `demo/demo_offline.html` in any browser. It replays 60 recorded real inferences (10 bottles × 6 lighting conditions). The status pill turns yellow ("OFFLINE replay") so the source stays clear.

## Suggested 5-minute run-of-show

1. **Clean, defective bottle** (e.g. `broken_large 000`). Both models reject it, and the heatmap matches the pink ground-truth outline. *"On clean images both models are perfect."*
2. **Switch to Shadow, same bottle.** Point at the backend: same pipeline and latency, different memory bank. Both still catch the defect.
3. **Filter: Good → `good 000`, Shadow, threshold = Clean-calibrated.** Both models REJECT a good bottle (false alarm). Model A scores ~33 and Model B ~20.6 against ~20.2. *"Model B's score barely moves under shadow, but the threshold was set on clean images."*
4. **Flip Decision threshold → Lighting-aware.** Both now PASS. Go to **Backend only → Research results → Shadow** and show the 2×2 table:
   - Model B + lighting-aware threshold: 0/20 false alarms, 10/63 missed, worst-condition balanced accuracy **0.50 → 0.92**.
   - Model A recalibrated the same way misses 51 of 63. *"The augmented memory bank makes normal scores stable under lighting, and only then does a lighting-aware threshold work. Neither piece works alone."*
5. **Own the cost.** Nine of the 10 misses are subtle contamination defects (score 21–28 vs threshold 27.9). That's the honest trade-off and your next step: per-defect analysis, or a lighting-conditioned threshold.
6. **Run line** to finish, with the lighting-aware threshold on.

## Files

| File | Purpose |
|---|---|
| `server.py` | Python standard-library HTTP backend; loads both checkpoints, `/api/inspect`, `/api/logs`, `/api/health`, `/api/metrics` |
| `index.html` | The split-screen UI (no internet or CDN needed) |
| `build_offline.py` | Regenerates `demo_offline.html` from real backend responses |
| `demo_offline.html` | Self-contained backup demo |
| `start_demo.command` | macOS double-click launcher |
