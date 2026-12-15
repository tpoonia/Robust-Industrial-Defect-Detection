import sys
from pathlib import Path

# Streamlit executes this file with ``dashboard/`` as the script directory.
# Add the repository root so the ``src`` and ``dashboard`` packages resolve when the
# app is launched with ``streamlit run dashboard/app.py`` from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import time

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from dashboard.components.scene3d import inspection_scene
from dashboard.components.theme import (ACCENT, DANGER, MODEL_COLORS, MODEL_LABELS, MUTED, WARN,
                                         hero, inject_theme, kpi, section, verdict)
from src.augmentation.lighting_augmentation import apply_lighting
from src.data.mvtec import categories, samples

st.set_page_config(page_title="Factory Vision · Lighting-Robust Defect Detection", page_icon="◈", layout="wide")
inject_theme()

RESULTS = Path("experiments/results")
FACTORY_CONDITIONS = ["clean", "brightness_10", "brightness_25", "brightness_50", "brightness_up", "overexposure",
                      "underexposure", "gamma_random", "contrast_low", "shadow_soft", "uneven_illumination", "brightness_gamma"]
UPLOAD_CONDITIONS = ["clean", "brightness_10", "brightness_25", "brightness_50", "brightness_up", "high_exposure",
                     "gamma_random", "contrast_low", "shadow_soft", "uneven_illumination", "brightness_gamma"]
LAB_CONDITIONS = ["brightness_down", "brightness_up", "gamma_low", "gamma_high", "contrast_low", "shadow_soft",
                  "uneven_illumination", "overexposure", "underexposure", "brightness_gamma", "shadow_contrast"]


def pretty(name):
    return name.replace("_", " ").replace("gamma random", "gamma shift").capitalize()


# ----------------------------------------------------------------------------- data
@st.cache_data
def load_comparison():
    p = RESULTS / "robustness_comparison.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_calibration():
    p = RESULTS / "threshold_calibration_comparison.json"
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def test_samples(category):
    return [(str(p), int(label), kind) for p, label, kind in samples(category, "test")]


@st.cache_resource(show_spinner="Loading PatchCore checkpoint…")
def detector_for(variant):
    from dashboard.components.patchcore import checkpoint_for, load_detector
    cp = checkpoint_for(variant)
    if not cp.exists():
        return None
    return load_detector(str(cp))


def inspect(image, variant, condition, seed, severity=0.4):
    from dashboard.components.patchcore import run_inspection
    loaded = detector_for(variant)
    if loaded is None:
        return None
    detector, device = loaded
    started = time.perf_counter()
    result = run_inspection(image, detector, device, condition, seed=seed, severity=severity)
    result["elapsed_ms"] = (time.perf_counter() - started) * 1000
    result["variant"] = variant
    return result


# ----------------------------------------------------------------------------- visuals
def heatmap_rgb(values):
    array = np.asarray(values, dtype=np.float32)
    lo = float(np.min(array)); hi = float(np.quantile(array, .995))
    normalized = np.clip((array - lo) / (hi - lo + 1e-8), 0, 1)
    return (matplotlib.colormaps["inferno"](normalized)[..., :3] * 255).astype(np.uint8)


def overlay(image, amap, alpha=.55):
    base = np.asarray(image.convert("RGB").resize(amap.shape[::-1]), dtype=np.float32)
    heat = heatmap_rgb(amap).astype(np.float32)
    return Image.fromarray(np.clip(base * (1 - alpha) + heat * alpha, 0, 255).astype(np.uint8))


TERRAIN = [[0, "#0b1220"], [.35, "#134e4a"], [.6, "#2dd4bf"], [.8, "#f59e0b"], [1, "#f43f5e"]]


def surface_figure(amap, threshold, title, height=360):
    a = np.asarray(amap, dtype=np.float32)
    step = max(1, a.shape[0] // 72)
    z = a[::step, ::step]
    fig = go.Figure()
    fig.add_surface(z=z, colorscale=TERRAIN, showscale=False, cmin=float(z.min()), cmax=max(float(z.max()), threshold * 1.05),
                    lighting=dict(ambient=.55, diffuse=.8, specular=.25, roughness=.6), contours_z=dict(show=True, usecolormap=True, project_z=True, width=1),
                    hovertemplate="score %{z:.2f}<extra></extra>")
    plane = np.full_like(z, threshold)
    fig.add_surface(z=plane, colorscale=[[0, "rgba(244,63,94,.28)"], [1, "rgba(244,63,94,.28)"]], showscale=False, opacity=.35,
                    hovertemplate=f"threshold {threshold:.2f}<extra></extra>")
    axis = dict(showgrid=False, zeroline=False, showticklabels=False, title="", showbackground=False)
    fig.update_layout(
        title=dict(text=title, font=dict(family="Space Grotesk, system-ui, sans-serif", size=13, color="#AFC0D3"), x=.02, y=.97),
        height=height, margin=dict(l=0, r=0, t=34, b=0), paper_bgcolor="rgba(0,0,0,0)",
        scene=dict(xaxis=axis, yaxis=axis, zaxis=axis,
                   aspectratio=dict(x=1.15, y=1.15, z=.6), camera=dict(eye=dict(x=.95, y=-.95, z=.72), center=dict(x=0, y=0, z=-.12)), bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def style_fig(fig, height=380):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#CBD5E1", size=12), margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(148,163,184,.08)", zeroline=False), yaxis=dict(gridcolor="rgba(148,163,184,.1)", zeroline=False),
        hoverlabel=dict(bgcolor="#0F1724", font_family="Inter"),
    )
    return fig


def auroc_chart(df, metric="image_auroc", height=400):
    pivot = df.pivot_table(index="condition", columns="model", values=metric)
    pivot = pivot.sort_values("baseline")
    fig = go.Figure()
    for model in ["baseline", "robust"]:
        if model in pivot:
            fig.add_bar(y=[pretty(c) for c in pivot.index], x=pivot[model], name=MODEL_LABELS[model], orientation="h",
                        marker=dict(color=MODEL_COLORS[model], line=dict(width=0)), hovertemplate="%{y}: %{x:.3f}<extra>" + MODEL_LABELS[model] + "</extra>")
    lo = max(0.0, float(np.nanmin(pivot.values)) - .05)
    fig.update_layout(barmode="group", bargap=.28, xaxis=dict(range=[lo, 1.005], title=pretty(metric).replace("auroc", "AUROC")))
    return style_fig(fig, height)


def sample_picker(key, category="bottle"):
    rows = test_samples(category)
    labels = [f"{Path(p).parent.name.replace('_', ' ')} · {Path(p).stem}" for p, _, _ in rows]
    choice = st.selectbox("Or pick a test bottle", range(len(rows)), format_func=lambda i: labels[i], key=key)
    return rows[choice]


# ----------------------------------------------------------------------------- shell
cmp_df = load_comparison()
calib = load_calibration()

top_l, top_r = st.columns([1, 1])
top_l.markdown('<div class="fv-eyebrow" style="padding-top:.4rem">◈ FACTORY VISION</div>', unsafe_allow_html=True)
top_r.markdown('<div style="text-align:right" class="fv-note">MVTec AD · Bottle · PatchCore + ResNet-50</div>', unsafe_allow_html=True)

tabs = st.tabs(["Overview", "Live inspection", "Inspect an image", "Lighting lab", "Results", "Presentation"])

# ============================================================================ OVERVIEW
with tabs[0]:
    left, right = st.columns([5, 7], gap="large")
    with left:
        hero(
            "Industrial anomaly detection · lighting robustness",
            "Defect detection that survives changing light.",
            "Factory lighting drifts: shadows, glare, dim shifts. We trained two PatchCore detectors on the same normal bottles, "
            "one on clean images and one on lighting-augmented images, and tested both under 12 controlled illumination conditions.",
            chips=["<b>83</b> test bottles", "<b>12</b> lighting conditions", "<b>2</b> models · A/B", "<b>996</b> decisions per model"],
        )
    with right:
        inspection_scene(mode="cycle", speed=1.0, height=430)

    section("Headline results")
    if cmp_df is not None:
        piv = cmp_df.pivot_table(index="condition", columns="model", values="image_auroc")
        pix = cmp_df.pivot_table(index="condition", columns="model", values="pixel_auroc")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi("Shadow · image AUROC",
                f'<span class="from">{piv.loc["shadow","baseline"]:.2f}</span><span class="arrow">→</span>{piv.loc["shadow","robust"]:.2f}',
                "Hardest condition. Lighting augmentation recovers the ranking of good vs defective bottles.")
        with c2:
            kpi("Combined shift · AUROC",
                f'<span class="from">{piv.loc["combined","baseline"]:.2f}</span><span class="arrow">→</span>{piv.loc["combined","robust"]:.3f}',
                "Random mix of exposure, gamma, shadow and uneven light.")
        with c3:
            if calib:
                s = calib["summary"]
                kpi("Worst-case balanced accuracy",
                    f'<span class="from">{s["baseline/clean"]["worst_balanced_accuracy"]:.2f}</span><span class="arrow">→</span>{s["robust/lighting_aware"]["worst_balanced_accuracy"]:.2f}',
                    f'Model B + lighting-aware thresholds: <b>{s["robust/lighting_aware"]["total_false_alarms"]}</b> false alarms across all conditions.')
        with c4:
            kpi("Clean performance",
                f'{piv.loc["clean","baseline"]:.2f}<span class="arrow">/</span>{piv.loc["clean","robust"]:.2f}',
                f'Image AUROC A / B on clean images. Pixel AUROC {pix.loc["clean","baseline"]:.3f}. Robustness costs nothing on clean data.')

    section("How it works")
    st.markdown("""
<div class="fv-pipeline">
 <div class="fv-step"><div class="n">01</div><div class="t">Normal-only data</div><div class="d">Only official MVTec <code>train/good</code> bottles are used for fitting.</div></div>
 <div class="fv-step"><div class="n">02</div><div class="t">Lighting augmentation</div><div class="d">Model B adds brightness, gamma, contrast, shadow and uneven-light variants.</div></div>
 <div class="fv-step"><div class="n">03</div><div class="t">ResNet-50 features</div><div class="d">Frozen ImageNet backbone, layer 2+3 patch embeddings at 256 px.</div></div>
 <div class="fv-step"><div class="n">04</div><div class="t">PatchCore memory</div><div class="d">Nearest-neighbour distance to normal patches gives a per-pixel anomaly map.</div></div>
 <div class="fv-step"><div class="n">05</div><div class="t">Calibrated decision</div><div class="d">Thresholds from held-out normal images, fixed across all test conditions.</div></div>
</div>""", unsafe_allow_html=True)

    if cmp_df is not None:
        section("Where lighting breaks the clean-trained model")
        st.plotly_chart(auroc_chart(cmp_df), width="stretch", config={"displayModeBar": False})
        st.markdown('<div class="fv-note">Image AUROC per condition on the same 83 test bottles. Shadow and combined shifts are where Model A collapses and Model B holds.</div>', unsafe_allow_html=True)

# ============================================================================ LIVE INSPECTION
with tabs[1]:
    st.markdown("## Live inspection line")
    st.markdown('<div class="fv-note">The 3D line and belt are illustrative. Every verdict, score and heatmap below is real checkpoint inference on a genuine MVTec test image.</div>', unsafe_allow_html=True)
    try:
        cats = categories()
    except Exception as e:
        cats = []
        st.warning(str(e))
    if cats:
        c1, c2, c3, c4 = st.columns([1.1, 1.3, 1, 1])
        category = c1.selectbox("Product", cats, key="factory_cat", disabled=len(cats) == 1)
        model_name = c2.selectbox("Inspection model", ["compare both", "robust", "baseline"], key="factory_model",
                                  format_func=lambda m: "Compare A vs B" if m == "compare both" else MODEL_LABELS[m])
        condition = c3.selectbox("Lighting", FACTORY_CONDITIONS, key="factory_lighting", format_func=pretty)
        severity = c4.slider("Severity", 0.0, 1.0, .4, .05, key="factory_severity")

        rows = test_samples(category)
        n_rows = len(rows)
        st.session_state.setdefault("factory_bottle", 1)
        b1, b2, b3, b4, b5 = st.columns([1.3, .8, .8, .8, 1.6])
        if b1.button("▶ Inspect next bottle", type="primary", width="stretch"):
            st.session_state["factory_bottle"] = st.session_state["factory_bottle"] % n_rows + 1
            st.session_state["factory_running"] = True
        if b2.button("Start", width="stretch"):
            st.session_state["factory_running"] = True
        if b3.button("Pause", width="stretch"):
            st.session_state["factory_running"] = False
        if b4.button("Reset", width="stretch"):
            st.session_state["factory_running"] = False
            st.session_state["factory_bottle"] = 1
            st.session_state["inspection_history"] = []
            st.session_state["counted_samples"] = set()
            for k in ("inspected_count", "correct_count", "missed_defects", "false_alarms"):
                st.session_state[k] = 0
        speed = b5.slider("Belt speed", .5, 2.5, 1.0, .1, key="factory_speed")
        running = st.session_state.get("factory_running", False)
        inspection_scene(mode=condition, speed=speed if running else 0.25, height=360, compact=True,
                         tag="CAMERA ZONE · " + ("RUNNING" if running else "IDLE"))
        idx = st.slider("Bottle on the belt", 1, n_rows, key="factory_bottle") - 1

        if st.session_state.get("factory_running", False):
            path, label, kind = rows[idx]
            with Image.open(path) as im:
                source = im.convert("RGB")
            variants = ["baseline", "robust"] if model_name == "compare both" else [model_name]
            results = []
            for variant in variants:
                try:
                    r = inspect(source, variant, condition, seed=23 + idx, severity=severity)
                    if r is None:
                        st.warning(f"{MODEL_LABELS[variant]} checkpoint not found.")
                    else:
                        results.append(r)
                except Exception as e:
                    st.error(f"{MODEL_LABELS[variant]} inference failed: {e}")
            lit = results[0]["image"] if results else apply_lighting(source, condition, severity, 23 + idx)

            truth = f"DEFECT · {kind.replace('_', ' ').upper()}" if label else "GOOD"
            section(f"Bottle {idx + 1} / {n_rows} · ground truth: {truth} · lighting: {pretty(condition)}")
            show3d = st.toggle("Show anomaly maps as 3D terrain", value=True, key="factory_3d")
            cols = st.columns([1] + [1.25] * max(1, len(results)), gap="medium")
            cols[0].image(lit, caption="Camera frame (after lighting shift)", width="stretch")
            for col, r in zip(cols[1:], results):
                with col:
                    pred = r["predicted_label"]; correct = int(label) == pred
                    verdict(MODEL_LABELS[r["variant"]], pred, correct,
                            f"score {r['score']:.2f} / thr {r['threshold']:.2f} · {r['elapsed_ms']:.0f} ms")
                    if show3d:
                        st.plotly_chart(surface_figure(r["anomaly_map"], r["pixel_threshold"], "Anomaly terrain · red plane = pixel threshold", 330),
                                        width="stretch", config={"displayModeBar": False}, key=f"surf_{r['variant']}")
                    else:
                        st.image(overlay(lit, r["anomaly_map"]), caption="Anomaly heatmap overlay", width="stretch")
                    st.caption(f"{r['anomalous_pixel_fraction']:.1%} of pixels exceed the calibrated pixel threshold {r['pixel_threshold']:.2f}.")

                    token = (r["variant"], condition, severity, idx)
                    counted = st.session_state.setdefault("counted_samples", set())
                    if token not in counted:
                        st.session_state["inspected_count"] = st.session_state.get("inspected_count", 0) + 1
                        st.session_state["correct_count"] = st.session_state.get("correct_count", 0) + int(correct)
                        st.session_state["missed_defects"] = st.session_state.get("missed_defects", 0) + int(label == 1 and pred == 0)
                        st.session_state["false_alarms"] = st.session_state.get("false_alarms", 0) + int(label == 0 and pred == 1)
                        counted.add(token)
                        hist = st.session_state.setdefault("inspection_history", [])
                        hist.append({"bottle": Path(path).name, "truth": "defect" if label else "good", "model": MODEL_LABELS[r["variant"]],
                                     "lighting": pretty(condition), "score": round(r["score"], 3), "verdict": "ANOMALY" if pred else "PASS",
                                     "correct": "✓" if correct else "✗"})
                        st.session_state["inspection_history"] = hist[-100:]

            section("Session")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Decisions", st.session_state.get("inspected_count", 0))
            m2.metric("Correct", st.session_state.get("correct_count", 0))
            m3.metric("Missed defects", st.session_state.get("missed_defects", 0))
            m4.metric("False alarms", st.session_state.get("false_alarms", 0))
            if st.session_state.get("inspection_history"):
                with st.expander("Decision log"):
                    st.dataframe(pd.DataFrame(st.session_state["inspection_history"][::-1]), width="stretch", hide_index=True)
        else:
            st.info("Press **▶ Inspect next bottle** to run both detectors on the bottle under the camera. The first run loads the models (~20 s).")

# ============================================================================ INSPECT AN IMAGE
with tabs[2]:
    st.markdown("## Inspect an image")
    a, b = st.columns([1, 1])
    upload = a.file_uploader("Upload a bottle image (PNG/JPG)", type=["png", "jpg", "jpeg"])
    with b:
        sample = sample_picker("inspect_sample")
        cond = st.selectbox("Apply a lighting condition", UPLOAD_CONDITIONS, key="upload_condition", format_func=pretty)
    original = Image.open(upload).convert("RGB") if upload else Image.open(sample[0]).convert("RGB")
    src_note = "your upload" if upload else f"test bottle {Path(sample[0]).name} ({'defect · ' + sample[2] if sample[1] else 'good'})"
    if st.button("Run both detectors", type="primary", key="run_upload"):
        st.session_state["upload_run"] = True
    lit_preview = apply_lighting(original, cond, seed=101)
    c0, c1, c2 = st.columns([.8, 1, 1], gap="medium")
    with c0:
        st.image(original, caption=f"Input · {src_note}", width="stretch")
        st.image(lit_preview, caption=f"After lighting: {pretty(cond)}", width="stretch")
    if not st.session_state.get("upload_run"):
        c1.info("Press **Run both detectors** to score this image with Model A and Model B.")
    else:
        for col, variant in zip([c1, c2], ["baseline", "robust"]):
            with col:
                try:
                    r = inspect(original, variant, cond, seed=101)
                except Exception as e:
                    st.error(f"Inference failed: {e}"); continue
                if r is None:
                    st.caption(f"{variant} checkpoint unavailable."); continue
                pred = r["predicted_label"]
                badge = "ANOMALY" if pred else "PASS"
                st.markdown(f'<div class="fv-verdict"><div><div class="name">{MODEL_LABELS[variant]}</div>'
                            f'<div class="meta">score {r["score"]:.2f} / thr {r["threshold"]:.2f}</div></div>'
                            f'<span class="fv-badge {"bad" if pred else "good"}">{badge}</span></div>', unsafe_allow_html=True)
                st.plotly_chart(surface_figure(r["anomaly_map"], r["pixel_threshold"], "Anomaly terrain", 300), width="stretch",
                                config={"displayModeBar": False}, key=f"up_surf_{variant}")
                st.image(overlay(r["image"], r["anomaly_map"]), caption="Heatmap overlay", width="stretch")

# ============================================================================ LIGHTING LAB
with tabs[3]:
    st.markdown("## Lighting augmentation lab")
    st.markdown('<div class="fv-note">These are the label-preserving transforms Model B saw during training. Brightness, gamma, contrast, shadows and uneven light change pixel values but not whether the bottle is defective.</div>', unsafe_allow_html=True)
    a, b = st.columns([1, 1])
    up = a.file_uploader("Upload an image", type=["png", "jpg", "jpeg"], key="aug_upload")
    with b:
        sample = sample_picker("lab_sample")
        sev = st.slider("Severity", 0.0, 1.0, .45, .05, key="lab_sev")
    src = Image.open(up).convert("RGB") if up else Image.open(sample[0]).convert("RGB")
    grid = st.columns(4, gap="small")
    grid[0].image(src, caption="Original", width="stretch")
    for i, n in enumerate(LAB_CONDITIONS):
        grid[(i + 1) % 4].image(apply_lighting(src, n, sev, seed=44), caption=pretty(n), width="stretch")

# ============================================================================ RESULTS
with tabs[4]:
    st.markdown("## Experimental results")
    if cmp_df is None:
        st.info("No experimental results yet. Run scripts/run_project.py after dataset setup and training.")
    else:
        metrics = [c for c in ["image_auroc", "pixel_auroc", "image_f1", "image_accuracy", "pixel_pro_auc_fpr_0_30"] if c in cmp_df.columns]
        m = st.segmented_control("Metric", metrics, default="image_auroc", format_func=lambda c: c.replace("_", " ").replace("auroc", "AUROC").replace("pro auc fpr 0 30", "PRO-AUC"), key="res_metric") or "image_auroc"
        st.plotly_chart(auroc_chart(cmp_df, m, 440), width="stretch", config={"displayModeBar": False})

        if calib:
            section("Threshold calibration · balanced accuracy per condition")
            res = pd.DataFrame(calib["results"])
            fig = go.Figure()
            styles = {("baseline", "clean"): (WARN, "dot"), ("baseline", "lighting_aware"): (WARN, "solid"),
                      ("robust", "clean"): (ACCENT, "dot"), ("robust", "lighting_aware"): (ACCENT, "solid")}
            order = [c for c in res["condition"].drop_duplicates()]
            for (model, cal), (color, dash) in styles.items():
                part = res[(res.model == model) & (res.calibration == cal)].set_index("condition").reindex(order)
                fig.add_scatter(x=[pretty(c) for c in order], y=part["balanced_accuracy"], mode="lines+markers",
                                name=f"{'A' if model == 'baseline' else 'B'} · {'lighting-aware' if cal == 'lighting_aware' else 'clean'} threshold",
                                line=dict(color=color, dash=dash, width=2.5), marker=dict(size=7))
            fig.update_yaxes(range=[.45, 1.02], title="Balanced accuracy")
            st.plotly_chart(style_fig(fig, 400), width="stretch", config={"displayModeBar": False})
            s = calib["summary"]
            k1, k2, k3, k4 = st.columns(4)
            for col, key_, name in zip([k1, k2, k3, k4], ["baseline/clean", "baseline/lighting_aware", "robust/clean", "robust/lighting_aware"],
                                       ["A · clean thr", "A · lighting-aware", "B · clean thr", "B · lighting-aware"]):
                with col:
                    best = key_ == "robust/lighting_aware"
                    kpi(name, f'<span style="color:{ACCENT if best else "#fff"}">{s[key_]["worst_balanced_accuracy"]:.2f}</span>',
                        f'{s[key_]["total_false_alarms"]} false alarms · {s[key_]["total_missed_defects"]} missed defects')
            st.markdown('<div class="fv-note">Worst-condition balanced accuracy over 996 decisions per configuration. FA = false alarms, missed = missed defects.</div>', unsafe_allow_html=True)

        section("Research figures")
        figs = {"Model comparison": "robustness_model_comparison.png", "Confusion matrices": "robustness_confusion_matrices.png",
                "Threshold calibration": "threshold_calibration_comparison.png", "Baseline ROC": "baseline_roc.png",
                "Heatmap gallery": "baseline_heatmap_gallery.png", "Dataset": "dataset_visualization.png"}
        ftabs = st.tabs(list(figs))
        for t, (name, fn) in zip(ftabs, figs.items()):
            p = Path("visualization/graphs") / fn
            if p.exists():
                t.image(str(p), width="stretch")
        with st.expander("Full results table"):
            st.dataframe(cmp_df, width="stretch", hide_index=True)
            st.download_button("Download CSV", cmp_df.to_csv(index=False), "robustness_comparison.csv", "text/csv")

# ============================================================================ PRESENTATION
with tabs[5]:
    st.markdown("## Presentation")
    v, notes = st.columns([7, 5], gap="large")
    with v:
        video = Path("visualization/simulation_video/research_simulation.mp4")
        if video.exists():
            st.video(str(video))
        deck = Path("Robust Defect Detection Under Changing Lighting.pptx")
        if deck.exists():
            st.download_button("Download slide deck (.pptx)", deck.read_bytes(), deck.name, width="stretch")
    with notes:
        section("Key findings")
        st.markdown("""
<div class="fv-card" style="margin-bottom:.6rem"><div class="fv-kpi-label">01 · Clean data is not the test</div><div class="fv-kpi-sub">Both models score a perfect image AUROC on clean bottles. The clean benchmark hides the lighting failure entirely.</div></div>
<div class="fv-card" style="margin-bottom:.6rem"><div class="fv-kpi-label">02 · Shadows break the baseline</div><div class="fv-kpi-sub">Under shadow, Model A's AUROC drops to 0.70. Model B, trained with lighting augmentation, holds 0.96.</div></div>
<div class="fv-card" style="margin-bottom:.6rem"><div class="fv-kpi-label">03 · Ranking ≠ decision</div><div class="fv-kpi-sub">With clean thresholds, both models reject every good bottle under shadow. Calibrating thresholds on lighting-varied normal images fixes the operating point for Model B.</div></div>
<div class="fv-card"><div class="fv-kpi-label">04 · Remaining gap</div><div class="fv-kpi-sub">Model B with lighting-aware thresholds still misses ~10 of 63 defects per condition, mostly subtle contamination.</div></div>
""", unsafe_allow_html=True)
        st.markdown('<div class="fv-note" style="margin-top:1rem">Project leads: Tushar Poonia and Nandan N</div>', unsafe_allow_html=True)

st.markdown('<div class="fv-footer">Images: MVTec AD (Bergmann et al.), CC BY-NC-SA 4.0. Used non-commercially for research and education. '
            'The 3D line is an illustrative visualization; all scores and heatmaps come from the trained checkpoints.</div>', unsafe_allow_html=True)
