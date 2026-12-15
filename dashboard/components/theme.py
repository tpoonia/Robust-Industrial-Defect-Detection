"""Visual theme and small HTML helpers for the Factory Vision dashboard."""
import html

import streamlit as st

ACCENT = "#2DD4BF"      # teal: robust model / pass
ACCENT_2 = "#818CF8"    # indigo: secondary
WARN = "#F59E0B"        # amber: baseline model
DANGER = "#F43F5E"      # rose: anomaly
MUTED = "#8A9BB0"
MODEL_COLORS = {"baseline": WARN, "robust": ACCENT}
MODEL_LABELS = {"baseline": "Model A · clean-trained", "robust": "Model B · lighting-robust"}

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500&display=swap');
:root{--accent:#2DD4BF;--accent2:#818CF8;--warn:#F59E0B;--danger:#F43F5E;--muted:#8A9BB0;
--card:rgba(17,26,40,.72);--line:rgba(148,163,184,.14);--glow:0 0 0 1px rgba(45,212,191,.25),0 18px 40px -18px rgba(45,212,191,.35)}
html,body,.stApp{font-family:'Inter',system-ui,sans-serif}
.stApp{background:
  radial-gradient(1200px 600px at 85% -10%,rgba(129,140,248,.14),transparent 60%),
  radial-gradient(900px 500px at -10% 10%,rgba(45,212,191,.10),transparent 60%),
  #070B12}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:1.2rem;padding-bottom:4rem;max-width:1320px}
h1,h2,h3,h4{font-family:'Space Grotesk',system-ui,sans-serif!important;letter-spacing:-.02em}
h2{font-size:1.65rem!important;margin-top:.4rem!important}
/* tabs as pill navigation (old baseweb + new react-aria markup) */
.stTabs [role="tablist"]{gap:.35rem;background:rgba(15,23,36,.78);padding:.35rem;border-radius:14px;border:1px solid var(--line)!important;
  box-shadow:none!important;backdrop-filter:blur(10px);width:fit-content;max-width:100%;overflow-x:auto}
.stTabs [role="tab"]{height:2.4rem;padding:0 1rem!important;border-radius:10px;color:#AFC0D3;font-weight:500;background:transparent;
  display:flex;align-items:center;border:none!important;transition:background .2s ease,color .2s ease}
.stTabs [role="tab"] p{font-weight:500;font-size:.92rem;margin:0}
.stTabs [role="tab"]:hover{color:#fff;background:rgba(148,163,184,.08)}
.stTabs [role="tab"][aria-selected="true"]{background:linear-gradient(135deg,rgba(45,212,191,.24),rgba(129,140,248,.2))!important;color:#fff!important;
  box-shadow:inset 0 0 0 1px rgba(45,212,191,.38)}
.stTabs [role="tab"][aria-selected="true"] p{color:#fff}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"],.stTabs .react-aria-SelectionIndicator{display:none!important}
/* metrics as glass cards */
div[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:16px 18px;
  backdrop-filter:blur(12px);transition:transform .25s ease,box-shadow .25s ease}
div[data-testid="stMetric"]:hover{transform:translateY(-2px);box-shadow:var(--glow)}
div[data-testid="stMetricLabel"] p,div[data-testid="stMetricLabel"] label,div[data-testid="stMetricLabel"]{color:var(--muted)!important;text-transform:uppercase;letter-spacing:.08em;font-size:.72rem!important}
div[data-testid="stMetricValue"]{font-family:'Space Grotesk',system-ui,sans-serif;font-weight:600}
/* inputs / buttons */
.stButton>button,.stDownloadButton>button{border-radius:12px;border:1px solid var(--line);background:rgba(17,26,40,.8);
  font-weight:600;transition:all .2s ease}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--accent);color:var(--accent);transform:translateY(-1px)}
.stButton>button[kind="primary"]{background:linear-gradient(135deg,#14B8A6,#6366F1);border:none;color:#fff}
.stButton>button[kind="primary"]:hover{color:#fff;filter:brightness(1.1)}
div[data-baseweb="select"]>div,div[data-testid="stFileUploaderDropzone"]{border-radius:12px!important;background:rgba(17,26,40,.75)!important}
div[data-testid="stExpander"]{border:1px solid var(--line);border-radius:14px;background:var(--card)}
div[data-testid="stImage"] img{border-radius:14px}
iframe{border-radius:18px}
/* custom blocks */
.fv-hero{padding:6px 0 4px}
.fv-eyebrow{font:600 .72rem 'JetBrains Mono',ui-monospace,monospace;letter-spacing:.18em;color:var(--accent);text-transform:uppercase}
.fv-title{font:700 clamp(2.1rem,1.4rem + 2.6vw,3.6rem)/1.04 'Space Grotesk',system-ui,sans-serif;letter-spacing:-.035em;margin:.35rem 0 .6rem;
  background:linear-gradient(120deg,#fff 10%,#B6F3EA 45%,#A5B4FC 90%);-webkit-background-clip:text;background-clip:text;color:transparent}
.fv-lede{color:#B8C6D6;font-size:1.06rem;max-width:58ch;line-height:1.6}
.fv-chips{display:flex;flex-wrap:wrap;gap:.45rem;margin-top:1rem}
.fv-chip{font:500 .78rem 'Inter',system-ui,sans-serif;padding:.35rem .7rem;border-radius:999px;border:1px solid var(--line);background:rgba(17,26,40,.7);color:#CBD5E1}
.fv-chip b{color:var(--accent);font-weight:600}
.fv-card{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:18px 20px;backdrop-filter:blur(12px);height:100%;
  transition:transform .25s ease,box-shadow .25s ease}
.fv-card:hover{transform:translateY(-3px);box-shadow:var(--glow)}
.fv-kpi-label{font:600 .7rem 'JetBrains Mono',ui-monospace,monospace;letter-spacing:.12em;color:var(--muted);text-transform:uppercase}
.fv-kpi-value{font:700 2.1rem/1.1 'Space Grotesk',system-ui,sans-serif;margin:.35rem 0 .15rem;color:#fff}
.fv-kpi-value .from{color:var(--warn);font-size:1.25rem;font-weight:600}
.fv-kpi-value .arrow{color:var(--muted);font-size:1.1rem;margin:0 .3rem}
.fv-kpi-sub{color:#9FB0C3;font-size:.86rem;line-height:1.45}
.fv-pipeline{display:grid;grid-template-columns:repeat(5,1fr);gap:.6rem;margin:.6rem 0 0}
.fv-step{position:relative;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:14px}
.fv-step .n{font:600 .7rem 'JetBrains Mono',ui-monospace,monospace;color:var(--accent)}
.fv-step .t{font:600 .98rem 'Space Grotesk',system-ui,sans-serif;margin:.25rem 0;color:#fff}
.fv-step .d{color:#9FB0C3;font-size:.82rem;line-height:1.4}
@media (max-width:900px){.fv-pipeline{grid-template-columns:1fr 1fr}}
.fv-verdict{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.6rem 1rem;border-radius:16px;padding:14px 18px;margin:.2rem 0 .6rem;
  border:1px solid var(--line);background:var(--card)}
.fv-verdict .name{font:600 .95rem 'Space Grotesk',system-ui,sans-serif;color:#fff}
.fv-verdict .meta{color:#9FB0C3;font-size:.8rem;font-family:'JetBrains Mono',ui-monospace,monospace}
.fv-badge{font:700 .74rem 'JetBrains Mono',ui-monospace,monospace;letter-spacing:.08em;padding:.38rem .62rem;border-radius:10px;white-space:nowrap}
.fv-badge.good{color:#052e2b;background:var(--accent)}
.fv-badge.bad{color:#fff;background:var(--danger)}
.fv-badge.ok{color:var(--accent);border:1px solid rgba(45,212,191,.4)}
.fv-badge.wrong{color:var(--danger);border:1px solid rgba(244,63,94,.45)}
.fv-section{font:600 .72rem 'JetBrains Mono',ui-monospace,monospace;letter-spacing:.16em;color:var(--muted);text-transform:uppercase;margin:1.4rem 0 .5rem}
.fv-note{color:#8FA1B5;font-size:.82rem}
.fv-footer{margin-top:3rem;padding-top:1rem;border-top:1px solid var(--line);color:#6B7C90;font-size:.8rem}
@media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
</style>
"""


def inject_theme():
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(eyebrow, title, lede, chips=()):
    chip_html = "".join(f'<span class="fv-chip">{c}</span>' for c in chips)
    st.markdown(
        f'<div class="fv-hero"><div class="fv-eyebrow">{html.escape(eyebrow)}</div>'
        f'<div class="fv-title">{html.escape(title)}</div><div class="fv-lede">{lede}</div>'
        f'<div class="fv-chips">{chip_html}</div></div>',
        unsafe_allow_html=True,
    )


def kpi(label, value_html, sub):
    st.markdown(
        f'<div class="fv-card"><div class="fv-kpi-label">{html.escape(label)}</div>'
        f'<div class="fv-kpi-value">{value_html}</div><div class="fv-kpi-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def section(label):
    st.markdown(f'<div class="fv-section">{html.escape(label)}</div>', unsafe_allow_html=True)


def verdict(name, predicted_anomaly, correct, meta):
    badge = '<span class="fv-badge bad">ANOMALY</span>' if predicted_anomaly else '<span class="fv-badge good">PASS</span>'
    check = '<span class="fv-badge ok">✓ CORRECT</span>' if correct else '<span class="fv-badge wrong">✗ WRONG</span>'
    st.markdown(
        f'<div class="fv-verdict"><div><div class="name">{html.escape(name)}</div><div class="meta">{html.escape(meta)}</div></div>'
        f'<div style="display:flex;gap:.4rem;flex-shrink:0">{badge}{check}</div></div>',
        unsafe_allow_html=True,
    )
