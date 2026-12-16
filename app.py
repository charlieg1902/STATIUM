import streamlit as st
import requests
import numpy as np
import pandas as pd
from scipy.stats import poisson
from difflib import SequenceMatcher
from datetime import datetime, timedelta, timezone
import warnings, json, os, uuid, calendar as cal_module
from concurrent.futures import ThreadPoolExecutor, as_completed
from supabase import create_client
from html import escape as _esc
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════
st.set_page_config(
    page_title="STATIUM · Sports Intelligence",
    page_icon="🏟️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design System — STATIUM Brand Manual ─────────────────────
BRAND_GREEN   = "#00A86B"   # Signal Green
BRAND_DARK    = "#0A0D12"   # Carbon Black
BRAND_GRAPHITE= "#171B22"   # Deep Graphite
BRAND_STEEL   = "#3A404A"   # Steel Gray
BRAND_BLUE    = "#1a6fa8"   # Data Blue (away / secondary)
BRAND_AMBER   = "#d97706"   # Warning / low confidence

# Tonal scale for Signal Green — semantic roles instead of ad-hoc rgba()
# opacity hacks scattered through the CSS. 50 = faintest tint, 900 = deepest.
GREEN_50  = "#eefaf5"
GREEN_100 = "#d7f2e6"
GREEN_600 = "#00A86B"   # = BRAND_GREEN, kept for continuity
GREEN_700 = "#008a58"
GREEN_900 = "#004d31"

# Dark-theme helpers (STATIUM terminal): text tones that stay legible on Carbon Black
STEEL_TEXT = "#3A404A"
SURFACE    = "#11161d"
BORDER     = "#222c39"

# ── Icon System — inline SVG, 24x24 grid, stroke-based ───────
# Naming: icon-[category]-[name]. Grid 24x24, stroke-width 2, currentColor.
# Replaces emoji across the UI for a consistent, scalable visual language.
_ICON_PATHS = {
    "target":        '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.3" fill="currentColor" stroke="none"/>',
    "check-circle":  '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.5 2.5L16 9" stroke-linecap="round" stroke-linejoin="round"/>',
    "x-circle":      '<circle cx="12" cy="12" r="9"/><line x1="9" y1="9" x2="15" y2="15" stroke-linecap="round"/><line x1="15" y1="9" x2="9" y2="15" stroke-linecap="round"/>',
    "alert-triangle":'<path d="M12 4 L21 20 L3 20 Z" stroke-linejoin="round"/><line x1="12" y1="10" x2="12" y2="14.5" stroke-linecap="round"/><circle cx="12" cy="17.2" r="0.6" fill="currentColor" stroke="none"/>',
    "calendar":      '<rect x="3.5" y="5" width="17" height="15.5" rx="2"/><line x1="3.5" y1="9.5" x2="20.5" y2="9.5"/><line x1="8" y1="3" x2="8" y2="7"/><line x1="16" y1="3" x2="16" y2="7"/>',
    "clock":         '<circle cx="12" cy="12" r="9"/><polyline points="12,7 12,12 15.5,14" stroke-linecap="round" stroke-linejoin="round"/>',
    "trophy":        '<path d="M8 3h8v6a4 4 0 0 1-8 0V3Z"/><path d="M8 5H5.5a2 2 0 0 0 2 3.5H8"/><path d="M16 5h2.5a2 2 0 0 1-2 3.5H16"/><line x1="12" y1="13" x2="12" y2="17"/><line x1="8.5" y1="20.5" x2="15.5" y2="20.5"/><line x1="12" y1="17" x2="12" y2="20.5"/>',
    "trending-up":   '<polyline points="3,17 9,11 13,15 21,6" stroke-linecap="round" stroke-linejoin="round"/><polyline points="15,6 21,6 21,12" stroke-linecap="round" stroke-linejoin="round"/>',
    "trending-down": '<polyline points="3,7 9,13 13,9 21,18" stroke-linecap="round" stroke-linejoin="round"/><polyline points="15,18 21,18 21,12" stroke-linecap="round" stroke-linejoin="round"/>',
    "circle-dot":    '<circle cx="12" cy="12" r="8" fill="currentColor" stroke="none" opacity="0.15"/><circle cx="12" cy="12" r="3.5" fill="currentColor" stroke="none"/>',
    "info":          '<circle cx="12" cy="12" r="9"/><line x1="12" y1="11" x2="12" y2="16" stroke-linecap="round"/><circle cx="12" cy="7.6" r="0.6" fill="currentColor" stroke="none"/>',
    "chart-bar":     '<line x1="4" y1="20.5" x2="20" y2="20.5"/><rect x="6" y="12" width="3" height="8"/><rect x="10.5" y="7.5" width="3" height="12.5"/><rect x="15" y="4" width="3" height="16"/>',
    "search":        '<circle cx="10.5" cy="10.5" r="6.5"/><line x1="20" y1="20" x2="15.3" y2="15.3" stroke-linecap="round"/>',
    "coins":         '<ellipse cx="9" cy="8" rx="6" ry="3.5"/><path d="M3 8v4c0 1.9 2.7 3.5 6 3.5s6-1.6 6-3.5V8"/><path d="M15 10c2.8.3 4.5 1.7 4.5 3.2 0 1.9-2.4 3.3-5.5 3.3-1.5 0-2.9-.3-3.9-.9"/><path d="M3 12v4c0 1.9 2.7 3.5 6 3.5 1.6 0 3-.4 4-1"/>',
    "scale":         '<line x1="12" y1="3" x2="12" y2="21"/><path d="M5 7l3 6.5a3 3 0 0 0 6 0" fill="none"/><path d="M4.3 7h5.4"/><path d="M14 7l3 6.5a3 3 0 0 0 6 0" fill="none"/><path d="M13.3 7h9.4"/>',
    "lightbulb":     '<path d="M9.5 18.5h5"/><path d="M10.3 21h3.4"/><path d="M12 3a6.2 6.2 0 0 0-3.2 11.5c.4.3.7.8.7 1.3v.7h5v-.7c0-.5.3-1 .7-1.3A6.2 6.2 0 0 0 12 3Z"/>',
    "flame":         '<path d="M12 2.5s-4.8 5-4.8 9.5a4.8 4.8 0 0 0 9.6 0c0-1.7-.8-2.7-.8-2.7s0 1.8-1.7 1.8c-1 0-1.2-1.2-1.2-2.1 0-2.4-1.1-6.5-1.1-6.5Z"/>',
    "shield":        '<path d="M12 3.2 19.5 6v6c0 4.6-3.2 7.5-7.5 8.3-4.3-.8-7.5-3.7-7.5-8.3V6L12 3.2Z"/>',
    "refresh":       '<path d="M20 12a8 8 0 1 1-2.6-5.9" stroke-linecap="round"/><polyline points="19.5,3.5 19.5,8.5 14.5,8.5" stroke-linecap="round" stroke-linejoin="round"/>',
    "download":      '<path d="M12 3.5v11.5" stroke-linecap="round"/><polyline points="7.5,11 12,15.5 16.5,11" stroke-linecap="round" stroke-linejoin="round"/><line x1="4.5" y1="20" x2="19.5" y2="20" stroke-linecap="round"/>',
    "arrow-right":   '<line x1="4" y1="12" x2="19" y2="12" stroke-linecap="round"/><polyline points="13.5,6 19,12 13.5,18" stroke-linecap="round" stroke-linejoin="round"/>',
    "plus-circle":   '<circle cx="12" cy="12" r="9"/><line x1="12" y1="8" x2="12" y2="16" stroke-linecap="round"/><line x1="8" y1="12" x2="16" y2="12" stroke-linecap="round"/>',
    "minus-circle":  '<circle cx="12" cy="12" r="9"/><line x1="8" y1="12" x2="16" y2="12" stroke-linecap="round"/>',
    "settings":      '<circle cx="12" cy="12" r="3.2"/><path d="M12 3v2.2M12 18.8V21M4.9 6.3l1.6 1.6M17.5 16.1l1.6 1.6M3 12h2.2M18.8 12H21M4.9 17.7l1.6-1.6M17.5 7.9l1.6-1.6" stroke-linecap="round"/>',
    "sparkle":       '<path d="M12 3.5l1.8 5.7 5.7 1.8-5.7 1.8L12 18.5l-1.8-5.7-5.7-1.8 5.7-1.8Z" stroke-linejoin="round"/>',
    "edit":          '<path d="M12 20h9" stroke-linecap="round"/><path d="M16.3 3.8a2 2 0 0 1 2.9 2.9L7.5 18.4l-4 1 1-4Z" stroke-linejoin="round"/>',
    "download-file": '<path d="M6 3.5h8l4 4v13H6Z"/><path d="M14 3.5v4h4"/><line x1="12" y1="12" x2="12" y2="17" stroke-linecap="round"/><polyline points="9.5,14.5 12,17 14.5,14.5" stroke-linecap="round" stroke-linejoin="round"/>',
    "handshake":     '<path d="M8.5 12.5l2.2 2.2c.5.5 1.3.5 1.8 0l.3-.3M13 14.5l1.3 1.3c.5.5 1.3.5 1.8 0s.5-1.3 0-1.8" stroke-linecap="round"/><path d="M2.5 11 7 6.5l2.8 1" stroke-linecap="round"/><path d="M21.5 11 17 6.5l-2.8 1" stroke-linecap="round"/><path d="M6.5 6l5.5 5.5 5.5-5.5" stroke-linecap="round"/>',
    "sun":           '<circle cx="12" cy="12" r="4"/><line x1="12" y1="2.5" x2="12" y2="5.2" stroke-linecap="round"/><line x1="12" y1="18.8" x2="12" y2="21.5" stroke-linecap="round"/><line x1="2.5" y1="12" x2="5.2" y2="12" stroke-linecap="round"/><line x1="18.8" y1="12" x2="21.5" y2="12" stroke-linecap="round"/>',
    "moon":          '<path d="M20 14.7A8.6 8.6 0 1 1 9.3 4a7 7 0 0 0 10.7 10.7Z" stroke-linejoin="round"/>',
    "ruler":         '<rect x="3" y="9.5" width="18" height="6" rx="1"/><line x1="7.2" y1="9.5" x2="7.2" y2="12.5"/><line x1="11.4" y1="9.5" x2="11.4" y2="12.5"/><line x1="15.6" y1="9.5" x2="15.6" y2="12.5"/>',
    "flask":         '<path d="M9.5 3h5" stroke-linecap="round"/><path d="M10.2 3v6.5L5 18a2 2 0 0 0 1.7 3h10.6a2 2 0 0 0 1.7-3l-5.2-8.5V3" stroke-linejoin="round"/><line x1="7.5" y1="15" x2="16.5" y2="15"/>',
    "flag-check":    '<path d="M5 3v18" stroke-linecap="round"/><path d="M5 4h13l-2.5 4L18 12H5Z" stroke-linejoin="round"/>',
    "radar":         '<circle cx="12" cy="12" r="9"/><path d="M12 12 17 8" stroke-linecap="round"/><circle cx="12" cy="12" r="1.2" fill="currentColor" stroke="none"/>',
    "link":          '<path d="M9.5 14.5 14.5 9.5" stroke-linecap="round"/><path d="M11 6.5l1.4-1.4a4 4 0 0 1 5.6 5.6L16.6 12" stroke-linecap="round"/><path d="M13 17.5l-1.4 1.4a4 4 0 0 1-5.6-5.6L7.4 12" stroke-linecap="round"/>',
    "boot":          '<path d="M9.5 3v6.5L5.5 13v3.5A1.5 1.5 0 0 0 7 18h11a1.5 1.5 0 0 0 1.4-2.1l-2.6-6.2A3 3 0 0 0 14 8h-1.5V3Z" stroke-linejoin="round"/>',
    "star":          '<path d="M12 3.5l2.6 5.5 6 .8-4.3 4.2 1 6-5.3-2.9-5.3 2.9 1-6L3.4 9.8l6-.8Z" stroke-linejoin="round"/>',
    "globe":         '<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><line x1="3" y1="12" x2="21" y2="12"/>',
    "home":          '<path d="M4 11.5 12 4l8 7.5" stroke-linecap="round" stroke-linejoin="round"/><path d="M6 10v9.5h12V10" stroke-linejoin="round"/>',
    "plane":         '<path d="M3.5 15.5 10 13l-1-6.5 2-1 3 6 5-2v2l-5 3.5.5 4-2 1-1.5-3-3.5 1.5Z" stroke-linejoin="round"/>',
}

def icon(name, size=16, color="currentColor", stroke_width=2, cls=""):
    """Inline SVG icon, 24x24 viewBox, stroke-based. Falls back to a dot if name is unknown."""
    body = _ICON_PATHS.get(name, '<circle cx="12" cy="12" r="4" fill="currentColor" stroke="none"/>')
    return (f'<svg class="{cls}" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="{stroke_width}" xmlns="http://www.w3.org/2000/svg" '
            f'style="vertical-align:-2px;display:inline-block">{body}</svg>')

# Logo SVG — STATIUM icon: stadium ring + brand triangle
LOGO_SVG = """
<svg width="52" height="52" viewBox="0 0 52 52" xmlns="http://www.w3.org/2000/svg">
  <rect x="0.5" y="0.5" width="51" height="51" rx="13" fill="#0A0D12" stroke="#2f3b4b"/>
  <ellipse cx="26" cy="22" rx="15" ry="7.5" fill="none" stroke="#00A86B" stroke-width="2"/>
  <line x1="11" y1="22" x2="11" y2="30" stroke="#00A86B" stroke-width="2" stroke-linecap="round"/>
  <line x1="41" y1="22" x2="41" y2="30" stroke="#00A86B" stroke-width="2" stroke-linecap="round"/>
  <path d="M11,30 Q11,41 26,41 Q41,41 41,30" fill="none" stroke="#00A86B" stroke-width="2"/>
  <ellipse cx="26" cy="22" rx="7" ry="3.5" fill="none" stroke="#00A86B" stroke-width="1" opacity="0.45"/>
  <polygon points="26,8 22.5,15 29.5,15" fill="#00A86B"/>
</svg>
"""

import base64
def logo_img(size=52):
    b64 = base64.b64encode(LOGO_SVG.strip().encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{b64}" width="{size}" height="{size}" style="border-radius:10px">'

st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&family=Big+Shoulders+Display:wght@600;700;800;900&display=swap');

  /* ── Reset & Base ── */
  .block-container {{ padding-top: 1.2rem; max-width: 1200px; }}
  html, body, [class*="css"] {{ font-family: 'Space Grotesk', sans-serif !important; }}
  * {{ scroll-behavior: smooth; }}

  /* ── Dark terminal tokens (layered surfaces, one accent) ── */
  :root {{
    --bg:#ffffff; --surface:#ffffff; --surface-2:#f6f8fa; --surface-3:#eceff3;
    --border:#e3e8ee; --border-strong:#cfd6df;
    --text:#0b1118; --text-soft:#3b4655; --text-muted:#667385; --text-dim:#9aa5b3;
    --brand:{BRAND_GREEN}; --brand-ink:#007a4d;
    --hit-bg:#eaf8f1; --hit-border:#2ab87a; --miss-bg:#fdeeee; --miss-border:#e5473e;
  }}
  h1, h2, h3, h4 {{ font-family:'Space Grotesk',sans-serif !important; font-weight:800 !important; letter-spacing:-0.5px; color:var(--text); }}

  /* ── Signature texture: green halftone that fades out below the header ── */
  [data-testid="stMain"] {{ position: relative; }}
  [data-testid="stMain"]::before {{
    content: ""; position: absolute; top: 0; left: 0; right: 0; height: 520px;
    pointer-events: none; z-index: 0;
    background-image:
      radial-gradient(rgba(0,168,107,0.85) 1.9px, transparent 2.3px),
      radial-gradient(rgba(0,168,107,0.45) 1.1px, transparent 1.4px);
    background-size: 20px 20px, 10px 10px;
    background-position: 0 0, 5px 5px;
    -webkit-mask-image:
      radial-gradient(ellipse 42% 95% at 0% 0%, #000 0%, rgba(0,0,0,0.45) 55%, transparent 100%),
      radial-gradient(ellipse 42% 95% at 100% 0%, #000 0%, rgba(0,0,0,0.45) 55%, transparent 100%),
      radial-gradient(ellipse 60% 55% at 50% 0%, rgba(0,0,0,0.35) 0%, transparent 100%);
            mask-image:
      radial-gradient(ellipse 42% 95% at 0% 0%, #000 0%, rgba(0,0,0,0.45) 55%, transparent 100%),
      radial-gradient(ellipse 42% 95% at 100% 0%, #000 0%, rgba(0,0,0,0.45) 55%, transparent 100%),
      radial-gradient(ellipse 60% 55% at 50% 0%, rgba(0,0,0,0.35) 0%, transparent 100%);
  }}
  [data-testid="stMainBlockContainer"] {{ position: relative; z-index: 1; }}

  /* ── Pill controls (period / scope / quick view) — works on old & new Streamlit DOM ── */
  [data-testid="stRadio"] [role="radiogroup"] {{ gap: 8px !important; flex-wrap: wrap; }}
  [data-testid="stRadio"] label[data-baseweb="radio"],
  [data-testid="stRadio"] label[data-testid="stRadioOption"] {{
    background: var(--surface); border: 1px solid var(--border-strong); border-radius: 999px;
    padding: 5px 14px !important; margin: 0 !important; cursor: pointer;
    transition: background .15s ease, border-color .15s ease;
  }}
  [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child,
  [data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child {{ display: none !important; }}
  [data-testid="stRadio"] label[data-baseweb="radio"]:hover,
  [data-testid="stRadio"] label[data-testid="stRadioOption"]:hover {{ border-color: var(--brand); }}
  [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked),
  [data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"],
  [data-testid="stRadio"] label[data-testid="stRadioOption"]:has(input:checked) {{ background: rgba(0,168,107,0.16); border-color: var(--brand); }}
  [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p,
  [data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] p,
  [data-testid="stRadio"] label[data-testid="stRadioOption"]:has(input:checked) p {{ color: var(--brand-ink) !important; font-weight: 700; }}
  .stButton > button, .stDownloadButton > button {{ border-radius: 999px !important; }}

  /* ── Global lively transitions ── */
  @keyframes fadeIn {{
    from {{ opacity: 0; transform: translateY(8px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
  }}
  @keyframes pulseGlow {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(0,168,107,0.0); }}
    50%      {{ box-shadow: 0 0 0 6px rgba(0,168,107,0.08); }}
  }}
  @keyframes shimmer {{
    0%   {{ background-position: -200px 0; }}
    100% {{ background-position: calc(200px + 100%) 0; }}
  }}

  .main .block-container {{ animation: fadeIn 0.5s ease-out both; }}

  /* Buttons — smooth lift + color sweep */
  .stButton > button {{
    transition: transform 0.18s cubic-bezier(.2,.8,.2,1), box-shadow 0.18s ease, background 0.25s ease, border-color 0.25s ease !important;
  }}
  .stButton > button:hover {{
    transform: translateY(-1px) scale(1.015);
    box-shadow: 0 6px 18px rgba(0,168,107,0.18) !important;
    border-color: {BRAND_GREEN} !important;
    color: {BRAND_GREEN} !important;
  }}
  .stButton > button:active {{ transform: translateY(0) scale(0.98); }}

  /* Download button glow */
  .stDownloadButton > button {{ transition: all 0.2s ease !important; }}
  .stDownloadButton > button:hover {{ transform: translateY(-1px); box-shadow: 0 6px 16px rgba(0,168,107,0.20) !important; }}

  /* Tabs — underline slide + color fade */
  [data-testid="stTabs"] button {{
    font-weight:600; font-family:'Space Grotesk',sans-serif !important;
    transition: color 0.2s ease, background 0.2s ease !important;
    border-radius: 8px 8px 0 0 !important;
  }}
  [data-testid="stTabs"] button:hover {{
    color: {BRAND_GREEN} !important;
    background: rgba(0,168,107,0.06) !important;
  }}
  [data-testid="stTabs"] [aria-selected="true"] {{
    transition: all 0.25s cubic-bezier(.2,.8,.2,1) !important;
  }}
  [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
    transition: left 0.3s cubic-bezier(.2,.8,.2,1), width 0.3s cubic-bezier(.2,.8,.2,1) !important;
    background-color: {BRAND_GREEN} !important;
  }}
  [data-testid="stTabs"] [data-baseweb="tab-panel"] {{ animation: fadeIn 0.35s ease-out both; }}

  /* Selectbox / sliders / inputs — soft focus glow */
  [data-baseweb="select"] > div, .stTextInput input, .stNumberInput input {{
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
  }}
  [data-baseweb="select"] > div:hover, .stTextInput input:hover {{
    border-color: {BRAND_GREEN} !important;
  }}
  [data-baseweb="select"] > div:focus-within, .stTextInput input:focus {{
    box-shadow: 0 0 0 3px rgba(0,168,107,0.15) !important;
    border-color: {BRAND_GREEN} !important;
  }}
  div[data-testid="stSlider"] [role="slider"] {{
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
  }}
  div[data-testid="stSlider"] [role="slider"]:hover {{
    transform: scale(1.25);
    box-shadow: 0 0 0 8px rgba(0,168,107,0.12) !important;
  }}

  /* Expanders — smooth open */
  [data-testid="stExpander"] {{
    transition: box-shadow 0.2s ease, border-color 0.2s ease !important;
    border-radius: 10px !important;
  }}
  [data-testid="stExpander"]:hover {{
    border-color: rgba(0,168,107,0.35) !important;
    box-shadow: 0 4px 16px rgba(0,0,0,0.05);
  }}
  [data-testid="stExpanderDetails"] {{ animation: fadeIn 0.3s ease-out both; }}

  /* Metric cards pop-in */
  div[data-testid="stMetric"] {{ transition: transform 0.18s ease; }}
  div[data-testid="stMetric"]:hover {{ transform: translateY(-2px); }}

  /* Dataframes — subtle entrance */
  [data-testid="stDataFrame"] {{ animation: fadeIn 0.4s ease-out both; border-radius: 10px; overflow: hidden; }}

  /* Alerts / info boxes — slide in */
  [data-testid="stAlert"] {{
    animation: fadeIn 0.35s ease-out both;
    transition: transform 0.18s ease, box-shadow 0.18s ease;
    border-radius: 10px !important;
  }}
  [data-testid="stAlert"]:hover {{ transform: translateX(2px); }}

  /* Sidebar nav buttons (calendar arrows etc.) */
  [data-testid="stSidebar"] .stButton > button {{
    transition: all 0.18s ease !important;
  }}
  [data-testid="stSidebar"] .stButton > button:hover {{
    background: rgba(0,168,107,0.10) !important;
  }}

  /* Links */
  a {{ transition: color 0.15s ease, opacity 0.15s ease; }}
  a:hover {{ opacity: 0.75; }}

  /* ── Header ── */
  .stat-header {{
    display: flex; align-items: center; gap: 16px;
    padding: 20px 0 8px 0;
    animation: fadeIn 0.6s ease-out both;
  }}
  .stat-logo {{ flex-shrink: 0; }}
  .stat-title {{
    font-size: 2.2rem; font-weight: 800; letter-spacing: 2px;
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    line-height: 1.1;
  }}
  .stat-tagline {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.70rem; font-weight: 500; letter-spacing: 1.5px;
    color: {BRAND_GREEN}; text-transform: uppercase; margin-top: 3px;
  }}
  .stat-subtitle {{ color: var(--text-muted); font-size: 0.82rem; margin-top: 1px; }}

  /* ── Gradient separator ── */
  .grad-line {{
    height: 2px; border-radius: 2px;
    background: linear-gradient(90deg, {BRAND_GREEN}, {BRAND_DARK}, transparent);
    margin: 10px 0 18px 0;
  }}

  /* ── Stat cards (top metrics) — terminal readout, not admin-template ── */
  .stat-card {{
    background: var(--surface); border-radius: 6px; padding: 14px 18px;
    border: 1px solid var(--border); border-top: 2px solid {BRAND_GREEN};
    text-align: center;
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
    animation: fadeIn 0.35s ease-out both;
  }}
  .stat-card:hover {{
    border-color: rgba(0,168,107,0.45);
    box-shadow: 0 0 0 1px rgba(0,168,107,0.12);
  }}
  .stat-card-num  {{ font-size: 1.8rem; font-weight: 800; color: var(--text); font-family: 'IBM Plex Mono', monospace; }}
  .stat-card-label{{ font-size: 0.72rem; color: var(--text-muted); margin-top: 2px; letter-spacing: .3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}

  /* ── Value Bet Cards ── */
  @keyframes slideInUp {{
    from {{ opacity: 0; transform: translateY(22px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
  }}

  .vb-card {{
    background: var(--surface); border-radius: 6px; padding: 18px 20px;
    margin-bottom: 12px; position: relative; overflow: hidden;
    border: 1px solid var(--border);
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
    animation: slideInUp 0.32s cubic-bezier(.2,.8,.2,1) both;
  }}
  .vb-card:hover {{ border-color: var(--border-strong); }}
  .vb-card-high   {{ border-left: 3px solid {BRAND_GREEN}; }}
  .vb-card-high:hover   {{ border-color: var(--border); border-left-color: {BRAND_GREEN}; box-shadow: 0 0 0 1px rgba(0,168,107,0.18); }}
  .vb-card-medium {{ border-left: 3px solid {STEEL_TEXT}; }}
  .vb-card-medium:hover {{ border-color: var(--border); border-left-color: {STEEL_TEXT}; box-shadow: 0 0 0 1px rgba(169,180,194,0.18); }}
  .vb-card-low    {{ border-left: 3px solid {BRAND_AMBER}; }}
  .vb-card-low:hover    {{ border-color: var(--border); border-left-color: {BRAND_AMBER}; box-shadow: 0 0 0 1px rgba(217,119,6,0.16); }}

  .vb-match   {{ font-size: 1.05rem; font-weight: 700; color: var(--text); margin: 0; font-family: 'Space Grotesk', sans-serif; }}
  .vb-meta    {{ font-size: 0.77rem; color: var(--text-muted); margin-top: 3px; font-family: 'IBM Plex Mono', monospace; }}
  .vb-ctx-row {{ display: flex; gap: 6px; margin: 8px 0; flex-wrap: wrap; }}

  /* ── EV Badge — premium, not casino ── */
  .ev-pill {{
    display: inline-flex; align-items: center; gap: 5px;
    font-size: 1.15rem; font-weight: 700;
    padding: 5px 14px; border-radius: 4px;
    font-family: 'IBM Plex Mono', monospace; letter-spacing: .5px;
  }}
  .ev-high   {{ background: rgba(0,168,107,0.14); color: var(--brand-ink); border: 1px solid rgba(0,168,107,0.28); }}
  .ev-medium {{ background: rgba(169,180,194,0.10);  color: {STEEL_TEXT}; border: 1px solid rgba(169,180,194,0.28); }}
  .ev-low    {{ background: rgba(217,119,6,0.14); color: #f0a64a; border: 1px solid rgba(217,119,6,0.25); }}

  .conf-tag {{
    font-size: 0.70rem; font-weight: 600; padding: 2px 9px;
    border-radius: 4px; display: inline-block;
    font-family: 'IBM Plex Mono', monospace; letter-spacing: .3px;
  }}
  .conf-high   {{ background: rgba(0,168,107,0.14); color: var(--brand-ink); border: 1px solid rgba(0,168,107,0.25); }}
  .conf-medium {{ background: rgba(169,180,194,0.10);  color: {STEEL_TEXT}; border: 1px solid rgba(169,180,194,0.26); }}
  .conf-low    {{ background: rgba(217,119,6,0.14); color: #f0a64a; border: 1px solid rgba(217,119,6,0.22); }}

  .vb-bk-tag {{
    font-size: 0.60rem; color: #94a3b8; margin-top: 3px;
    font-family: 'IBM Plex Mono', monospace; letter-spacing: .3px;
    text-transform: uppercase;
  }}

  .vb-details {{
    font-size: 0.82rem; color: var(--text-soft); margin-top: 10px;
    display: flex; flex-wrap: wrap; gap: 14px;
  }}
  .vb-detail-item {{ display: flex; flex-direction: column; }}
  .vb-detail-label {{ font-size: 0.63rem; color: #94a3b8; text-transform: uppercase; letter-spacing: .6px; font-family: 'IBM Plex Mono', monospace; }}
  .vb-detail-val   {{ font-weight: 600; color: var(--text); font-size: 0.90rem; font-family: 'IBM Plex Mono', monospace; }}
  .vb-detail-val.green {{ color: {BRAND_GREEN}; }}
  .vb-detail-val.blue  {{ color: {STEEL_TEXT}; }}

  /* ── Context badges ── */
  .ctx-badge  {{ display:inline-block; font-size:.70rem; font-weight:600; padding:2px 9px; border-radius:4px; font-family:'Space Grotesk',sans-serif; }}
  .ctx-title      {{ background:rgba(250,204,21,0.12); color:#f5d66a; border:1px solid rgba(250,204,21,0.35); }}
  .ctx-champion   {{ background:rgba(59,130,246,0.14); color:#8db9ff; border:1px solid rgba(59,130,246,0.38); }}
  .ctx-champ-won  {{ background:rgba(0,168,107,0.14); color:var(--brand-ink); border:1px solid rgba(0,168,107,0.35); }}
  .ctx-europa     {{ background:rgba(0,168,107,0.10); color:var(--brand-ink); border:1px solid rgba(0,168,107,0.28); }}
  .ctx-mid        {{ background:var(--surface-2); color:var(--text-muted); border:1px solid var(--border); }}
  .ctx-dead       {{ background:var(--surface-2); color:#94a3b8; border:1px solid var(--border); font-style:italic; }}
  .ctx-nearrel    {{ background:rgba(249,115,22,0.13); color:#ffa56b; border:1px solid rgba(249,115,22,0.38); }}
  .ctx-relegation {{ background:rgba(239,68,68,0.13); color:#ff8f87; border:1px solid rgba(239,68,68,0.38); }}

  /* ── Context alert ── */
  .ctx-alert {{
    background: rgba(217,119,6,0.12); border: 1px solid rgba(217,119,6,0.40); border-radius: 6px;
    padding: 6px 12px; font-size: .78rem; color: #92400e; margin-top: 8px;
    font-family: 'Space Grotesk', sans-serif;
  }}

  /* ── Odds hero block ── */
  .vb-odds-hero {{
    background: linear-gradient(135deg, #0A0D12 0%, #171B22 100%);
    border-radius: 6px; padding: 14px 20px; text-align: center;
    min-width: 110px; border: 1px solid rgba(0,168,107,0.28);
    flex-shrink: 0;
  }}
  .vb-odds-lbl {{
    font-size: 0.58rem; color: var(--text-muted); text-transform: uppercase;
    letter-spacing: 1.2px; font-family: 'IBM Plex Mono', monospace;
    margin-bottom: 2px;
  }}
  .vb-odds-num {{
    font-size: 2.6rem; font-weight: 700; color: #00A86B; line-height: 1;
    font-family: 'IBM Plex Mono', monospace; letter-spacing: -1px;
  }}
  .vb-ev-sub {{
    font-size: 0.70rem; color: var(--text-muted); font-family: 'IBM Plex Mono', monospace;
    margin-top: 4px; font-weight: 600;
  }}

  /* ── Pick del día (hero) ── */
  .pod {{
    background: linear-gradient(135deg, {BRAND_DARK} 0%, {BRAND_GRAPHITE} 100%);
    border: 1px solid rgba(0,168,107,0.35); border-radius: 6px;
    padding: 16px 20px; margin: 4px 0 14px;
    animation: slideInUp 0.32s cubic-bezier(.2,.8,.2,1) both;
  }}
  .pod-tag   {{ font-family:'IBM Plex Mono',monospace; font-size:.66rem; letter-spacing:1.4px; color:{BRAND_GREEN}; font-weight:600; }}
  .pod-match {{ font-family:'Space Grotesk',sans-serif; font-size:1.25rem; font-weight:700; color:#f1f5f9; margin-top:6px; }}
  .pod-vs    {{ color:var(--text-muted); font-weight:400; font-size:.9rem; }}
  .pod-sub   {{ font-family:'IBM Plex Mono',monospace; font-size:.74rem; color:#94a3b8; margin-top:3px; }}
  .pod-row   {{ display:flex; justify-content:space-between; align-items:center; gap:16px; margin-top:14px; flex-wrap:wrap; }}
  .pod-market{{ font-family:'Space Grotesk',sans-serif; font-size:1.5rem; font-weight:700; color:#ffffff; }}
  .pod-meta  {{ font-family:'IBM Plex Mono',monospace; font-size:.70rem; color:#94a3b8; font-weight:500; margin-top:4px; }}
  .pod-odds  {{ text-align:center; border:1px solid rgba(0,168,107,0.45); border-radius:6px; padding:8px 18px; }}
  .pod-odds-lbl {{ font-family:'IBM Plex Mono',monospace; font-size:.58rem; letter-spacing:1.2px; color:var(--text-muted); }}
  .pod-odds-num {{ font-family:'IBM Plex Mono',monospace; font-size:2.2rem; font-weight:700; color:{BRAND_GREEN}; line-height:1.1; }}

  /* ── Tendencias: % de acierto histórico + grilla de partidos ── */
  .hit-head  {{ display:flex; align-items:flex-end; justify-content:space-between; gap:12px; flex-wrap:wrap; margin:6px 0 10px; }}
  .hit-team  {{ font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1.1rem; color: var(--text); }}
  .hit-sub   {{ font-family:'IBM Plex Mono',monospace; font-size:.72rem; color:var(--text-muted); margin-top:2px; }}
  .hit-pct   {{ font-family:'IBM Plex Mono',monospace; font-weight:700; font-size:2.6rem; line-height:1; text-align:right; }}
  .hit-pct.hi  {{ color:#3fd08e; }}
  .hit-pct.mid {{ color:{BRAND_AMBER}; }}
  .hit-pct.lo  {{ color:#f2776f; }}
  .hit-of    {{ font-family:'IBM Plex Mono',monospace; font-size:.72rem; color:var(--text-soft); text-align:right; margin-top:2px; }}
  @media (max-width: 640px) {{ .hit-pct, .hit-of {{ text-align:left; }} }}
  .hit-chips {{ display:flex; gap:6px; flex-wrap:wrap; margin:6px 0 2px; }}
  .hit-chip  {{ display:inline-flex; align-items:center; gap:5px; font-family:'IBM Plex Mono',monospace; font-size:.70rem; color:var(--text-soft); background:var(--surface-2); border:1px solid var(--border); border-radius:4px; padding:2px 8px; }}
  .hit-grid  {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(92px,1fr)); gap:8px; margin:10px 0 18px; }}
  .hit-card  {{ border-radius:6px; padding:7px 7px 6px; text-align:center; border:1px solid; animation: fadeIn 0.3s ease-out both; }}
  .hit-ok    {{ background:var(--hit-bg); border-color:var(--hit-border); }}
  .hit-no    {{ background:var(--miss-bg); border-color:var(--miss-border); }}
  .hit-opp   {{ font-family:'Space Grotesk',sans-serif; font-weight:600; font-size:.72rem; color:var(--text-soft); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  .hit-top   {{ font-family:'IBM Plex Mono',monospace; font-size:.62rem; color:var(--text-muted); margin-top:1px; }}
  .hit-val   {{ font-family:'IBM Plex Mono',monospace; font-weight:700; font-size:1.35rem; color: var(--text); margin:3px 0 5px; }}
  .hit-bar   {{ height:20px; border-radius:4px; display:flex; align-items:center; justify-content:center; }}
  .hit-ok .hit-bar {{ background:{GREEN_600}; }}
  .hit-no .hit-bar {{ background:#ef4444; }}
  .tz-conf   {{ display:flex; align-items:center; gap:8px; border:1px solid; border-radius:6px; padding:9px 12px; margin:10px 0 4px; font-family:'Space Grotesk',sans-serif; font-size:.84rem; font-weight:600; }}
  .tz-conf.ok   {{ background:rgba(0,168,107,0.12); border-color:{GREEN_600}; color:var(--brand-ink); }}
  .tz-conf.warn {{ background:rgba(217,119,6,0.12); border-color:rgba(217,119,6,0.40); color:#92400e; }}
  .tz-conf.mid  {{ background:var(--surface-2); border-color:var(--border); color:var(--text-soft); }}

  /* ── Compact prob bar (inside card) ── */
  .card-prob-bar {{
    display:flex; height:20px; border-radius:4px; overflow:hidden; gap:1px;
    margin: 8px 0 4px;
  }}
  .cpb-home {{ background:{BRAND_GREEN}; display:flex; align-items:center; justify-content:center; color:white; font-size:10px; font-weight:600; min-width:28px; font-family:'IBM Plex Mono',monospace; }}
  .cpb-draw {{ background:{BRAND_STEEL}; display:flex; align-items:center; justify-content:center; color:white; font-size:10px; font-weight:600; min-width:28px; font-family:'IBM Plex Mono',monospace; }}
  .cpb-away {{ background:{BRAND_BLUE};  display:flex; align-items:center; justify-content:center; color:white; font-size:10px; font-weight:600; min-width:28px; font-family:'IBM Plex Mono',monospace; }}

  /* ── Full probability bars (Tab 2) ── */
  .prob-bar-wrap {{ margin: 14px 0 4px; }}
  .prob-bar-label {{ font-size: .68rem; color: #94a3b8; text-transform: uppercase; letter-spacing: .6px; margin-bottom: 5px; font-family:'IBM Plex Mono',monospace; }}
  .prob-bar-1x2 {{ display:flex; height:26px; border-radius:6px; overflow:hidden; gap:1px; }}
  .pb-home {{ background:{BRAND_GREEN}; display:flex; align-items:center; justify-content:center; color:white; font-size:11px; font-weight:600; min-width:30px; font-family:'IBM Plex Mono',monospace; }}
  .pb-draw {{ background:{BRAND_STEEL}; display:flex; align-items:center; justify-content:center; color:white; font-size:11px; font-weight:600; min-width:30px; font-family:'IBM Plex Mono',monospace; }}
  .pb-away {{ background:{BRAND_BLUE};  display:flex; align-items:center; justify-content:center; color:white; font-size:11px; font-weight:600; min-width:30px; font-family:'IBM Plex Mono',monospace; }}

  .prob-pills {{ display:flex; gap:8px; margin-top:8px; flex-wrap:wrap; }}
  .prob-pill {{
    display:flex; align-items:center; gap:5px; padding:3px 10px;
    background:var(--surface-2); border-radius:6px; font-size:.76rem;
    border:1px solid var(--border); font-family:'IBM Plex Mono',monospace;
  }}
  .prob-pill-dot {{ width:7px; height:7px; border-radius:50%; flex-shrink:0; }}
  .pp-green  {{ background:{BRAND_GREEN}; }}
  .pp-blue   {{ background:{BRAND_STEEL}; }}
  .pp-orange {{ background:#f97316; }}
  .pp-purple {{ background:{BRAND_BLUE}; }}
  .prob-pill-val {{ font-weight:600; color: var(--text); }}

  /* ── Form badges ── */
  .form-badge {{ display:inline-block; width:24px; height:24px; border-radius:4px; text-align:center; line-height:24px; font-size:11px; font-weight:700; color:white; margin:1px; font-family:'Space Grotesk',sans-serif; }}
  .fb-w {{ background:{BRAND_GREEN}; }}
  .fb-d {{ background:{BRAND_STEEL}; }}
  .fb-l {{ background:#ef4444; }}

  /* ── Sidebar ── */
  [data-testid="stSidebar"] {{ background: var(--surface-2) !important; border-right: 1px solid var(--border); }}

  /* ── Tabs ── */
  [data-testid="stTabs"] button {{ font-weight:600; font-family:'Space Grotesk',sans-serif !important; }}

  /* ── Override Streamlit metric ── */
  div[data-testid="stMetricValue"] {{ font-size:1.5rem !important; font-weight:700 !important; font-family:'IBM Plex Mono',monospace !important; }}
  div[data-testid="stMetricLabel"]  {{ font-size:.72rem !important; font-family:'Space Grotesk',sans-serif !important; }}

  .footer {{
    text-align:center; color:#94a3b8; font-size:.73rem;
    margin-top:2.5rem; padding-top:1rem;
    border-top: 1px solid var(--border);
  }}

  /* ═══════════ STATIUM 2.0 — design layer ═══════════ */
  :root {{
    --font-display: 'Big Shoulders Display', 'Space Grotesk', sans-serif;
    --font-ui: 'Space Grotesk', sans-serif;
    --font-data: 'IBM Plex Mono', monospace;
    --r-sm: 4px; --r-md: 8px; --r-lg: 14px;
    --ease-out: cubic-bezier(.2,.8,.2,1);
    --dur-1: 150ms; --dur-2: 260ms; --dur-3: 420ms;
  }}

  .block-container {{ padding-top: 3.6rem !important; }}
  /* Typography: scoreboard display for headlines + big numerals, mono for data */
  h1, h2, h3, h4 {{
    font-family: var(--font-display) !important; font-weight: 800 !important;
    text-transform: uppercase; letter-spacing: .6px !important; line-height: 1.05 !important;
  }}
  h3 {{ font-size: 2.1rem !important; }}
  h4 {{ font-size: 1.55rem !important; }}
  .stat-header {{ gap: 18px; }}
  .stat-title {{ font-family: var(--font-display); font-weight: 900; font-size: 3.4rem; letter-spacing: 5px; line-height: .92; }}
  .stat-tagline {{ letter-spacing: 2.6px; }}
  .stat-card-num {{ font-family: var(--font-display); font-size: 2.7rem; font-weight: 800; letter-spacing: .5px; line-height: 1; }}
  .vb-match {{ font-family: var(--font-display); font-size: 1.4rem; font-weight: 700; text-transform: uppercase; letter-spacing: .5px; }}
  .vb-odds-num {{ font-family: var(--font-display); font-size: 3.3rem; font-weight: 900; letter-spacing: 0; }}
  .pod-match {{ font-family: var(--font-display); font-size: 1.9rem; font-weight: 800; text-transform: uppercase; letter-spacing: .5px; line-height: 1; }}
  .pod-market {{ font-family: var(--font-display); font-size: 2.5rem; font-weight: 800; text-transform: uppercase; letter-spacing: .5px; line-height: 1; }}
  .pod-odds-num {{ font-family: var(--font-display); font-size: 3.6rem; font-weight: 900; letter-spacing: 0; }}
  .hit-team {{ font-family: var(--font-display); font-size: 1.6rem; font-weight: 800; text-transform: uppercase; letter-spacing: .5px; }}
  .hit-pct {{ font-family: var(--font-display); font-size: 3.6rem; font-weight: 900; }}
  .hit-val {{ font-family: var(--font-display); font-size: 1.8rem; font-weight: 800; }}

  /* Tabs: terminal labels */
  [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid var(--border); }}
  [data-baseweb="tab"] {{ background: transparent !important; }}
  [data-baseweb="tab"] p {{ font-family: var(--font-data) !important; font-size: .76rem !important; font-weight: 600 !important;
    text-transform: uppercase; letter-spacing: .8px; }}
  [data-baseweb="tab"][aria-selected="true"] p {{ color: var(--brand-ink) !important; }}
  [data-baseweb="tab-highlight"] {{ background: var(--brand) !important; height: 2px !important; box-shadow: 0 0 12px rgba(0,168,107,.8); }}

  /* Shapes: HUD corner brackets + pitch-line motif */
  .pod {{
    position: relative;
    background-image:
      url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='240' height='240' viewBox='0 0 240 240' fill='none' stroke='%2300A86B' stroke-opacity='.17' stroke-width='1.5'%3E%3Ccircle cx='120' cy='120' r='58'/%3E%3Ccircle cx='120' cy='120' r='3' fill='%2300A86B' fill-opacity='.25'/%3E%3Cline x1='120' y1='0' x2='120' y2='240'/%3E%3Cpath d='M0 76h40v88H0M240 76h-40v88h40'/%3E%3C/svg%3E"),
      linear-gradient(135deg, {BRAND_DARK} 0%, {BRAND_GRAPHITE} 100%);
    background-repeat: no-repeat, no-repeat;
    background-position: right -34px center, 0 0;
    background-size: 250px 250px, 100% 100%;
  }}
  .pod::before, .pod::after {{ content: ""; position: absolute; width: 16px; height: 16px; pointer-events: none; }}
  .pod::before {{ top: -1px; left: -1px; border-top: 2px solid var(--brand); border-left: 2px solid var(--brand); border-top-left-radius: 6px; }}
  .pod::after  {{ bottom: -1px; right: -1px; border-bottom: 2px solid var(--brand); border-right: 2px solid var(--brand); border-bottom-right-radius: 6px; }}
  .vb-card::before {{ content: ""; position: absolute; top: 7px; right: 7px; width: 10px; height: 10px;
    border-top: 1px solid var(--border-strong); border-right: 1px solid var(--border-strong); transition: border-color var(--dur-1) ease; pointer-events: none; }}
  .vb-card:hover::before {{ border-color: var(--brand); }}

  /* Texture: fine film grain over everything (static, GPU-cheap) */
  [data-testid="stApp"]::after {{
    content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 2147483000; opacity: .045;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='180' height='180'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='2' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0 0 .6 0'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  }}

  /* Motion: live pulse, picks tape, bar growth, loading skeleton */
  .live-dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--brand);
    margin-right: 7px; vertical-align: 1px; animation: livePulse 1.8s var(--ease-out) infinite; }}
  @keyframes livePulse {{
    0%   {{ box-shadow: 0 0 0 0 rgba(0,168,107,.55); }}
    70%  {{ box-shadow: 0 0 0 8px rgba(0,168,107,0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(0,168,107,0); }}
  }}
  .tape {{ overflow: hidden; white-space: nowrap; border-top: 1px solid var(--border); border-bottom: 1px solid var(--border);
    background: linear-gradient(90deg, var(--surface), var(--surface-2), var(--surface)); margin: 4px 0 2px;
    -webkit-mask-image: linear-gradient(90deg, transparent, #000 6%, #000 94%, transparent);
            mask-image: linear-gradient(90deg, transparent, #000 6%, #000 94%, transparent); }}
  .tape-track {{ display: inline-flex; animation: tapeMove 52s linear infinite; will-change: transform; }}
  .tape:hover .tape-track {{ animation-play-state: paused; }}
  .tape-item {{ display: inline-flex; align-items: center; gap: 8px; padding: 7px 22px; font-family: var(--font-data);
    font-size: .72rem; color: var(--text-soft); border-right: 1px solid var(--border); }}
  .tape-item b {{ color: var(--text); font-weight: 600; letter-spacing: .3px; text-transform: uppercase; }}
  .tape-odds {{ color: var(--brand); font-weight: 700; }}
  .tape-ev   {{ color: var(--brand-ink); }}
  @keyframes tapeMove {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-50%); }} }}
  .pb-home, .pb-draw, .pb-away, .cpb-home, .cpb-draw, .cpb-away {{ transform-origin: left center; animation: barGrow .6s var(--ease-out) both; }}
  @keyframes barGrow {{ from {{ transform: scaleX(0); opacity: .4; }} to {{ transform: scaleX(1); opacity: 1; }} }}
  [data-testid="stSpinner"]::after {{
    content: ""; display: block; height: 170px; margin-top: 14px; border-radius: var(--r-md); border: 1px solid var(--border);
    background: linear-gradient(100deg, var(--surface) 30%, var(--surface-3) 50%, var(--surface) 70%);
    background-size: 220% 100%; animation: skel 1.3s linear infinite;
  }}
  @keyframes skel {{ from {{ background-position: 120% 0; }} to {{ background-position: -120% 0; }} }}
  .stButton > button:active {{ transform: scale(.97); }}

  /* ═══════════ Light base — overrides for classes tinted during the dark pass ═══════════ */
  .stat-card, .vb-card {{ box-shadow: 0 1px 2px rgba(16,24,40,.05); }}
  .ev-high   {{ background: rgba(0,168,107,.10); color: #007a4d; border: 1px solid rgba(0,168,107,.30); }}
  .ev-medium {{ background: #f1f4f8; color: #3A404A; border: 1px solid #d9e0e8; }}
  .ev-low    {{ background: rgba(217,119,6,.10); color: #b45f06; border: 1px solid rgba(217,119,6,.32); }}
  .conf-high   {{ background: rgba(0,168,107,.10); color: #007a4d; border: 1px solid rgba(0,168,107,.30); }}
  .conf-medium {{ background: #f1f4f8; color: #3A404A; border: 1px solid #d9e0e8; }}
  .conf-low    {{ background: rgba(217,119,6,.10); color: #b45f06; border: 1px solid rgba(217,119,6,.32); }}
  .ctx-title      {{ background:#fef9c3; color:#854d0e; border:1px solid #fde047; }}
  .ctx-champion   {{ background:#eff6ff; color:#1d4ed8; border:1px solid #bfdbfe; }}
  .ctx-champ-won  {{ background:rgba(0,168,107,.10); color:#007a4d; border:1px solid rgba(0,168,107,.30); }}
  .ctx-europa     {{ background:rgba(0,168,107,.08); color:#007a4d; border:1px solid rgba(0,168,107,.25); }}
  .ctx-nearrel    {{ background:#fff7ed; color:#c2410c; border:1px solid #fed7aa; }}
  .ctx-relegation {{ background:#fef2f2; color:#dc2626; border:1px solid #fecaca; }}
  .ctx-alert      {{ background:#fffbeb; border:1px solid #fde68a; color:#92400e; }}
  .hit-pct.hi  {{ color:#0e9f63; }}
  .hit-pct.lo  {{ color:#d33f37; }}
  .tz-conf.ok   {{ background: rgba(0,168,107,.08); border-color:{GREEN_600}; color:#006b43; }}
  .tz-conf.warn {{ background:#fffbeb; border-color:#fde68a; color:#92400e; }}
  [data-testid="stApp"]::after {{
    opacity: .05;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='180' height='180'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='2' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 .7 0'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  }}
  /* picks tape as an ink strip against the white page */
  .tape {{ background: {BRAND_DARK}; border-color: {BRAND_DARK}; border-radius: 6px; }}
  .tape-item {{ color: #aab6c4; border-right: 1px solid #1c2530; }}
  .tape-item b {{ color: #ffffff; }}
  .tape-odds {{ color: #2bd48f; }}
  .tape-ev   {{ color: #7be3b8; }}

  /* ═══════════ Composition: radar, match strip, compact pick cards, empty state ═══════════ */
  .radar {{ background: var(--surface); border: 1px solid var(--border); border-radius: var(--r-md); padding: 16px 18px;
    height: 100%; box-sizing: border-box; box-shadow: 0 1px 2px rgba(16,24,40,.05); }}
  .rd-tag {{ font-family: var(--font-data); font-size: .66rem; letter-spacing: 1.4px; color: var(--text-muted); font-weight: 600; }}
  .rd-big {{ display: flex; align-items: baseline; gap: 10px; margin: 6px 0 12px; }}
  .rd-big span {{ font-family: var(--font-display); font-weight: 900; font-size: 3.8rem; line-height: .9; color: var(--text); }}
  .rd-big small {{ font-family: var(--font-data); font-size: .72rem; color: var(--text-muted); }}
  .rd-kpis {{ display: flex; gap: 24px; margin-bottom: 12px; }}
  .rd-kpis b {{ display: block; font-family: var(--font-display); font-weight: 800; font-size: 1.7rem; color: var(--brand-ink); line-height: 1; }}
  .rd-kpis span {{ font-family: var(--font-data); font-size: .62rem; letter-spacing: .8px; text-transform: uppercase; color: var(--text-muted); }}
  .rd-row {{ display: flex; align-items: center; gap: 10px; margin: 6px 0; font-family: var(--font-data); font-size: .72rem; color: var(--text-soft); }}
  .rd-lbl {{ width: 74px; }}
  .rd-bar {{ flex: 1; height: 6px; background: var(--surface-3); border-radius: 99px; overflow: hidden; }}
  .rd-bar i {{ display: block; height: 100%; border-radius: 99px; transform-origin: left; animation: barGrow .7s var(--ease-out) both; }}
  .rd-n {{ width: 20px; text-align: right; font-weight: 700; color: var(--text); }}

  .mh {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    padding: 6px 0 9px; margin: 26px 0 12px; border-bottom: 1px solid var(--border-strong); position: relative; }}
  .mh::after {{ content: ""; position: absolute; left: 0; bottom: -1px; width: 56px; height: 3px; background: var(--brand); border-radius: 2px; }}
  .mh-teams {{ font-family: var(--font-display); font-weight: 800; font-size: 1.75rem; text-transform: uppercase; letter-spacing: .5px; color: var(--text); line-height: 1; }}
  .mh-teams span {{ color: var(--text-dim); font-weight: 600; font-size: 1.1rem; margin: 0 4px; }}
  .mh-meta {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .mh-chip {{ display: inline-flex; align-items: center; gap: 5px; font-family: var(--font-data); font-size: .70rem; color: var(--text-soft);
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 99px; padding: 3px 10px; }}
  .mh-chip.hi {{ background: rgba(0,168,107,.10); border-color: rgba(0,168,107,.30); color: var(--brand-ink); font-weight: 600; }}

  .vb-top {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; }}
  .vb-mkt {{ font-family: var(--font-display); font-weight: 800; font-size: 1.9rem; text-transform: uppercase; letter-spacing: .5px; line-height: 1; color: var(--text); }}
  .vb-chips {{ display: flex; gap: 6px; flex-wrap: wrap; margin-top: 9px; }}
  .vb-chip {{ display: inline-block; font-family: var(--font-data); font-size: .70rem; color: var(--text-soft);
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 4px; padding: 2px 8px; }}
  .vb-chip b {{ color: var(--text); font-weight: 700; }}
  .vb-vs {{ color: var(--text-dim); font-size: .75rem; align-self: center; margin: 0 2px; }}
  .vb-odds-num {{ font-size: 2.9rem !important; }}

  .empty {{ text-align: center; padding: 34px 20px; border: 1px dashed var(--border-strong); border-radius: var(--r-md);
    background: var(--surface-2); margin: 10px 0; }}
  .empty-t {{ font-family: var(--font-display); font-weight: 800; font-size: 1.7rem; text-transform: uppercase; letter-spacing: .5px; color: var(--text); margin-top: 8px; }}
  .empty-s {{ font-family: var(--font-ui); font-size: .88rem; color: var(--text-muted); margin-top: 4px; }}

  /* ═══════════ v3: button rebrand, probability comparison, trust ═══════════ */
  .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
    font-family: var(--font-data) !important; font-size: .74rem !important; font-weight: 600 !important;
    letter-spacing: .9px; text-transform: uppercase; border-radius: 999px !important; padding: .5rem 1.15rem !important;
    border: 1px solid var(--border-strong) !important; background: var(--surface) !important; color: var(--text) !important;
    box-shadow: 0 1px 0 rgba(16,24,40,.04) !important; transform: none !important;
    transition: background var(--dur-1) ease, border-color var(--dur-1) ease, color var(--dur-1) ease, box-shadow var(--dur-1) ease !important;
  }}
  .stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {{
    border-color: var(--brand) !important; color: var(--brand-ink) !important; background: rgba(0,168,107,.07) !important;
    box-shadow: 0 0 0 3px rgba(0,168,107,.12) !important; transform: none !important;
  }}
  .stButton > button:active, .stDownloadButton > button:active {{ transform: scale(.97) !important; }}
  .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {{ outline: 2px solid rgba(0,168,107,.55) !important; outline-offset: 2px; }}
  .stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"],
  button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {{
    background: {BRAND_DARK} !important; border-color: {BRAND_DARK} !important; color: #ffffff !important;
  }}
  .stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover,
  button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{
    background: var(--brand) !important; border-color: var(--brand) !important; color: #ffffff !important;
  }}
  .stButton > button:disabled, .stDownloadButton > button:disabled {{ opacity: .45 !important; cursor: not-allowed; }}
  .stButton > button p, .stDownloadButton > button p {{ font-family: inherit !important; font-size: inherit !important; font-weight: inherit !important; letter-spacing: inherit; }}

  .pc {{ margin-top: 12px; display: grid; gap: 5px; }}
  .pc-row {{ display: grid; grid-template-columns: 78px 1fr 36px; align-items: center; gap: 10px;
    font-family: var(--font-data); font-size: .70rem; color: var(--text-muted); }}
  .pc-row b {{ color: var(--text); text-align: right; font-weight: 700; }}
  .pc-bar {{ height: 7px; background: var(--surface-3); border-radius: 99px; overflow: hidden; }}
  .pc-bar i {{ display: block; height: 100%; border-radius: 99px; transform-origin: left; animation: barGrow .6s var(--ease-out) both; }}
  .pc-bar i.a {{ background: #b6c0cc; }}
  .pc-bar i.b {{ background: #7b8696; }}
  .pc-bar i.c {{ background: {BRAND_GREEN}; }}

  /* ═══════════ v4 — MINIMAL / HIGH IMPACT ═══════════
     Principles: one typeface, one accent, hairlines instead of boxes,
     huge numerals as the only "loud" element, generous whitespace. */
  :root {{
    --font-display: 'Space Grotesk', sans-serif;
    --font-data: 'Space Grotesk', sans-serif;
    --border: #ececec; --border-strong: #d8d8d8;
    --surface-2: #f7f7f6; --surface-3: #eeeeec;
    --text: #0a0a0a; --text-soft: #3d3d3d; --text-muted: #7a7a7a; --text-dim: #b0b0b0;
    --r-sm: 8px; --r-md: 16px; --r-lg: 22px;
  }}
  html, body, [class*="css"] {{ -webkit-font-smoothing: antialiased; font-feature-settings: "tnum" 1, "ss01" 1; }}

  /* remove decoration: halftone, grain, HUD corners, glow, hover jumps */
  [data-testid="stMain"]::before, [data-testid="stApp"]::after,
  .pod::before, .pod::after, .vb-card::before, .mh::after, .grad-line {{ display: none !important; content: none !important; }}
  .live-dot {{ animation: none; box-shadow: none; }}
  [data-testid="stAlert"]:hover, div[data-testid="stMetric"]:hover {{ transform: none; }}
  [data-testid="stExpander"]:hover {{ box-shadow: none !important; border-color: var(--border-strong) !important; }}
  .main .block-container {{ animation: none; }}
  [data-testid="stMain"] > div:first-child {{ background: transparent !important; }}

  .block-container {{ max-width: 1120px !important; padding-top: 3.2rem !important; }}

  /* type: sentence-case, tight, heavy */
  h1, h2, h3, h4 {{ text-transform: none !important; letter-spacing: -0.035em !important; font-weight: 700 !important; line-height: 1.05 !important; }}
  h3 {{ font-size: 2.4rem !important; }}
  h4 {{ font-size: 1.5rem !important; }}
  .stat-title {{ font-size: 2.1rem; font-weight: 700; letter-spacing: -0.04em; text-transform: none; line-height: 1; }}
  .stat-tagline {{ font-size: .7rem; letter-spacing: .16em; font-weight: 500; color: var(--text-muted); }}
  .stat-subtitle {{ display: none; }}
  .stat-header {{ padding: 6px 0 14px; }}

  /* tabs: plain words, black underline */
  [data-baseweb="tab-list"] {{ gap: 22px; border-bottom: 1px solid var(--border); }}
  [data-baseweb="tab"] {{ padding: 10px 0 !important; }}
  [data-baseweb="tab"] p {{ font-family: var(--font-ui) !important; font-size: .92rem !important; font-weight: 500 !important; text-transform: none; letter-spacing: -0.01em; color: var(--text-muted); }}
  [data-baseweb="tab"][aria-selected="true"] p {{ color: var(--text) !important; font-weight: 600 !important; }}
  [data-testid="stTabs"] button:hover {{ background: transparent !important; color: var(--text) !important; }}
  [data-baseweb="tab-highlight"] {{ background: var(--text) !important; height: 2px !important; box-shadow: none !important; }}

  /* buttons: sentence-case; primary = solid black */
  .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
    font-family: var(--font-ui) !important; font-size: .86rem !important; font-weight: 500 !important;
    letter-spacing: -0.005em; text-transform: none; box-shadow: none !important; padding: .55rem 1.3rem !important;
    border: 1px solid var(--border-strong) !important; }}
  .stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {{
    border-color: var(--text) !important; color: var(--text) !important; background: var(--surface) !important; box-shadow: none !important; }}
  .stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {{
    background: var(--text) !important; border-color: var(--text) !important; color: #fff !important; }}
  .stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {{ background: #2a2a2a !important; border-color: #2a2a2a !important; color: #fff !important; }}

  /* pills (period, scope…): quiet outline, selected = black */
  [data-testid="stRadio"] label[data-baseweb="radio"], [data-testid="stRadio"] label[data-testid="stRadioOption"] {{
    border-color: var(--border-strong); padding: 5px 16px !important; }}
  [data-testid="stRadio"] label[data-baseweb="radio"]:hover, [data-testid="stRadio"] label[data-testid="stRadioOption"]:hover {{ border-color: var(--text); }}
  [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked),
  [data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"],
  [data-testid="stRadio"] label[data-testid="stRadioOption"]:has(input:checked) {{ background: var(--text); border-color: var(--text); }}
  [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p,
  [data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] p,
  [data-testid="stRadio"] label[data-testid="stRadioOption"]:has(input:checked) p {{ color: #fff !important; font-weight: 500; }}

  /* sidebar: same canvas as the page, hairline divider */
  [data-testid="stSidebar"] {{ background: #fafaf9 !important; border-right: 1px solid var(--border); }}

  /* picks tape: hairline text strip, no ink block */
  .tape {{ background: transparent !important; border: 0 !important; border-bottom: 1px solid var(--border) !important; border-radius: 0 !important; margin: 0 0 6px; }}
  .tape-item {{ color: var(--text-muted); border-right: 0; font-family: var(--font-ui); font-size: .78rem; padding: 8px 20px; }}
  .tape-item b {{ color: var(--text); text-transform: none; letter-spacing: 0; font-weight: 600; }}
  .tape-odds {{ color: var(--text) !important; font-weight: 700; }}
  .tape-ev {{ color: var(--brand-ink) !important; }}

  /* HERO — the one loud element: solid black, giant numerals */
  .pod {{ background: #0a0a0a !important; background-image: none !important; border: 0; border-radius: var(--r-lg); padding: 30px 32px; margin: 0 0 18px; }}
  .pod-tag {{ font-family: var(--font-ui); font-size: .72rem; letter-spacing: .14em; font-weight: 500; color: #8a8a8a; }}
  .pod-match {{ font-size: 1.05rem; font-weight: 500; text-transform: none; letter-spacing: -0.01em; color: #bdbdbd; margin-top: 10px; line-height: 1.2; }}
  .pod-market {{ font-size: 3.6rem; font-weight: 700; text-transform: none; letter-spacing: -0.045em; line-height: .98; color: #fff; }}
  .pod-meta, .pod-sub {{ font-family: var(--font-ui); font-size: .82rem; color: #8a8a8a; }}
  .pod-odds {{ border: 0; padding: 0; text-align: right; }}
  .pod-odds-lbl {{ font-family: var(--font-ui); font-size: .72rem; letter-spacing: .1em; color: #8a8a8a; }}
  .pod-odds-num {{ font-size: 5.6rem; font-weight: 700; letter-spacing: -0.06em; color: #2bd48f; line-height: .9; }}

  .pod-market .pod-meta {{ font-size: .86rem; font-weight: 400; letter-spacing: 0; text-transform: none; line-height: 1.4; margin-top: 16px; color: #9a9a9a; }}
  .pod-meta svg {{ margin-right: 4px; }}
  .pod-row {{ flex-wrap: nowrap; align-items: flex-end; margin-top: 22px; }}
  .pod-market {{ flex: 1; min-width: 0; font-size: 3.2rem; }}
  .pod-odds {{ flex-shrink: 0; }}
  .pod-odds-num {{ font-size: 5rem; }}
  @media (max-width: 760px) {{ .pod-row {{ flex-wrap: wrap; }} .pod-odds {{ text-align: left; }} .pod-market {{ font-size: 2.4rem; }} .pod-odds-num {{ font-size: 3.6rem; }} }}
  /* sidebar: drop the mono/terminal voice */
  [data-testid="stSidebar"] [style*="IBM Plex Mono"], [data-testid="stSidebar"] [style*="Plex"] {{ font-family: var(--font-ui) !important; letter-spacing: 0 !important; text-transform: none !important; }}
  [data-testid="stSidebar"] [style*="rgba(0,168,107"][style*="border"] {{ background: transparent !important; border: 1px solid var(--border-strong) !important; border-radius: 14px !important; }}
  [data-testid="stSidebar"] [style*="text-transform:uppercase"] {{ font-size: .72rem !important; color: #8a8a8a !important; }}
  [data-testid="stSidebar"] label p {{ font-weight: 500; color: var(--text-soft); }}
  /* radar + generic panels: no shadow, hairline */
  .radar, .stat-card {{ box-shadow: none; border: 1px solid var(--border); border-top: 1px solid var(--border); border-radius: var(--r-md); }}
  .rd-tag {{ font-family: var(--font-ui); letter-spacing: .12em; font-weight: 500; }}
  .rd-big span {{ font-size: 4.6rem; font-weight: 700; letter-spacing: -0.06em; }}
  .rd-kpis b {{ font-weight: 700; letter-spacing: -0.03em; color: var(--text); }}
  .rd-kpis span, .rd-row, .rd-big small {{ font-family: var(--font-ui); }}
  .rd-bar i {{ background: var(--text) !important; }}

  /* match header: just a title and a hairline */
  .mh {{ margin: 38px 0 14px; padding: 0 0 12px; border-bottom: 1px solid var(--border); }}
  .mh-teams {{ font-size: 1.5rem; font-weight: 700; text-transform: none; letter-spacing: -0.03em; }}
  .mh-teams span {{ font-weight: 400; font-size: 1rem; }}
  .mh-chip {{ background: transparent; border: 0; padding: 0 0 0 10px; font-family: var(--font-ui); font-size: .78rem; color: var(--text-muted); }}
  .mh-chip.hi {{ background: transparent; border: 0; color: var(--brand-ink); font-weight: 600; }}

  /* pick cards: white, hairline, big numeral — no colour rails */
  [data-testid="stMain"] .vb-card, [data-testid="stMain"] .vb-card-high, [data-testid="stMain"] .vb-card-medium, [data-testid="stMain"] .vb-card-low {{
    background: var(--surface); border: 1px solid var(--border) !important; border-left: 1px solid var(--border) !important;
    border-radius: var(--r-md); padding: 22px 24px; box-shadow: none !important; opacity: 1 !important;
    transition: border-color var(--dur-2) ease, transform var(--dur-2) var(--ease-out); }}
  [data-testid="stMain"] .vb-card:hover {{ border-color: var(--text) !important; transform: translateY(-2px); }}
  .vb-mkt {{ font-size: 1.55rem; font-weight: 700; text-transform: none; letter-spacing: -0.035em; }}
  .vb-odds-hero {{ background: transparent !important; border: 0 !important; padding: 0; min-width: 0; text-align: right; }}
  .vb-odds-num {{ font-size: 3.4rem !important; font-weight: 700; letter-spacing: -0.06em; color: var(--text) !important; }}
  .vb-odds-lbl, .vb-ev-sub, .vb-bk-tag {{ font-family: var(--font-ui); color: var(--text-muted) !important; }}
  .vb-odds-lbl {{ letter-spacing: .1em; }}
  .vb-ev-sub {{ color: var(--brand-ink) !important; font-weight: 600; }}
  .vb-chip {{ background: transparent; border: 0; border-radius: 0; padding: 0 12px 0 0; font-family: var(--font-ui); font-size: .78rem; color: var(--text-muted); }}
  .vb-chip b {{ color: var(--text); font-weight: 600; }}
  .ev-pill, .conf-tag, .ctx-badge {{ font-family: var(--font-ui); border-radius: 999px; }}

  /* probability comparison: monochrome, accent only for STATIUM */
  .pc-row {{ font-family: var(--font-ui); font-size: .76rem; }}
  .pc-bar {{ height: 4px; }}
  .pc-bar i.a {{ background: #d6d6d4; }}
  .pc-bar i.b {{ background: #8c8c8a; }}
  .pc-bar i.c {{ background: var(--text); }}

  /* data, forms, expanders: flatter */
  [data-testid="stExpander"] {{ border: 1px solid var(--border) !important; border-radius: var(--r-md) !important; box-shadow: none !important; background: transparent; }}
  [data-baseweb="select"] > div, .stTextInput input, .stNumberInput input {{ border-radius: 12px !important; border-color: var(--border-strong) !important; }}
  [data-baseweb="select"] > div:focus-within, .stTextInput input:focus {{ border-color: var(--text) !important; box-shadow: 0 0 0 3px rgba(10,10,10,.08) !important; }}
  .empty {{ background: transparent; border-radius: var(--r-md); }}
  .empty-t {{ text-transform: none; letter-spacing: -0.03em; font-weight: 700; }}
  .hit-team {{ text-transform: none; letter-spacing: -0.03em; }}
  .hit-pct {{ font-weight: 700; letter-spacing: -0.05em; }}
  .hit-val {{ font-weight: 700; }}
  .hit-card {{ border-radius: 12px; }}
  .footer {{ border-top: 1px solid var(--border); color: var(--text-muted); }}

  @media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{ animation-duration: .01ms !important; animation-iteration-count: 1 !important; transition-duration: .01ms !important; }}
    .tape-track {{ animation: none; }}
    .tape {{ overflow-x: auto; }}
  }}
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════
FD_BASE   = "https://api.football-data.org/v4"
ODDS_BASE = "https://api.the-odds-api.com/v4"
FDCO_BASE = "https://www.football-data.co.uk/mmz4281"

# Códigos de football-data.co.uk por liga (fd_code → fdco_code)
FDCO_LEAGUES = {
    "PL":  "E0",   # Premier League
    "PD":  "SP1",  # La Liga
    "SA":  "I1",   # Serie A
    "BL1": "D1",   # Bundesliga
    "FL1": "F1",   # Ligue 1
}

# ── Hora local del usuario: Perú (America/Lima) — UTC-5 todo el año, sin DST ──
PERU_OFFSET = timedelta(hours=-5)

def to_lima(dt):
    """Convierte un datetime (con o sin tz, asumido UTC) a hora de Perú (UTC-5)."""
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt + PERU_OFFSET

def fmt_match_dt(date_str, fmt="%a %d/%m · %H:%M"):
    """Formatea una fecha ISO en UTC (ej. '2026-06-11T19:00:00Z') a hora de Perú legible."""
    try:
        dt = datetime.fromisoformat(str(date_str).replace("Z", "+00:00"))
    except Exception:
        return str(date_str)
    return to_lima(dt).strftime(fmt) + " (PE)"

LEAGUES = {
    "🇬🇧 Premier League": {"fd":"PL",  "odds":"soccer_epl",               "games":38,"teams":20,"cl":4,"euro":6,"rel":3},
    "🇪🇸 La Liga":         {"fd":"PD",  "odds":"soccer_spain_la_liga",      "games":38,"teams":20,"cl":4,"euro":7,"rel":3},
    "🇮🇹 Serie A":         {"fd":"SA",  "odds":"soccer_italy_serie_a",      "games":38,"teams":20,"cl":4,"euro":7,"rel":3},
    "🇩🇪 Bundesliga":      {"fd":"BL1", "odds":"soccer_germany_bundesliga", "games":34,"teams":18,"cl":4,"euro":6,"rel":2},
    "🇫🇷 Ligue 1":         {"fd":"FL1", "odds":"soccer_france_ligue_one",   "games":34,"teams":18,"cl":3,"euro":5,"rel":3},
}

LEAGUE_THEMES = {
    "🇬🇧 Premier League": {"accent":"#8a3ea0","light":"rgba(138,62,160,0.10)","bg":"rgba(138,62,160,0.03)"},
    "🇪🇸 La Liga":         {"accent":"#FF4B00","light":"rgba(255,75,0,0.08)","bg":"rgba(255,75,0,0.020)"},
    "🇮🇹 Serie A":         {"accent":"#2f7be0","light":"rgba(47,123,224,0.10)","bg":"rgba(47,123,224,0.03)"},
    "🇩🇪 Bundesliga":      {"accent":"#d20515","light":"rgba(210,5,21,0.08)","bg":"rgba(210,5,21,0.020)"},
    "🇫🇷 Ligue 1":         {"accent":"#4a7fd4","light":"rgba(74,127,212,0.10)","bg":"rgba(74,127,212,0.03)"},
}

def _season_start_year():
    """Año de inicio de la temporada activa o próxima. Ej: agosto 2026 → 2026 (temporada 26/27)."""
    now = datetime.utcnow()
    return now.year if now.month >= 8 else now.year - 1

def _season_label():
    y = _season_start_year()
    return f"{y}/{str(y+1)[-2:]}"

def _is_off_season():
    """Receso de verano europeo: junio y julio."""
    return datetime.utcnow().month in (6, 7)

def _sidebar_banner_html():
    now = datetime.utcnow()
    if now.month == 6 or (now.month == 7 and now.day <= 19):
        # Mundial activo (aprox. 15 jun – 19 jul 2026)
        return (
            f'<span style="font-size:1.1rem">{icon("globe",18,BRAND_GREEN)}</span>'
            '<div><div style="font-size:.68rem;font-weight:700;color:#00A86B;letter-spacing:.4px;'
            'font-family:\'IBM Plex Mono\',monospace">EN VIVO · FOCO MUNDIAL 2026</div>'
            '<div style="font-size:.65rem;color:var(--text-muted);margin-top:1px">Las grandes ligas están en receso de temporada</div>'
            '</div>'
        )
    elif now.month == 7:
        # Post-Mundial, pre-temporada
        return (
            f'<span style="font-size:1.1rem">{icon("clock",18,"#f59e0b")}</span>'
            '<div><div style="font-size:.68rem;font-weight:700;color:#f59e0b;letter-spacing:.4px;'
            f'font-family:\'IBM Plex Mono\',monospace">PRETEMPORADA · {_season_label()}</div>'
            '<div style="font-size:.65rem;color:var(--text-muted);margin-top:1px">Las ligas arrancan en agosto</div>'
            '</div>'
        )
    else:
        # Temporada activa
        return (
            '<span class="live-dot"></span>'
            '<div><div style="font-size:.7rem;font-weight:600;color:#00A86B;letter-spacing:.4px;'
            f'font-family:\'IBM Plex Mono\',monospace">TEMPORADA {_season_label()} · EN CURSO</div>'
            '<div style="font-size:.65rem;color:var(--text-muted);margin-top:1px">Análisis en tiempo real</div>'
            '</div>'
        )

MIN_ODDS     = 1.35
MAX_ODDS     = 7.00
MAX_EDGE     = 0.17
SHRINKAGE_K  = 10
DECAY_RATE   = 0.010       # Ligas de club: peso ~0% a 1.5 años
INTL_DECAY   = 0.0006      # Selecciones: peso ~64% a 2 años, ~41% a 3 años
LATE_SEASON  = 5

@st.cache_resource
def get_supabase():
    url = st.secrets["SUPABASE_URL"]
    key = st.secrets["SUPABASE_KEY"]
    return create_client(url, key)

# ── Fuentes internacionales para el modelo WC ─────────────────
# Pesos de competición: eliminatorias = 1.0, torneos mayores ≈ 0.90,
# Nations League ≈ 0.80, amistosos oficiales FIFA ≈ 0.50
# Los amistosos NO oficiales / sub-23 no aparecen en football-data.org.
# Solo se consideran partidos de selecciones absolutas (A-team).
INTL_SOURCES = [
    # (fd_code,  peso_competicion,  etiqueta)
    ("WC",  1.00, "Copa del Mundo"),         # partidos del propio torneo
    ("WCQ", 1.00, "Eliminatorias"),          # clasificatorias WC (requiere plan API ≥ Tier 2)
    ("EC",  0.90, "Eurocopa"),               # Euros para selecciones UEFA
    ("ECQ", 0.85, "Clasif. Eurocopa"),       # clasificatorias UEFA
    ("CA",  0.90, "Copa América"),           # CONMEBOL / CONCACAF
    ("GC",  0.75, "Copa Oro"),               # CONCACAF — clave para México/USA/Canadá
    ("NL",  0.80, "Nations League UEFA"),    # competitivo, fechas FIFA regulares
    ("CNL", 0.75, "Nations League CONCACAF"),# CONCACAF Nations League
    ("WCF", 0.50, "Amistosos FIFA"),         # amistosos oficiales A-team
]

# Países sede 2026: no clasificaron vía eliminatorias →
# sus amistosos / Copa Oro / CONCACAF NL tienen peso elevado (= clasificatorias)
HOST_NATIONS = {"united states", "usa", "u.s.a.", "canada", "mexico", "méxico"}

# 48 selecciones clasificadas al Mundial 2026
WC2026_QUALIFIED = {
    # CONMEBOL (6)
    "Argentina","Brazil","Colombia","Ecuador","Uruguay","Venezuela",
    # UEFA (16)
    "Germany","Spain","France","England","Portugal","Netherlands",
    "Belgium","Croatia","Austria","Serbia","Czech Republic",
    "Turkey","Georgia","Slovenia",
    # CONCACAF (6) — sede + clasificados
    "United States","Mexico","Canada","Panama","Costa Rica","Honduras",
    # CAF (9)
    "Morocco","Senegal","Egypt","Nigeria","Cameroon","South Africa",
    "Algeria","Tunisia","Ivory Coast",
    # AFC (8)
    "Japan","South Korea","Saudi Arabia","Iran","Australia",
    "Jordan","Iraq","Uzbekistan",
    # OFC (1)
    "New Zealand",
    # CONMEBOL repechaje (1)
    "Bolivia",
    # UEFA playoffs (pendientes al momento de codificación — se incluyen los probables)
    "Ukraine","Greece","Poland","Iceland",
    # Interconfederal repechaje (pendientes)
    "Indonesia","Bahrain","New Caledonia","Venezuela",
}

# ═══════════════════════════════════════════════════════════
# API
# ═══════════════════════════════════════════════════════════
def _fd_get(api_key, endpoint, params=None):
    try:
        r = requests.get(f"{FD_BASE}{endpoint}", headers={"X-Auth-Token": api_key},
                         params=params, timeout=12)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None

def _odds_get(api_key, endpoint, params=None):
    try:
        r = requests.get(f"{ODDS_BASE}{endpoint}",
                         params={"apiKey": api_key, **(params or {})}, timeout=12)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_season_matches(fd_key, fd_code):
    data = _fd_get(fd_key, f"/competitions/{fd_code}/matches", {"status":"FINISHED"})
    if not data: return pd.DataFrame()
    rows = []
    for m in data.get("matches", []):
        ft = m.get("score", {}).get("fullTime", {})
        if ft.get("home") is not None:
            rows.append({"date":m["utcDate"],
                "home_id":m["homeTeam"]["id"],"home_name":m["homeTeam"]["name"],
                "away_id":m["awayTeam"]["id"],"away_name":m["awayTeam"]["name"],
                "home_goals":ft["home"],"away_goals":ft["away"]})
    return pd.DataFrame(rows)

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_upcoming_matches(fd_key, fd_code, days=7):
    today  = datetime.utcnow().strftime("%Y-%m-%d")
    future = (datetime.utcnow()+timedelta(days=days)).strftime("%Y-%m-%d")
    data = _fd_get(fd_key, f"/competitions/{fd_code}/matches",
                   {"status":"SCHEDULED","dateFrom":today,"dateTo":future})
    if not data: return []
    # Nota: en torneos como el Mundial, algunos cruces aún no definen equipo
    # (ej. "Ganador Grupo A") y football-data.org devuelve `name: null` — lo
    # normalizamos a un texto legible para evitar errores de tipo más adelante.
    return [{"id":m["id"],"date":m["utcDate"],
             "home_id":m["homeTeam"]["id"],"home_name":m["homeTeam"].get("name") or "Por definir",
             "away_id":m["awayTeam"]["id"],"away_name":m["awayTeam"].get("name") or "Por definir",
             "matchday":m.get("matchday") or 0} for m in data.get("matches",[])]

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_standings(fd_key, fd_code):
    data = _fd_get(fd_key, f"/competitions/{fd_code}/standings")
    if not data: return pd.DataFrame()
    rr_rows = []
    for s in data.get("standings", []):
        stype = s.get("type", "")
        if stype == "TOTAL":
            # Liga — tabla única
            return pd.DataFrame([{
                "position": e["position"], "team_id": e["team"]["id"],
                "team_name": e["team"]["name"], "played": e["playedGames"],
                "points": e["points"], "gf": e["goalsFor"],
                "ga": e["goalsAgainst"], "gd": e["goalDifference"],
            } for e in s.get("table", [])])
        elif stype == "ROUND_ROBIN":
            # Torneo (Mundial, Euros) — grupos separados; los concatenamos
            group_name = s.get("group", "")
            for e in s.get("table", []):
                rr_rows.append({
                    "position": e["position"], "team_id": e["team"]["id"],
                    "team_name": e["team"]["name"], "played": e["playedGames"],
                    "points": e["points"], "gf": e["goalsFor"],
                    "ga": e["goalsAgainst"], "gd": e["goalDifference"],
                    "group": group_name,
                })
    if rr_rows:
        return pd.DataFrame(rr_rows)
    return pd.DataFrame()

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_historical_seasons(fd_code, n_seasons=2):
    """
    Descarga hasta n_seasons temporadas históricas desde football-data.co.uk (gratis).
    Devuelve DataFrame con columnas de goles + corners + tiros para uso futuro.
    """
    league_code = FDCO_LEAGUES.get(fd_code)
    if not league_code:
        return pd.DataFrame()

    now = datetime.utcnow()
    sy_current = now.year if now.month >= 7 else now.year - 1

    all_parts = []
    for i in range(0, n_seasons + 1):   # i=0 intenta la temporada recién finalizada
        sy = sy_current - i
        ey = sy + 1
        season = f"{str(sy)[-2:]}{str(ey)[-2:]}"
        url = f"{FDCO_BASE}/{season}/{league_code}.csv"
        try:
            df = pd.read_csv(url)
            needed = {"FTHG", "FTAG", "HomeTeam", "AwayTeam", "Date"}
            if not needed.issubset(df.columns):
                continue
            df = df.dropna(subset=["FTHG", "FTAG", "HomeTeam", "AwayTeam", "Date"])
            df["home_goals"]    = df["FTHG"].astype(int)
            df["away_goals"]    = df["FTAG"].astype(int)
            df["home_name_raw"] = df["HomeTeam"].astype(str).str.strip()
            df["away_name_raw"] = df["AwayTeam"].astype(str).str.strip()
            df["date"]          = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce").dt.strftime("%Y-%m-%dT12:00:00Z")
            df = df.dropna(subset=["date"])
            for col, key in [("home_corners","HC"),("away_corners","AC"),
                              ("home_shots","HS"),("away_shots","AS"),
                              ("home_shots_ot","HST"),("away_shots_ot","AST"),
                              ("home_fouls","HF"),("away_fouls","AF"),
                              ("home_yellow","HY"),("away_yellow","AY")]:
                df[col] = pd.to_numeric(df[key], errors="coerce") if key in df.columns else np.nan
            keep = ["date","home_name_raw","away_name_raw","home_goals","away_goals",
                    "home_corners","away_corners","home_shots","away_shots",
                    "home_shots_ot","away_shots_ot","home_fouls","away_fouls",
                    "home_yellow","away_yellow"]
            all_parts.append(df[keep])
        except Exception:
            continue

    if not all_parts:
        return pd.DataFrame()
    return pd.concat(all_parts, ignore_index=True)

def enrich_with_history(season_df, hist_df):
    """
    Añade partidos históricos al DataFrame de la temporada actual.
    Hace fuzzy match de nombres de equipos del CSV histórico contra los IDs del API.
    """
    if hist_df.empty:
        return season_df, pd.DataFrame()

    # Off-season: sin datos de la temporada actual pero sí tenemos histórico.
    # Usamos los nombres crudos del CSV como pseudo-IDs para que build_ratings funcione.
    if season_df.empty:
        stat_rows = []
        extra_cols = ["home_corners","away_corners","home_shots","away_shots","home_shots_ot","away_shots_ot","home_fouls","away_fouls","home_yellow","away_yellow"]
        for _, row in hist_df.iterrows():
            h_raw = row["home_name_raw"].strip()
            a_raw = row["away_name_raw"].strip()
            stat_row = {
                "date": row["date"],
                "home_id": h_raw, "home_name": h_raw,
                "away_id": a_raw, "away_name": a_raw,
                "home_goals": int(row["home_goals"]),
                "away_goals": int(row["away_goals"]),
            }
            for col in extra_cols:
                stat_row[col] = row.get(col, np.nan)
            stat_rows.append(stat_row)
        if not stat_rows:
            return season_df, pd.DataFrame()
        hist_mapped = pd.DataFrame(stat_rows)
        return season_df, hist_mapped

    name_map = {}
    for _, row in season_df.iterrows():
        name_map[row["home_name"].lower().strip()] = (row["home_id"], row["home_name"])
        name_map[row["away_name"].lower().strip()] = (row["away_id"], row["away_name"])

    def lookup(raw):
        q = raw.lower().strip()
        if q in name_map:
            return name_map[q]
        best_s, best_k = 0, None
        for key in name_map:
            s = _sim(q, key)
            if s > best_s:
                best_s, best_k = s, key
        return name_map[best_k] if best_s >= 0.60 else (None, None)

    rows = []
    stat_rows = []
    extra_cols = ["home_corners","away_corners","home_shots","away_shots","home_shots_ot","away_shots_ot","home_fouls","away_fouls","home_yellow","away_yellow"]
    for _, row in hist_df.iterrows():
        h_id, h_name = lookup(row["home_name_raw"])
        a_id, a_name = lookup(row["away_name_raw"])
        if h_id is None or a_id is None:
            continue
        base = {
            "date": row["date"],
            "home_id": h_id, "home_name": h_name,
            "away_id": a_id, "away_name": a_name,
            "home_goals": int(row["home_goals"]),
            "away_goals": int(row["away_goals"]),
        }
        rows.append(base)
        stat_row = {**base}
        for col in extra_cols:
            stat_row[col] = row.get(col, np.nan)
        stat_rows.append(stat_row)

    if not rows:
        return season_df, pd.DataFrame()

    combined = pd.concat([season_df, pd.DataFrame(rows)], ignore_index=True)
    combined.drop_duplicates(subset=["date","home_id","away_id"], keep="first", inplace=True)
    combined.sort_values("date", ascending=False, inplace=True)
    hist_mapped = pd.DataFrame(stat_rows)
    return combined.reset_index(drop=True), hist_mapped

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_intl_matches(fd_key):
    """
    Combina partidos de múltiples competiciones internacionales para construir
    ratings de selecciones. Cada partido lleva:
      - comp_weight : peso competitivo (1.0 = eliminatoria, 0.5 = amistoso)
      - comp_code   : código de competición de origen
      - comp_label  : etiqueta legible
    Los países sede (USA / Canadá / México) reciben peso 1.0 en sus partidos
    de GC / CNL / WCF porque no tuvieron eliminatorias.
    """
    def _is_host(name):
        return any(h in name.lower() for h in HOST_NATIONS)

    def _fetch_one(fd_code, base_w, label):
        data = _fd_get(fd_key, f"/competitions/{fd_code}/matches", {"status": "FINISHED"})
        if not data:
            return []
        rows = []
        for m in data.get("matches", []):
            ft = m.get("score", {}).get("fullTime", {})
            if ft.get("home") is None:
                continue
            home_name = m["homeTeam"]["name"]
            away_name = m["awayTeam"]["name"]
            if fd_code in ("GC", "CNL", "WCF", "CA", "NL") and (
                _is_host(home_name) or _is_host(away_name)
            ):
                comp_w = 1.0
            else:
                comp_w = base_w
            rows.append({
                "_mid":       m.get("id"),
                "date":       m["utcDate"],
                "home_id":    m["homeTeam"]["id"],
                "home_name":  home_name,
                "away_id":    m["awayTeam"]["id"],
                "away_name":  away_name,
                "home_goals": int(ft["home"]),
                "away_goals": int(ft["away"]),
                "comp_weight": comp_w,
                "comp_code":   fd_code,
                "comp_label":  label,
            })
        return rows

    all_rows = []
    seen_ids = set()
    with ThreadPoolExecutor(max_workers=len(INTL_SOURCES)) as ex:
        futures = {ex.submit(_fetch_one, c, w, l): c for c, w, l in INTL_SOURCES}
        for fut in as_completed(futures):
            for row in (fut.result() or []):
                mid = row.pop("_mid")
                if mid not in seen_ids:
                    seen_ids.add(mid)
                    all_rows.append(row)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df.sort_values("date", ascending=False, inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def upcoming_from_odds(odds_list, season_df, days_ahead=60):
    """
    Para torneos sin fixtures en football-data.org todavía, construye la lista
    de próximos partidos directamente desde los datos de cuotas.
    Hace fuzzy-match de nombres de equipos contra el historial de partidos
    para recuperar los IDs necesarios para el modelo.
    """
    if not odds_list or season_df.empty:
        return []

    # Mapa nombre → id desde el historial de selecciones
    name_to_id: dict = {}
    for _, row in season_df.iterrows():
        name_to_id[row["home_name"].lower()] = (row["home_name"], row["home_id"])
        name_to_id[row["away_name"].lower()] = (row["away_name"], row["away_id"])

    def fuzzy_lookup(query):
        """Devuelve (canonical_name, team_id) o (query, None) si no hay match."""
        q = query.lower().strip()
        if q in name_to_id:
            return name_to_id[q]
        qn = _norm_country(q)
        if qn in name_to_id:
            return name_to_id[qn]
        # Fuzzy sobre todas las claves (con normalización de alias de selecciones)
        best_score, best_key = 0, None
        for key in name_to_id:
            s = max(SequenceMatcher(None, q, key).ratio(),
                    SequenceMatcher(None, qn, _norm_country(key)).ratio())
            if s > best_score:
                best_score, best_key = s, key
        if best_score >= 0.68:
            return name_to_id[best_key]
        return query, None   # sin match — mostramos pero sin modelo

    now_dt    = datetime.utcnow().replace(tzinfo=None)
    cutoff_dt = now_dt + timedelta(days=days_ahead)

    upcoming = []
    seen = set()
    for om in odds_list:
        ct = om.get("commence_time", "")
        if not ct:
            continue
        # Comparación robusta usando objetos datetime (no strings con "Z")
        try:
            ct_dt = datetime.fromisoformat(ct.replace("Z", "")).replace(tzinfo=None)
        except Exception:
            continue
        if ct_dt < now_dt or ct_dt > cutoff_dt:
            continue
        home_raw = om.get("home_team") or ""
        away_raw = om.get("away_team") or ""
        if not home_raw or not away_raw:
            continue
        # Dedup por (fecha_día, local, visitante) — permite misma pareja en distintos días
        day_key = (ct_dt.date().isoformat(), home_raw.lower(), away_raw.lower())
        if day_key in seen:
            continue
        seen.add(day_key)

        h_name, h_id = fuzzy_lookup(home_raw)
        a_name, a_id = fuzzy_lookup(away_raw)

        upcoming.append({
            "id":        om.get("id", ""),
            "date":      ct if ct.endswith("Z") else ct + "Z",
            "home_id":   h_id if h_id is not None else -hash(home_raw),
            "home_name": h_name,
            "away_id":   a_id if a_id is not None else -hash(away_raw),
            "away_name": a_name,
            "matchday":  0,
            "_from_odds": True,   # bandera interna
            "_h_matched": h_id is not None,
            "_a_matched": a_id is not None,
        })

    upcoming.sort(key=lambda x: x["date"])
    return upcoming

@st.cache_data(ttl=7200, show_spinner=False)
def fetch_odds(odds_key, sport_key):
    # Intenta mercados completos; si falla (plan free no incluye btts/corners) cae a h2h+totals
    for markets in ["h2h,totals,btts,bookie_corners", "h2h,totals,btts", "h2h,totals", "h2h"]:
        data = _odds_get(odds_key, f"/sports/{sport_key}/odds/",
                         {"regions":"eu","markets":markets,"oddsFormat":"decimal"})
        if isinstance(data, list) and len(data) > 0:
            return data
    return []

# ═══════════════════════════════════════════════════════════
# CONTEXTO COMPETITIVO
# ═══════════════════════════════════════════════════════════
def is_title_decided(standings_df, remaining):
    if standings_df.empty or len(standings_df) < 2: return False
    if "group" in standings_df.columns: return False   # torneo: nunca "título decidido"
    pts1 = standings_df[standings_df["position"]==1]["points"].values
    pts2 = standings_df[standings_df["position"]==2]["points"].values
    if len(pts1)==0 or len(pts2)==0: return False
    return int(pts1[0]) > int(pts2[0]) + remaining * 3

def get_team_context(team_id, standings_df, league_cfg, matchday, title_decided=False):
    if standings_df.empty:
        return {"label":"Sin datos","emoji":"❓","icon":("info",BRAND_STEEL),"css":"ctx-mid","alert":False,"dead":False}
    row = standings_df[standings_df["team_id"]==team_id]
    if row.empty:
        return {"label":"Sin datos","emoji":"❓","icon":("info",BRAND_STEEL),"css":"ctx-mid","alert":False,"dead":False}
    row = row.iloc[0]
    pos = int(row["position"])

    # ── Torneo (Mundial / Euros) — contexto por posición en grupo ──
    if league_cfg.get("is_tournament", False):
        played = int(row["played"])
        pts    = int(row["points"])
        group  = row.get("group", "")
        group_label = f"Grupo {group.split('_')[-1]}" if group else "Grupo"
        if pos == 1:
            return {"label":f"Líder {group_label}","emoji":"🥇","icon":("trophy","#c9970f"),"css":"ctx-champ-won","alert":True,"dead":False}
        elif pos == 2:
            return {"label":f"Clasifica {group_label}","emoji":"✅","icon":("check-circle",BRAND_GREEN),"css":"ctx-champion","alert":True,"dead":False}
        elif pos == 3:
            # Tercer puesto — puede clasificar como mejor 3º
            return {"label":"Mejor 3º (borde)","emoji":"⚠️","icon":("alert-triangle",BRAND_AMBER),"css":"ctx-nearrel","alert":True,"dead":False}
        else:
            return {"label":"En eliminación","emoji":"🔴","icon":("x-circle","#dc2626"),"css":"ctx-relegation","alert":True,"dead":False}

    pos       = int(row["position"])
    pts       = int(row["points"])
    played    = int(row["played"])
    total_g   = league_cfg["games"]
    remaining = max(0, total_g - played)
    cl_spots  = league_cfg["cl"]
    euro_spots= league_cfg["euro"]
    rel_spots = league_cfg["rel"]
    total_t   = league_cfg["teams"]
    safe_pos  = total_t - rel_spots
    late      = matchday >= (total_g - LATE_SEASON + 1)

    def pts_at(p):
        r = standings_df[standings_df["position"]==p]
        return int(r["points"].iloc[0]) if not r.empty else 0

    pts_rel   = pts_at(safe_pos+1)
    pts_cl    = pts_at(cl_spots)

    if pos==1 and title_decided:
        return {"label":"Campeón","emoji":"🥇","icon":("trophy","#c9970f"),"css":"ctx-champ-won","alert":False,"dead":False}
    if pos<=2 and not title_decided:
        return {"label":"Pelea título","emoji":"🏆","icon":("trophy",BRAND_GREEN),"css":"ctx-title","alert":True,"dead":False}
    if pos<=cl_spots:
        return {"label":"Zona Champions","emoji":"⭐","icon":("star",BRAND_GREEN),"css":"ctx-champion","alert":True,"dead":False}
    if pos==cl_spots+1 and pts>=pts_cl-remaining*3:
        return {"label":"Persigue Champions","emoji":"⭐","icon":("star",BRAND_GREEN),"css":"ctx-champion","alert":True,"dead":False}
    if pos<=euro_spots:
        return {"label":"Zona Europa","emoji":"🌍","icon":("globe",BRAND_BLUE),"css":"ctx-europa","alert":True,"dead":False}
    if pos>safe_pos:
        return {"label":"Zona descenso","emoji":"🔴","icon":("x-circle","#dc2626"),"css":"ctx-relegation","alert":True,"dead":False}
    if pts-pts_rel<=3:
        return {"label":"Pelea descenso","emoji":"🟠","icon":("circle-dot",BRAND_AMBER),"css":"ctx-nearrel","alert":True,"dead":False}
    if late and pts>pts_rel+remaining*3 and pos>euro_spots:
        return {"label":"Sin motivación","emoji":"😴","icon":("moon",BRAND_STEEL),"css":"ctx-dead","alert":True,"dead":True}
    return {"label":"Zona media","emoji":"➖","icon":("minus-circle",BRAND_STEEL),"css":"ctx-mid","alert":False,"dead":False}

def match_alerts(home_ctx, away_ctx, matchday, league_cfg, home_name="Local", away_name="Visitante"):
    alerts = []

    # ── Torneo: alertas de avance/eliminación ──────────────────
    if league_cfg.get("is_tournament", False):
        rel_h = home_ctx["css"] == "ctx-relegation"
        rel_a = away_ctx["css"] == "ctx-relegation"
        lim_h = home_ctx["css"] == "ctx-nearrel"
        lim_a = away_ctx["css"] == "ctx-nearrel"
        if rel_h and rel_a:
            alerts.append("🔴 Partido de eliminación directa — ambos equipos se juegan seguir en el torneo.")
        elif rel_h:
            alerts.append(f"🔴 {home_name} está en zona de eliminación — la motivación local es máxima.")
        elif rel_a:
            alerts.append(f"🔴 {away_name} está en zona de eliminación — la motivación visitante es máxima.")
        if lim_h or lim_a:
            alerts.append("⚠️ Equipo(s) en borde de clasificación — resultado con altísimo impacto en el grupo.")
        if matchday > league_cfg["games"]:
            alerts.append("⚡ Fase eliminatoria — el modelo Poisson es válido pero no hay historial de partidos a partido único.")
        return alerts

    remaining = max(0, league_cfg["games"] - matchday)
    if remaining <= 3:
        alerts.append(f"⚠️ Jornada {matchday}/{league_cfg['games']} — el modelo NO considera motivaciones ni rotaciones en estas fechas.")
    if home_ctx["dead"] and away_ctx["dead"]:
        alerts.append("😴 Ambos equipos sin motivación real — resultado muy incierto.")
    elif home_ctx["dead"]:
        alerts.append("😴 Local sin motivación extra — posibles rotaciones.")
    elif away_ctx["dead"]:
        alerts.append("😴 Visitante sin motivación extra — posibles rotaciones.")
    if home_ctx["css"]=="ctx-relegation" and away_ctx["dead"]:
        alerts.append("🔴 Descenso vs sin motivación — altísima varianza.")
    elif away_ctx["css"]=="ctx-relegation" and home_ctx["dead"]:
        alerts.append("🔴 Sin motivación vs descenso — altísima varianza.")
    return alerts

# ═══════════════════════════════════════════════════════════
# MODELO POISSON
# ═══════════════════════════════════════════════════════════
@st.cache_data(ttl=3600, show_spinner=False)
def build_ratings(df, decay_rate=None, intl_mode=False):
    """
    Construye ratings de ataque/defensa con shrinkage bayesiano.

    decay_rate  : tasa de decaimiento exponencial. Si None usa DECAY_RATE (ligas)
                  o INTL_DECAY (selecciones).
    intl_mode   : si True, usa comp_weight por partido (columna del DataFrame)
                  y baja el umbral mínimo de partidos a 2.
    """
    if decay_rate is None:
        decay_rate = INTL_DECAY if intl_mode else DECAY_RATE

    min_games = 2 if intl_mode else 3
    min_rows  = 5 if intl_mode else 10
    required = {"home_id","away_id","home_goals","away_goals","date"}
    if df.empty or len(df) < min_rows or not required.issubset(df.columns):
        return {}, 1.35, 1.10

    df = df.copy()
    df["date_parsed"] = pd.to_datetime(df["date"], utc=True)
    now = pd.Timestamp.now(tz="UTC")
    df["days_ago"] = (now - df["date_parsed"]).dt.days.clip(lower=0)
    df["time_w"]   = np.exp(-decay_rate * df["days_ago"])

    # Peso final = decaimiento temporal × peso competitivo
    if intl_mode and "comp_weight" in df.columns:
        df["w"] = df["time_w"] * df["comp_weight"].fillna(1.0)
    else:
        df["w"] = df["time_w"]

    avg_h = float(np.average(df["home_goals"].values, weights=df["w"].values))
    avg_a = float(np.average(df["away_goals"].values, weights=df["w"].values))
    if avg_h == 0 or avg_a == 0:
        return {}, 1.35, 1.10

    mean_w = df["w"].mean()
    def wavg(vals, wts, fb=1.0):
        s = wts.sum()
        return float(np.average(vals, weights=wts)) if (len(vals) >= 1 and s > 0) else fb
    def shrink(raw, n):
        return (n * raw + SHRINKAGE_K * 1.0) / (n + SHRINKAGE_K)

    ratings = {}
    for tid in set(df["home_id"]) | set(df["away_id"]):
        hm = df[df["home_id"] == tid]
        am = df[df["away_id"] == tid]
        nh, na = len(hm), len(am)
        if nh + na < min_games:
            continue
        nh_eff = hm["w"].sum() / mean_w if nh >= 1 else 0.0
        na_eff = am["w"].sum() / mean_w if na >= 1 else 0.0
        att_h = shrink(wavg(hm["home_goals"].values, hm["w"].values) / avg_h if nh >= 2 else 1.0, nh_eff)
        att_a = shrink(wavg(am["away_goals"].values, am["w"].values) / avg_a if na >= 2 else 1.0, na_eff)
        def_h = shrink(wavg(hm["away_goals"].values, hm["w"].values) / avg_a if nh >= 2 else 1.0, nh_eff)
        def_a = shrink(wavg(am["home_goals"].values, am["w"].values) / avg_h if na >= 2 else 1.0, na_eff)
        gs_avg = (hm["home_goals"].sum() + am["away_goals"].sum()) / (nh + na)
        gc_avg = (hm["away_goals"].sum() + am["home_goals"].sum()) / (nh + na)

        # Meta: fuentes de datos usadas (para mostrar en análisis)
        src_labels = []
        if intl_mode and "comp_label" in df.columns:
            comps_used = pd.concat([hm, am])["comp_label"].dropna().unique().tolist()
            src_labels = comps_used

        ratings[tid] = {
            "att_h":   round(att_h, 3),   "att_a":   round(att_a, 3),
            "def_h":   round(def_h, 3),   "def_a":   round(def_a, 3),
            "gs_avg":  round(gs_avg, 2),  "gc_avg":  round(gc_avg, 2),
            "n":       nh + na,            "n_eff":   round(nh_eff + na_eff, 1),
            "src_labels": src_labels,
        }
    return ratings, avg_h, avg_a

def build_stat_ratings(df, home_col, away_col, decay_rate=0.008, min_games=4):
    """Ratings genéricos de ataque/defensa para corners, tiros o tiros al arco."""
    required = {"home_id","away_id","date", home_col, away_col}
    if df.empty or not required.issubset(df.columns):
        return {}, 5.0, 4.5
    df = df.dropna(subset=[home_col, away_col, "home_id", "away_id"]).copy()
    if len(df) < 10:
        avg_h = float(df[home_col].mean()) if len(df) > 0 else 5.0
        avg_a = float(df[away_col].mean()) if len(df) > 0 else 4.5
        return {}, avg_h, avg_a

    df["date_parsed"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date_parsed"])
    now = pd.Timestamp.now(tz="UTC")
    df["days_ago"] = (now - df["date_parsed"]).dt.days.clip(lower=0)
    df["w"] = np.exp(-decay_rate * df["days_ago"])

    avg_h = float(np.average(df[home_col].values, weights=df["w"].values))
    avg_a = float(np.average(df[away_col].values, weights=df["w"].values))
    if avg_h == 0 or avg_a == 0:
        return {}, 5.0, 4.5

    K = 6
    ratings = {}
    for tid in set(df["home_id"]) | set(df["away_id"]):
        hm = df[df["home_id"] == tid]
        am = df[df["away_id"] == tid]
        n = len(hm) + len(am)
        if n < min_games:
            continue
        def wavg(vals, wts, fb=1.0):
            return float(np.average(vals, weights=wts)) if (len(vals) > 0 and wts.sum() > 0) else fb
        n_eff = min(n, 40)
        raw_att_h = wavg((hm[home_col] / avg_h).values, hm["w"].values) if len(hm) >= 2 else 1.0
        raw_att_a = wavg((am[away_col] / avg_a).values, am["w"].values) if len(am) >= 2 else 1.0
        raw_def_h = wavg((hm[away_col] / avg_a).values, hm["w"].values) if len(hm) >= 2 else 1.0
        raw_def_a = wavg((am[home_col] / avg_h).values, am["w"].values) if len(am) >= 2 else 1.0
        ratings[tid] = {
            "att_h": (n_eff * raw_att_h + K) / (n_eff + K),
            "att_a": (n_eff * raw_att_a + K) / (n_eff + K),
            "def_h": (n_eff * raw_def_h + K) / (n_eff + K),
            "def_a": (n_eff * raw_def_a + K) / (n_eff + K),
            "n": n,
        }
    return ratings, avg_h, avg_a

def stat_ou_probs(home_id, away_id, ratings, avg_h, avg_a, lines, clip=(0.5, 25.0)):
    """Calcula probabilidades Over/Under para líneas dadas (corners, tiros, etc.)."""
    if home_id not in ratings or away_id not in ratings:
        return None
    hr, ar = ratings[home_id], ratings[away_id]
    lam_h = float(np.clip(hr["att_h"] * ar["def_a"] * avg_h, clip[0], clip[1]))
    lam_a = float(np.clip(ar["att_a"] * hr["def_h"] * avg_a, clip[0], clip[1]))
    lam   = lam_h + lam_a
    max_k = max(int(lam * 4) + 5, 40)
    result = {"lam_h": round(lam_h, 1), "lam_a": round(lam_a, 1), "lam_total": round(lam, 1)}
    for line in lines:
        over_p = float(sum(poisson.pmf(k, lam) for k in range(int(line) + 1, max_k)))
        key = str(line).replace(".", "_")
        result[f"o{key}"] = round(over_p, 4)
        result[f"u{key}"] = round(1 - over_p, 4)
    return result

DC_RHO = -0.13  # Dixon-Coles: corrige sobreestimación Poisson en {0-0,1-0,0-1,1-1}

def _dc_tau(x, y, lam_h, lam_a, rho):
    """Factor de corrección Dixon-Coles para marcadores bajos."""
    if   x == 0 and y == 0: return 1 - lam_h * lam_a * rho
    elif x == 0 and y == 1: return 1 + lam_h * rho
    elif x == 1 and y == 0: return 1 + lam_a * rho
    elif x == 1 and y == 1: return 1 - rho
    else:                   return 1.0

def h2h_blend(home_id, away_id, lam_h, lam_a, hist_df, n=8, decay=0.012):
    """Blend Poisson lambdas with weighted H2H goal rates. Returns (lam_h, lam_a, n_games)."""
    if hist_df is None or hist_df.empty:
        return lam_h, lam_a, 0
    needed = {"home_id","away_id","home_goals","away_goals","date"}
    if not needed.issubset(hist_df.columns):
        return lam_h, lam_a, 0
    mask = (
        ((hist_df["home_id"]==home_id) & (hist_df["away_id"]==away_id)) |
        ((hist_df["home_id"]==away_id) & (hist_df["away_id"]==home_id))
    )
    h2h = hist_df[mask].sort_values("date", ascending=False).head(n)
    if len(h2h) < 2:
        return lam_h, lam_a, len(h2h)
    now = pd.Timestamp.utcnow()
    wsum = wlh = wla = 0.0
    for _, row in h2h.iterrows():
        try:
            days = (now - pd.Timestamp(row["date"])).days
        except Exception:
            days = 365
        w = np.exp(-decay * max(0, days))
        if row["home_id"] == home_id:
            wlh += w * row["home_goals"]
            wla += w * row["away_goals"]
        else:
            wlh += w * row["away_goals"]
            wla += w * row["home_goals"]
        wsum += w
    if wsum < 1e-9:
        return lam_h, lam_a, 0
    h2h_lh = wlh / wsum
    h2h_la = wla / wsum
    # peso H2H: 5% por partido, máximo 30% con 6+ partidos
    weight = min(0.30, len(h2h) * 0.05)
    blended_h = (1 - weight) * lam_h + weight * h2h_lh
    blended_a = (1 - weight) * lam_a + weight * h2h_la
    return blended_h, blended_a, len(h2h)

def match_probs(home_id, away_id, ratings, avg_h, avg_a, hist_df=None):
    if home_id not in ratings or away_id not in ratings: return None
    hr,ar = ratings[home_id], ratings[away_id]
    lam_h=float(np.clip(hr["att_h"]*ar["def_a"]*avg_h,0.40,4.5))
    lam_a=float(np.clip(ar["att_a"]*hr["def_h"]*avg_a,0.40,4.5))
    lam_h, lam_a, n_h2h = h2h_blend(home_id, away_id, lam_h, lam_a, hist_df)
    lam_h=float(np.clip(lam_h,0.40,4.5))
    lam_a=float(np.clip(lam_a,0.40,4.5))
    G=8
    M=np.outer([poisson.pmf(i,lam_h) for i in range(G)],[poisson.pmf(i,lam_a) for i in range(G)])
    # Corrección Dixon-Coles: ajusta probabilidades de marcadores 0-0, 1-0, 0-1, 1-1
    for i in range(2):
        for j in range(2):
            M[i][j] *= _dc_tau(i, j, lam_h, lam_a, DC_RHO)
    M /= M.sum()  # renormalizar tras la corrección
    hw=float(np.sum(np.tril(M,-1))); dr=float(np.sum(np.diag(M))); aw=float(np.sum(np.triu(M,1)))
    o15=float(sum(M[i][j] for i in range(G) for j in range(G) if i+j>1))
    o25=float(sum(M[i][j] for i in range(G) for j in range(G) if i+j>2))
    o35=float(sum(M[i][j] for i in range(G) for j in range(G) if i+j>3))
    btts=float((1-poisson.pmf(0,lam_h))*(1-poisson.pmf(0,lam_a)))
    f=lambda p: round(1/p,2) if p>0.01 else 99.0
    return {"lam_h":round(lam_h,2),"lam_a":round(lam_a,2),
            "home_win":round(hw,4),"draw":round(dr,4),"away_win":round(aw,4),
            "over15":round(o15,4),"under15":round(1-o15,4),
            "over25":round(o25,4),"under25":round(1-o25,4),
            "over35":round(o35,4),"under35":round(1-o35,4),
            "btts":round(btts,4),"no_btts":round(1-btts,4),
            "fair_1":f(hw),"fair_x":f(dr),"fair_2":f(aw),
            "fair_o15":f(o15),"fair_u15":f(1-o15),
            "fair_o25":f(o25),"fair_u25":f(1-o25),
            "fair_o35":f(o35),"fair_u35":f(1-o35),
            "fair_btts":f(btts),"fair_no_btts":f(1-btts),
            "n_h2h":n_h2h}

def team_form(df, team_id, n=6):
    if df.empty or not {"home_id","date","home_goals","away_goals"}.issubset(df.columns):
        return []
    hm=df[df["home_id"]==team_id][["date","home_goals","away_goals"]].rename(columns={"home_goals":"gf","away_goals":"gc"}); hm["v"]="H"
    am=df[df["away_id"]==team_id][["date","home_goals","away_goals"]].rename(columns={"away_goals":"gf","home_goals":"gc"}); am["v"]="A"
    out=[]
    for _,r in pd.concat([hm,am]).sort_values("date",ascending=False).head(n).iterrows():
        if r.gf>r.gc: out.append(("W","fb-w",r.gf,r.gc,r.v))
        elif r.gf==r.gc: out.append(("D","fb-d",r.gf,r.gc,r.v))
        else: out.append(("L","fb-l",r.gf,r.gc,r.v))
    return out

# ═══════════════════════════════════════════════════════════
# VALUE BET ENGINE
# ═══════════════════════════════════════════════════════════
# Selecciones nacionales que distintas fuentes (football-data.org vs. casas
# de apuestas) nombran de forma diferente — normalizamos a una forma canónica
# antes de comparar para no duplicar el mismo partido en la lista.
COUNTRY_ALIASES = {
    "czech republic": "czechia", "czechia": "czechia",
    "south korea": "korea republic", "korea republic": "korea republic", "korea": "korea republic",
    "usa": "united states", "united states": "united states", "us soccer": "united states",
    "ivory coast": "cote d'ivoire", "côte d'ivoire": "cote d'ivoire", "cote d'ivoire": "cote d'ivoire",
    "bosnia and herzegovina": "bosnia-herzegovina", "bosnia-herzegovina": "bosnia-herzegovina", "bosnia": "bosnia-herzegovina",
    "north macedonia": "macedonia", "macedonia": "macedonia",
    "iran": "ir iran", "ir iran": "ir iran",
    "cape verde": "cabo verde", "cabo verde": "cabo verde",
    "dr congo": "congo dr", "congo dr": "congo dr", "democratic republic of the congo": "congo dr",
    "united kingdom": "great britain", "great britain": "great britain",
    "england": "england", "republic of ireland": "ireland", "ireland": "ireland",
}

def _norm_country(name):
    n = str(name or "").lower().strip()
    return COUNTRY_ALIASES.get(n, n)

def _sim(a, b):
    # Guard: convertir a string si no lo son (None, int, etc.)
    a = str(a) if a is not None else ""
    b = str(b) if b is not None else ""
    a, b = _norm_country(a), _norm_country(b)
    for s in [" fc"," cf"," afc"," sc"," united"]:
        a = a.lower().replace(s, "")
        b = b.lower().replace(s, "")
    return SequenceMatcher(None, a.strip(), b.strip()).ratio()

def find_odds_match(fd_home, fd_away, fd_date_str, odds_list):
    try:
        fd_date = datetime.fromisoformat(fd_date_str.replace("Z", "+00:00")).date()
    except Exception:
        return None
    best, bs = None, 0
    for om in odds_list:
        # Saltar entradas sin nombre de equipo (datos incompletos de la API)
        if not om.get("home_team") or not om.get("away_team"):
            continue
        try:
            om_date = datetime.fromisoformat(om["commence_time"].replace("Z", "+00:00")).date()
        except Exception:
            continue
        if abs((om_date - fd_date).days) > 1:
            continue
        try:
            score = _sim(fd_home, om["home_team"]) + _sim(fd_away, om["away_team"])
        except Exception:
            continue
        if score > bs and score > 1.25:
            bs, best = score, om
    return best

def best_odds_for(om):
    keys = ["h2h_1","h2h_x","h2h_2","o15","u15","o25","u25","o35","u35",
            "btts_yes","btts_no",
            "c85","c95","c105","c115","uc85","uc95","uc105","uc115"]
    best   = {k: 0  for k in keys}
    best_bk = {k: "" for k in keys}  # bookmaker que ofrece la mejor cuota
    if not om: return best, best_bk
    ht,at=om.get("home_team",""),om.get("away_team","")
    for bk in om.get("bookmakers",[]):
        bk_title = bk.get("title","")
        for mkt in bk.get("markets",[]):
            def _upd(key, price):
                if price > best[key]:
                    best[key] = price
                    best_bk[key] = bk_title
            if mkt["key"]=="h2h":
                for oc in mkt.get("outcomes",[]):
                    p,n=float(oc.get("price",0)),oc.get("name","")
                    if   _sim(n,ht)>0.7: _upd("h2h_1",p)
                    elif _sim(n,at)>0.7: _upd("h2h_2",p)
                    elif "draw" in n.lower(): _upd("h2h_x",p)
            elif mkt["key"]=="totals":
                for oc in mkt.get("outcomes",[]):
                    pt,pr=float(oc.get("point",0)),float(oc.get("price",0))
                    nm=oc.get("name","").lower()
                    if   abs(pt-1.5)<0.01:
                        _upd("o15",pr) if nm=="over" else _upd("u15",pr)
                    elif abs(pt-2.5)<0.01:
                        _upd("o25",pr) if nm=="over" else _upd("u25",pr)
                    elif abs(pt-3.5)<0.01:
                        _upd("o35",pr) if nm=="over" else _upd("u35",pr)
            elif mkt["key"] in ("btts","both_teams_to_score"):
                for oc in mkt.get("outcomes",[]):
                    p,n=float(oc.get("price",0)),oc.get("name","").lower()
                    if "yes" in n: _upd("btts_yes",p)
                    elif "no" in n: _upd("btts_no",p)
            elif mkt["key"] in ("bookie_corners","corners","total_corners"):
                for oc in mkt.get("outcomes",[]):
                    pt = float(oc.get("point", 0))
                    pr = float(oc.get("price", 0))
                    nm = oc.get("name","").lower()
                    line_map = {8.5:("c85","uc85"), 9.5:("c95","uc95"),
                                10.5:("c105","uc105"), 11.5:("c115","uc115")}
                    if pt in line_map:
                        ok, uk = line_map[pt]
                        if nm == "over":  _upd(ok, pr)
                        elif nm == "under": _upd(uk, pr)
    return best, best_bk

def kelly_criterion(model_p, bk_odds, fraction=0.25, cap=2.0):
    """Stake sugerido (% del bankroll): Kelly fraccionado y con tope, porque las probabilidades son estimaciones."""
    b = bk_odds - 1
    q = 1 - model_p
    k = (model_p * b - q) / b
    return round(min(max(0.0, k) * fraction * 100, cap), 1)

# Probabilidad mostrada = mezcla de modelo y consenso de casas. Backtest Premier 2022-26 (1.644 partidos,
# predicciones fuera de muestra): el modelo puro sobreestimaba aciertos (44% vs 36% real) y rendía ROI -1,5%;
# con 25% modelo / 75% mercado los números quedan calibrados y el ROI ~ 0 (sin ventaja demostrada).
BLEND_W = 0.25
SIGNAL_MODERATE_PP = 12   # el modelo difiere del mercado entre 12 y 24 pp: señal moderada
SIGNAL_ALERT_PP    = 24   # >= 24 pp: discrepancia alta (históricamente rinde peor: suele ser error del modelo)

def signal_info(diff_pp):
    """Señal según cuánto discrepa el modelo puro del consenso de casas (pp). Mismas claves de color que antes."""
    if diff_pp >= SIGNAL_ALERT_PP:
        return "Discrepancia alta", "low",    "🟠", "ev-low",    "conf-low"
    if diff_pp >= SIGNAL_MODERATE_PP:
        return "Señal moderada",    "high",   "🟢", "ev-high",   "conf-high"
    return "Marginal",              "medium", "🟡", "ev-medium", "conf-medium"

def _devig(prices):
    inv = [1.0 / p for p in prices]
    t = sum(inv)
    return [x / t for x in inv]

def market_consensus(om):
    """Consenso de casas: probabilidades sin margen promediadas. Devuelve {clave: (prob, n_casas)}."""
    if not om:
        return {}
    ht, at = om.get("home_team", ""), om.get("away_team", "")
    acc = {}
    def push(keys, prices):
        if len(prices) == len(keys) and all(p and p > 1.0 for p in prices):
            for k, pr in zip(keys, _devig(prices)):
                acc.setdefault(k, []).append(pr)
    line_map = {1.5: ("o15", "u15"), 2.5: ("o25", "u25"), 3.5: ("o35", "u35"),
                8.5: ("c85", "uc85"), 9.5: ("c95", "uc95"), 10.5: ("c105", "uc105"), 11.5: ("c115", "uc115")}
    for bk in om.get("bookmakers", []):
        for mkt in bk.get("markets", []):
            key = mkt.get("key")
            if key == "h2h":
                d = {}
                for oc in mkt.get("outcomes", []):
                    pr, n = float(oc.get("price", 0)), oc.get("name", "")
                    if _sim(n, ht) > 0.7:      d["h2h_1"] = pr
                    elif _sim(n, at) > 0.7:    d["h2h_2"] = pr
                    elif "draw" in n.lower():  d["h2h_x"] = pr
                push(["h2h_1", "h2h_x", "h2h_2"], [d.get("h2h_1"), d.get("h2h_x"), d.get("h2h_2")]) if len(d) == 3 else None
            elif key in ("totals", "bookie_corners", "corners", "total_corners"):
                lines = {}
                for oc in mkt.get("outcomes", []):
                    pt, pr, nm = float(oc.get("point", 0)), float(oc.get("price", 0)), oc.get("name", "").lower()
                    if pt in line_map and nm in ("over", "under"):
                        lines.setdefault(pt, {})[nm] = pr
                for pt, sides in lines.items():
                    if len(sides) == 2:
                        ok, uk = line_map[pt]
                        push([ok, uk], [sides["over"], sides["under"]])
            elif key in ("btts", "both_teams_to_score"):
                d = {}
                for oc in mkt.get("outcomes", []):
                    nm, pr = oc.get("name", "").lower(), float(oc.get("price", 0))
                    if "yes" in nm: d["btts_yes"] = pr
                    elif "no" in nm: d["btts_no"] = pr
                if len(d) == 2:
                    push(["btts_yes", "btts_no"], [d["btts_yes"], d["btts_no"]])
    return {k: (sum(v) / len(v), len(v)) for k, v in acc.items()}

# SVG equivalents of conf_icon, for HTML-rendered contexts (cards). Native
# Streamlit widgets (st.expander, st.success) keep the emoji — they can't
# render inline SVG, only unicode text.
CONF_ICON_SVG = {
    "high":   icon("circle-dot", 13, BRAND_GREEN),
    "medium": icon("circle-dot", 13, BRAND_STEEL),
    "low":    icon("circle-dot", 13, BRAND_AMBER),
}

_ALERT_EMOJI_ICON = {
    "🔴": ("x-circle", "#dc2626"),
    "⚠️": ("alert-triangle", BRAND_AMBER),
    "⚡": ("sparkle", BRAND_STEEL),
    "😴": ("moon", BRAND_STEEL),
}
def _alert_html_icon(text):
    """Swap a leading alert emoji for its SVG icon; used only in HTML-rendered card contexts."""
    for emo, (iname, color) in _ALERT_EMOJI_ICON.items():
        if text.startswith(emo):
            return icon(iname, 13, color) + " " + text[len(emo):].lstrip()
    return text

def detect_value_bets(probs, bk, home_name, away_name, ev_threshold, corner_probs=None, bk_names=None, cons=None):
    if not probs: return []
    bk_names = bk_names or {}
    mkt_to_key = {
        "1 Local":"h2h_1","X Empate":"h2h_x","2 Visitante":"h2h_2",
        "Over 1.5":"o15","Under 1.5":"u15","Over 2.5":"o25","Under 2.5":"u25",
        "Over 3.5":"o35","Under 3.5":"u35","BTTS Sí":"btts_yes","BTTS No":"btts_no",
        "Córners +8.5":"c85","Córners -8.5":"uc85","Córners +9.5":"c95","Córners -9.5":"uc95",
        "Córners +10.5":"c105","Córners -10.5":"uc105","Córners +11.5":"c115","Córners -11.5":"uc115",
    }
    checks=[
        ("1 Local",       probs["home_win"],  bk["h2h_1"]),
        ("X Empate",      probs["draw"],       bk["h2h_x"]),
        ("2 Visitante",   probs["away_win"],   bk["h2h_2"]),
        ("Over 1.5",      probs["over15"],     bk["o15"]),
        ("Under 1.5",     probs["under15"],    bk["u15"]),
        ("Over 2.5",      probs["over25"],     bk["o25"]),
        ("Under 2.5",     probs["under25"],    bk["u25"]),
        ("Over 3.5",      probs["over35"],     bk["o35"]),
        ("Under 3.5",     probs["under35"],    bk["u35"]),
        ("BTTS Sí",       probs["btts"],       bk["btts_yes"]),
        ("BTTS No",       probs["no_btts"],    bk["btts_no"]),
    ]
    if corner_probs:
        checks += [
            ("Córners +8.5",  corner_probs.get("o8_5", 0),  bk["c85"]),
            ("Córners -8.5",  corner_probs.get("u8_5", 0),  bk["uc85"]),
            ("Córners +9.5",  corner_probs.get("o9_5", 0),  bk["c95"]),
            ("Córners -9.5",  corner_probs.get("u9_5", 0),  bk["uc95"]),
            ("Córners +10.5", corner_probs.get("o10_5", 0), bk["c105"]),
            ("Córners -10.5", corner_probs.get("u10_5", 0), bk["uc105"]),
            ("Córners +11.5", corner_probs.get("o11_5", 0), bk["c115"]),
            ("Córners -11.5", corner_probs.get("u11_5", 0), bk["uc115"]),
        ]
    found=[]
    cons = cons or {}
    for label,model_p,bk_odd in checks:
        key = mkt_to_key.get(label, "")
        mk = cons.get(key)
        if not mk: continue                       # sin consenso de casas no hay forma de validar el pick
        p_mkt, n_books = mk
        if bk_odd<MIN_ODDS or bk_odd>MAX_ODDS: continue
        p_adj = BLEND_W*model_p + (1-BLEND_W)*p_mkt
        ev=p_adj*bk_odd-1
        if ev<ev_threshold: continue
        implied=1/bk_odd; edge=p_adj-implied
        if edge>MAX_EDGE: continue
        diff_pp = abs(model_p-p_mkt)*100
        cl,ck,ci,ev_css,conf_css=signal_info(diff_pp)
        bk_source = bk_names.get(key, "")
        found.append({"label":label,"model_p":round(p_adj,4),"p_raw":round(model_p,4),"p_mkt":round(p_mkt,4),
                      "n_books":n_books,"diff_pp":round(diff_pp,1),
                      "implied":round(implied,4),
                      "edge":round(edge,4),"bk_odds":bk_odd,"ev":round(ev,4),
                      "conf_label":cl,"conf_key":ck,"conf_icon":ci,
                      "ev_css":ev_css,"conf_css":conf_css,
                      "kelly":(0.0 if ck=="low" else kelly_criterion(p_adj, bk_odd)),
                      "home":home_name,"away":away_name,
                      "bookmaker": bk_source})
    return found

def suggest_top_market(probs, bk):
    """
    Cuando el modelo no detecta ningún 'value bet' (EV insuficiente), igual
    queremos mostrarle al usuario cuál es el mercado que el modelo considera
    más probable —siempre que la casa de apuestas ofrezca cuota para él—
    para que cada partido tenga al menos una sugerencia de referencia.
    Esto NO es un value bet (no implica edge positivo): se etiqueta aparte.
    """
    if not probs:
        return None
    candidates = [
        ("1 Local",     probs["home_win"], bk.get("h2h_1", 0), probs.get("fair_1")),
        ("X Empate",    probs["draw"],     bk.get("h2h_x", 0), probs.get("fair_x")),
        ("2 Visitante", probs["away_win"], bk.get("h2h_2", 0), probs.get("fair_2")),
        ("Over 2.5",    probs["over25"],   bk.get("o25", 0),   probs.get("fair_o25")),
        ("Under 2.5",   probs["under25"],  bk.get("u25", 0),   probs.get("fair_u25")),
    ]
    candidates = [c for c in candidates if c[2] and c[2] > 0]
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[1], reverse=True)
    label, model_p, odd, fair = candidates[0]
    implied = 1 / odd if odd else 0
    return {
        "label": label, "model_p": round(model_p, 4), "bk_odds": odd,
        "fair": fair, "implied": round(implied, 4),
        "edge": round(model_p - implied, 4),
    }

# ═══════════════════════════════════════════════════════════
# TRACKER — PERSISTENCIA Y ESTADÍSTICAS
# ═══════════════════════════════════════════════════════════
def load_history():
    try:
        res = get_supabase().table("picks").select("*").order("created_at", desc=False).execute()
        return res.data or []
    except Exception:
        return []

def add_pick_to_history(home, away, league, market, odds, model_p, ev, stake, date_match, closing_odds=None):
    co = round(float(closing_odds), 2) if closing_odds and float(closing_odds) > 1.0 else None
    clv = round((float(odds) / co - 1) * 100, 1) if co else None
    pick = {
        "id":           str(uuid.uuid4())[:8],
        "created_at":   datetime.utcnow().isoformat(),
        "date_match":   date_match,
        "home": home,   "away": away,
        "league": league, "market": market,
        "odds":         round(float(odds), 2),
        "closing_odds": co,
        "clv":          clv,
        "model_p":      round(float(model_p)*100, 1),
        "ev":           round(float(ev)*100, 1),
        "stake":        round(float(stake), 2) if stake else 0.0,
        "result":       "pending",
        "resolved_at":  None, "pnl": None,
    }
    get_supabase().table("picks").insert(pick).execute()
    return pick["id"]

def resolve_pick(pick_id, result, stake=None, closing_odds=None):
    history = load_history()
    p = next((x for x in history if x["id"] == pick_id), None)
    if not p:
        return
    stake_val = round(float(stake), 2) if stake is not None else p["stake"]
    pnl = round(stake_val * (p["odds"] - 1), 2) if result == "hit" else -stake_val
    update = {
        "result":      result,
        "resolved_at": datetime.utcnow().isoformat(),
        "stake":       stake_val,
        "pnl":         pnl,
    }
    if closing_odds and float(closing_odds) > 1.0:
        co = round(float(closing_odds), 2)
        update["closing_odds"] = co
        update["clv"] = round((p["odds"] / co - 1) * 100, 1)
    get_supabase().table("picks").update(update).eq("id", pick_id).execute()

def delete_pick(pick_id):
    get_supabase().table("picks").delete().eq("id", pick_id).execute()

def get_streak(history):
    resolved = sorted(
        [p for p in history if p["result"] in ("hit","miss")],
        key=lambda x: x.get("resolved_at") or "", reverse=True
    )
    if not resolved: return 0, None
    kind = resolved[0]["result"]
    count = sum(1 for p in resolved if p["result"] == kind)
    # Only consecutive from latest
    streak = 0
    for p in resolved:
        if p["result"] == kind: streak += 1
        else: break
    return streak, kind

def get_stats(history):
    resolved = [p for p in history if p["result"] in ("hit","miss")]
    if not resolved:
        return {"total":0,"hits":0,"misses":0,"win_rate":0.0,"roi":0.0,"pnl":0.0,"staked":0.0}
    hits    = sum(1 for p in resolved if p["result"]=="hit")
    pnl     = sum(p.get("pnl") or 0 for p in resolved)
    staked  = sum(p.get("stake") or 0 for p in resolved)
    clv_picks = [p["clv"] for p in resolved if p.get("clv") is not None]
    avg_clv = round(sum(clv_picks) / len(clv_picks), 1) if clv_picks else None
    return {
        "total":    len(resolved),
        "hits":     hits,
        "misses":   len(resolved)-hits,
        "win_rate": round(hits/len(resolved)*100, 1),
        "roi":      round(pnl/staked*100, 1) if staked > 0 else 0.0,
        "pnl":      round(pnl, 2),
        "staked":   round(staked, 2),
        "avg_clv":  avg_clv,
        "n_clv":    len(clv_picks),
    }

def streak_html(streak_count, streak_type):
    if streak_count == 0 or streak_type is None:
        return (
            '<div style="background:var(--surface-2);border:1px solid var(--border);border-radius:12px;padding:18px;text-align:center">'
            '<div style="font-size:.65rem;letter-spacing:1px;color:#94a3b8;font-family:\'IBM Plex Mono\',monospace;margin-bottom:6px">RACHA ACTIVA</div>'
            '<div style="font-size:1.8rem;color:#94a3b8">—</div>'
            '<div style="font-size:.72rem;color:#94a3b8;margin-top:4px">Sin historial resuelto</div>'
            '</div>'
        )
    is_hit  = streak_type == "hit"
    _glyph  = icon("flame", 18, BRAND_GREEN if is_hit else "#ef4444")
    label   = "HITS CONSECUTIVOS" if is_hit else "MISSES CONSECUTIVOS"
    color   = BRAND_GREEN if is_hit else "#ef4444"
    bg      = "rgba(0,168,107,0.07)" if is_hit else "rgba(239,68,68,0.07)"
    border  = "rgba(0,168,107,0.25)" if is_hit else "rgba(239,68,68,0.25)"
    icons   = "".join(f'<span style="opacity:{max(0.25,1-i*0.14)}">{_glyph}</span>' for i in range(min(streak_count, 6)))
    return (
        f'<div style="background:{bg};border:1px solid {border};border-radius:12px;padding:18px;text-align:center">'
        f'<div style="font-size:.63rem;letter-spacing:1.2px;color:{color};font-family:\'IBM Plex Mono\',monospace;margin-bottom:6px">{label}</div>'
        f'<div style="font-size:3rem;font-weight:700;color: var(--text);font-family:\'IBM Plex Mono\',monospace;line-height:1">{streak_count}</div>'
        f'<div style="margin-top:8px">{icons}</div>'
        f'</div>'
    )

def calendar_html_grid(history, year, month):
    picks_by_date = {}
    for p in history:
        raw = p.get("resolved_at") or p.get("created_at") or ""
        date_str = raw[:10]
        if date_str: picks_by_date.setdefault(date_str, []).append(p)

    month_name = cal_module.month_name[month].upper()
    matrix     = cal_module.monthcalendar(year, month)
    today_str  = datetime.utcnow().strftime("%Y-%m-%d")

    # Day headers
    hdr = "".join(
        f'<div style="text-align:center;font-size:.62rem;color:#94a3b8;font-family:\'IBM Plex Mono\',monospace;padding-bottom:4px">{d}</div>'
        for d in ["L","M","X","J","V","S","D"]
    )

    cells = ""
    for week in matrix:
        for day in week:
            if day == 0:
                cells += '<div></div>'; continue
            ds = f"{year}-{month:02d}-{day:02d}"
            dp = picks_by_date.get(ds, [])
            is_today = ds == today_str

            if not dp:
                bg, border_c = "var(--surface-2)", "var(--border)"
                dot = ""
            else:
                hits    = sum(1 for p in dp if p["result"]=="hit")
                misses  = sum(1 for p in dp if p["result"]=="miss")
                pending = sum(1 for p in dp if p["result"]=="pending")
                n       = len(dp)
                if hits and not misses:
                    bg, border_c = "rgba(0,168,107,0.13)", "rgba(0,168,107,0.35)"
                elif misses and not hits:
                    bg, border_c = "rgba(239,68,68,0.11)", "rgba(239,68,68,0.30)"
                elif hits and misses:
                    bg, border_c = "rgba(217,119,6,0.11)", "rgba(217,119,6,0.30)"
                else:
                    bg, border_c = "rgba(26,111,168,0.09)", "rgba(26,111,168,0.25)"
                dot = f'<div style="font-size:.58rem;color:var(--text-muted);font-family:\'IBM Plex Mono\',monospace">{n}p</div>'

            today_ring = "box-shadow:0 0 0 2px #00A86B;" if is_today else ""
            cells += (
                f'<div style="background:{bg};border:1px solid {border_c};border-radius:6px;'
                f'padding:5px 2px;text-align:center;min-height:42px;{today_ring}">'
                f'<div style="font-size:.72rem;font-weight:600;color: var(--text);font-family:\'IBM Plex Mono\',monospace">{day}</div>'
                f'{dot}</div>'
            )

    legend = (
        '<div style="display:flex;gap:12px;margin-top:10px;flex-wrap:wrap">'
        + "".join(
            f'<div style="display:flex;align-items:center;gap:4px;font-size:.65rem;color:var(--text-muted)">'
            f'<div style="width:9px;height:9px;border-radius:2px;background:{bg};border:1px solid {bc}"></div>{lbl}</div>'
            for lbl,bg,bc in [
                ("Hit","rgba(0,168,107,0.15)","rgba(0,168,107,0.35)"),
                ("Miss","rgba(239,68,68,0.12)","rgba(239,68,68,0.30)"),
                ("Mixto","rgba(217,119,6,0.12)","rgba(217,119,6,0.30)"),
                ("Pendiente","rgba(26,111,168,0.10)","rgba(26,111,168,0.25)"),
            ]
        )
        + '</div>'
    )

    return (
        f'<div style="background: var(--surface);border-radius:14px;padding:18px 18px 14px;border:1px solid var(--border);box-shadow:0 2px 12px rgba(0,0,0,0.05)">'
        f'<div style="font-size:.72rem;font-weight:700;color: var(--text);font-family:\'Space Grotesk\',sans-serif;letter-spacing:.5px;margin-bottom:12px">{month_name} {year}</div>'
        f'<div style="display:grid;grid-template-columns:repeat(7,1fr);gap:4px;margin-bottom:4px">{hdr}</div>'
        f'<div style="display:grid;grid-template-columns:repeat(7,1fr);gap:4px">{cells}</div>'
        f'{legend}'
        f'</div>'
    )

# ═══════════════════════════════════════════════════════════
# CALENDARIO DE PARTIDOS — selector visual de fechas
# ═══════════════════════════════════════════════════════════
def match_dates_calendar_html(upcoming, selected_date_str=None):
    """
    Genera un calendario HTML compacto con los meses que tienen partidos.
    Las fechas con partidos llevan un punto verde y fondo suave.
    La fecha seleccionada queda en verde sólido.
    """
    if not upcoming:
        return ""

    match_counts: dict = {}
    for m in upcoming:
        d = m["date"][:10]
        match_counts[d] = match_counts.get(d, 0) + 1

    if not match_counts:
        return ""

    dates_sorted = sorted(match_counts)
    today        = datetime.utcnow().date()

    # Meses a mostrar (desde primer partido hasta último)
    first_dt = datetime.strptime(dates_sorted[0],  "%Y-%m-%d").date().replace(day=1)
    last_dt  = datetime.strptime(dates_sorted[-1], "%Y-%m-%d").date().replace(day=1)
    months   = []
    cur = first_dt
    while cur <= last_dt:
        months.append((cur.year, cur.month))
        cur = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)

    hdr_row = "".join(
        f'<div style="text-align:center;font-size:.58rem;color:#94a3b8;'
        f'font-family:IBM Plex Mono,monospace;padding-bottom:3px">{d}</div>'
        for d in ["L","M","X","J","V","S","D"]
    )

    month_blocks = []
    for year, month in months:
        month_label = cal_module.month_name[month].upper()
        matrix      = cal_module.monthcalendar(year, month)
        cells       = ""
        for week in matrix:
            for day in week:
                if day == 0:
                    cells += '<div></div>'
                    continue
                ds        = f"{year}-{month:02d}-{day:02d}"
                n         = match_counts.get(ds, 0)
                is_today  = datetime.strptime(ds, "%Y-%m-%d").date() == today
                is_sel    = ds == selected_date_str

                if is_sel:
                    bg = "#00A86B"; txt_c = "white"; border = ""
                elif n:
                    bg = "rgba(0,168,107,0.11)"; txt_c = "var(--text)"
                    border = "border:1.5px solid rgba(0,168,107,0.40);"
                elif is_today:
                    bg = "rgba(26,111,168,0.09)"; txt_c = "var(--text)"
                    border = "border:1.5px solid rgba(26,111,168,0.35);"
                else:
                    bg = "transparent"; txt_c = "#94a3b8"; border = "border:1px solid transparent;"

                dot = (
                    '<div style="width:4px;height:4px;border-radius:50%;'
                    'background:#00A86B;margin:1px auto 0"></div>'
                ) if n and not is_sel else ""
                fw  = "700" if (n or is_sel) else "400"

                cells += (
                    f'<div style="background:{bg};{border}border-radius:5px;'
                    f'padding:3px 1px;text-align:center;min-height:30px">'
                    f'<div style="font-size:.68rem;font-weight:{fw};color:{txt_c};'
                    f'font-family:IBM Plex Mono,monospace;line-height:1.2">{day}</div>'
                    f'{dot}</div>'
                )

        month_blocks.append(
            f'<div style="margin-bottom:14px">'
            f'<div style="font-size:.63rem;font-weight:700;color: var(--text);'
            f'font-family:Space Grotesk,sans-serif;letter-spacing:.5px;margin-bottom:6px">'
            f'{month_label} {year}</div>'
            f'<div style="display:grid;grid-template-columns:repeat(7,1fr);gap:2px;margin-bottom:2px">{hdr_row}</div>'
            f'<div style="display:grid;grid-template-columns:repeat(7,1fr);gap:2px">{cells}</div>'
            f'</div>'
        )

    return (
        f'<div style="background: var(--surface);border-radius:14px;padding:16px 14px 10px;'
        f'border:1px solid var(--border);box-shadow:0 2px 8px rgba(0,0,0,0.04)">'
        + "".join(month_blocks)
        + f'<div style="font-size:.60rem;color:#94a3b8;margin-top:2px">'
          f'<span style="display:inline-block;width:8px;height:8px;border-radius:50%;'
          f'background:#00A86B;margin-right:4px"></span>días con partidos</div>'
        + '</div>'
    )

def _sidebar_cal_html(year, month, match_counts: dict, selected_date_str=None):
    """
    Grid mensual compacto para la barra lateral.
    Días con partidos: fondo verde suave + punto.
    Día seleccionado: verde sólido.
    Hoy: aro azul.
    """
    today = datetime.utcnow().date()
    matrix = cal_module.monthcalendar(year, month)

    hdr = "".join(
        f'<div style="text-align:center;font-size:.58rem;color:#94a3b8;'
        f'font-family:IBM Plex Mono,monospace;padding-bottom:4px">{d}</div>'
        for d in ["L","M","X","J","V","S","D"]
    )
    cells = ""
    for week in matrix:
        for day in week:
            if day == 0:
                cells += '<div></div>'
                continue
            ds = f"{year}-{month:02d}-{day:02d}"
            n  = match_counts.get(ds, 0)
            is_today = datetime.strptime(ds, "%Y-%m-%d").date() == today
            is_sel   = ds == selected_date_str

            if is_sel:
                bg = "#00A86B"; txt_c = "white"; extra = ""
            elif n:
                bg = "rgba(0,168,107,0.12)"; txt_c = "var(--text)"
                extra = "border:1.5px solid rgba(0,168,107,0.40);"
            elif is_today:
                bg = "rgba(26,111,168,0.09)"; txt_c = "#1a6fa8"
                extra = "border:1.5px solid rgba(26,111,168,0.35);"
            else:
                bg = "transparent"; txt_c = "#94a3b8"; extra = "border:1px solid transparent;"

            dot = (
                '<div style="width:4px;height:4px;border-radius:50%;background:#00A86B;'
                'margin:1px auto 0"></div>'
            ) if n and not is_sel else ""
            fw = "700" if (n or is_sel) else "400"

            cells += (
                f'<div style="background:{bg};{extra}border-radius:5px;padding:3px 1px;'
                f'text-align:center;min-height:30px">'
                f'<div style="font-size:.68rem;font-weight:{fw};color:{txt_c};'
                f'font-family:IBM Plex Mono,monospace;line-height:1.3">{day}</div>'
                f'{dot}</div>'
            )

    return (
        f'<div style="padding:4px 0 8px">'
        f'<div style="display:grid;grid-template-columns:repeat(7,1fr);gap:2px;margin-bottom:2px">{hdr}</div>'
        f'<div style="display:grid;grid-template-columns:repeat(7,1fr);gap:2px">{cells}</div>'
        f'<div style="display:flex;gap:10px;margin-top:8px;flex-wrap:wrap">'
        f'<div style="display:flex;align-items:center;gap:4px;font-size:.60rem;color:var(--text-muted)">'
        f'<div style="width:8px;height:8px;border-radius:2px;background:rgba(0,168,107,0.15);'
        f'border:1px solid rgba(0,168,107,0.40)"></div>Partidos</div>'
        f'<div style="display:flex;align-items:center;gap:4px;font-size:.60rem;color:var(--text-muted)">'
        f'<div style="width:8px;height:8px;border-radius:2px;background:#00A86B"></div>Seleccionado</div>'
        f'</div></div>'
    )

# ═══════════════════════════════════════════════════════════
# ANÁLISIS DE PICK ("¿Por qué este pick?")
# ═══════════════════════════════════════════════════════════
BACKTEST_DATE = "16/12/2026"

GUIDE_MD = """
**Cómo leer un pick en 3 pasos**
1. **Elige un partido** de la lista (ordenados por valor).
2. **Compara las tres barras de probabilidad**: lo que paga la cuota, lo que opinan las casas y lo que estima STATIUM.
3. **Revisa la señal y el contexto** antes de decidir: te avisan de lo que un modelo estadístico no puede ver.

| Término | Qué significa |
|---|---|
| **Prob. ajustada** | Mezcla de 25% modelo STATIUM y 75% consenso de casas. Es la que usamos para calcular el valor. |
| **Valor (EV)** | Ganancia media esperada por unidad apostada si la prob. ajustada es correcta. |
| **Señal** | Cuánto discrepa el modelo puro del mercado: *Marginal* (< 12 pp), *Señal moderada* (12–24 pp), *Discrepancia alta* (≥ 24 pp). |
| **Stake sugerido** | ¼ de Kelly con tope del 2% del bankroll (las probabilidades son estimaciones). |

*Estadística, no garantía. Juega con responsabilidad.*
"""

TRUST_MD = f"""
**¿Funciona el modelo?** Lo probamos con datos reales: 1.644 partidos de la Premier League (2022–2026), prediciendo cada jornada solo con información anterior (backtest del {BACKTEST_DATE}).

| Prueba | Resultado |
|---|---|
| Calidad de predicción 1X2 (log loss, menor es mejor) | Modelo 1,01 · Mercado 0,95 → **el mercado predice mejor** |
| Picks del modelo puro (valor > 0, mejor cuota) | ROI −1,5% · rango plausible −6,4% / +4,1% |
| Picks STATIUM (prob. ajustada, valor ≥ 3%) | ROI +0,8% · rango plausible −6,0% / +7,3% |
| Aciertos esperados vs. reales (ajustada) | 36,7% vs. 33,6% |

**Qué significa:** no hemos demostrado una ventaja estadística sobre el mercado. Por eso STATIUM ajusta sus probabilidades hacia el consenso de las casas, limita el stake sugerido y avisa cuando el modelo discrepa demasiado. Úsalo para **comparar y entender** cada partido, no como promesa de ganancias.
"""

def _market_title(label, home, away):
    import re
    fixed = {"1 Local": f"Victoria de {home}", "X Empate": "Empate", "2 Visitante": f"Victoria de {away}",
             "BTTS Sí": "Ambos equipos anotan", "BTTS No": "No anotan ambos equipos"}
    if label in fixed:
        return fixed[label]
    m = re.search(r"(\d+\.\d)", label)
    ln = m.group(1) if m else ""
    if label.startswith("Over"):      return f"Más de {ln} goles"
    if label.startswith("Under"):     return f"Menos de {ln} goles"
    if label.startswith("Córners +"): return f"Más de {ln} córners"
    if label.startswith("Córners -"): return f"Menos de {ln} córners"
    return label

def generate_analysis(vb, ratings):
    """Explicación breve y honesta de un pick: lectura de precio, por qué, riesgos y veredicto."""
    import re
    label, home, away = vb["label"], vb["home"], vb["away"]
    p = vb.get("probs") or {}
    hr, ar = ratings.get(vb.get("home_id"), {}), ratings.get(vb.get("away_id"), {})
    adj, raw = vb["model_p"] * 100, vb.get("p_raw", vb["model_p"]) * 100
    mkt = vb.get("p_mkt")
    impl, odd = vb["implied"] * 100, vb["bk_odds"]
    fair = round(1 / vb["model_p"], 2) if vb["model_p"] > 0 else 99
    lam_h, lam_a = p.get("lam_h", 1.35), p.get("lam_a", 1.10)
    xg = round(lam_h + lam_a, 2)
    att_h, att_a = hr.get("att_h", 1.0), ar.get("att_a", 1.0)
    def_h, def_a = hr.get("def_h", 1.0), ar.get("def_a", 1.0)
    n_h, n_a = hr.get("n_eff", 0), ar.get("n_eff", 0)
    key = vb.get("conf_key", "medium")

    def att(v):
        return "muy superior" if v > 1.20 else "superior" if v > 1.07 else "promedio" if v >= 0.95 else "inferior" if v >= 0.85 else "muy inferior"
    def dfn(v):
        return "muy sólida" if v < 0.88 else "sólida" if v < 0.97 else "promedio" if v <= 1.05 else "porosa" if v <= 1.15 else "muy porosa"

    out = [f"#### {_market_title(label, home, away)}"]
    # 1) Lectura de precio
    consensus = (f"El consenso de **{vb.get('n_books', 0)} casas** la ve en **{mkt*100:.1f}%**; " if mkt is not None else "")
    out.append(f"**Lectura de precio.** La cuota `{odd}` ({vb.get('bookmaker') or 'mejor casa'}) paga como si la probabilidad fuera **{impl:.1f}%**. "
               f"{consensus}STATIUM, ya ajustada, la estima en **{adj:.1f}%** (modelo puro: {raw:.1f}%). Cuota justa según STATIUM: `{fair}`.")

    # 2) Por qué se inclina (2 puntos máx.)
    why = []
    m = re.search(r"(\d+\.\d)", label)
    ln = float(m.group(1)) if m else None
    if label == "1 Local":
        why.append(f"Ataque de {home} en casa **{att(att_h)}** frente a una defensa visitante **{dfn(def_a)}**.")
    elif label == "2 Visitante":
        why.append(f"Ataque de {away} fuera **{att(att_a)}** frente a una defensa local **{dfn(def_h)}**.")
    elif label == "X Empate":
        why.append(f"Partido equilibrado en goles esperados ({abs(lam_h - lam_a):.2f} de diferencia).")
    elif label.startswith(("Over", "Under")) and ln is not None:
        why.append(f"El modelo espera **{xg}** goles en total frente a la línea de **{ln}**.")
    elif label.startswith("BTTS"):
        why.append(f"El modelo da **{p.get('btts', 0)*100:.0f}%** a que ambos anoten (ataques {att(att_h)} / {att(att_a)}).")
    elif label.startswith("Córners") and vb.get("corner_probs"):
        why.append(f"El modelo espera **{vb['corner_probs']['lam_total']}** córners en total.")
    if p:
        why.append(f"Goles esperados del modelo: {home} **{lam_h}** · {away} **{lam_a}**.")
    if why:
        out.append("**Por qué el modelo se inclina.** " + " ".join(why))

    # 3) Qué puede fallar
    risks = []
    if vb.get("diff_pp", 0) >= SIGNAL_ALERT_PP:
        risks.append(f"El modelo difiere **{vb['diff_pp']:.0f} pp** del mercado: puede haber lesiones o noticias que no vemos.")
    if min(n_h, n_a) < 8:
        risks.append("Muestra pequeña en al menos un equipo: el rating se apoya mucho en el promedio.")
    hc, ac = vb.get("home_ctx", {}), vb.get("away_ctx", {})
    if hc.get("dead") or ac.get("dead"):
        risks.append("Un equipo no se juega nada: posibles rotaciones.")
    if label.startswith("Córners"):
        risks.append("Este mercado aún no está validado con backtest: tómalo como orientativo.")
    risks.append("El modelo no conoce lesiones, alineaciones ni clima.")
    out.append("**Qué puede fallar.**\n" + "\n".join(f"- {r}" for r in risks))

    # 4) Veredicto
    ev = vb["ev"] * 100
    if key == "high":
        verdict = (f"Ventaja pequeña (valor **{ev:.1f}%**). El histórico de esta señal no es concluyente: úsala como un punto a favor, no como garantía. "
                   f"Stake sugerido: **{vb.get('kelly', 0)}u** (¼ Kelly, máx. 2% del bankroll).")
    elif key == "low":
        verdict = ("El modelo discrepa mucho del mercado y en el backtest estas discrepancias fallaron más de lo esperado. "
                   "Verifica lesiones y alineaciones antes de apostar.")
    else:
        verdict = f"Casi alineado con el mercado (valor **{ev:.1f}%**): ventaja marginal. Si apuestas, con stake mínimo ({vb.get('kelly', 0)}u)."
    out.append(f"**Veredicto.** {verdict}")
    out.append("---")
    out.append(f"*Anota la cuota (`{odd}`) y compárala con la de cierre: si cierra más baja, el mercado terminó coincidiendo contigo (CLV positivo).*")
    return "\n\n".join(out)


# ═══════════════════════════════════════════════════════════
# UI COMPONENTS
# ═══════════════════════════════════════════════════════════
def render_form(form_list):
    html=""
    for res,css,gf,gc,v in form_list:
        html+=f'<span class="form-badge {css}" title="{gf:.0f}-{gc:.0f} ({v})">{res}</span>'
    return html

def render_form_mini(form_list, n=3):
    """Mini form badges for inside cards (last n results)."""
    html=""
    for res,css,gf,gc,v in form_list[:n]:
        html+=f'<span class="form-badge {css}" title="{gf:.0f}-{gc:.0f} ({v})" style="width:20px;height:20px;line-height:20px;font-size:10px">{res}</span>'
    return html

def ctx_badge_html(ctx):
    _ic = ctx.get("icon")
    _glyph = icon(_ic[0], 13, _ic[1]) if _ic else ctx.get("emoji", "")
    return f'<span class="ctx-badge {ctx["css"]}">{_glyph} {ctx["label"]}</span>'

def prob_bar_html(p, home_name, away_name):
    h=p["home_win"]*100; d=p["draw"]*100; a=p["away_win"]*100
    o=p["over25"]*100; u=p["under25"]*100; bt=p["btts"]*100
    return f"""
    <div class="prob-bar-wrap">
      <div class="prob-bar-label">Probabilidades 1 · X · 2</div>
      <div class="prob-bar-1x2">
        <div class="pb-home" style="width:{h:.1f}%">{h:.0f}%</div>
        <div class="pb-draw" style="width:{d:.1f}%">{d:.0f}%</div>
        <div class="pb-away" style="width:{a:.1f}%">{a:.0f}%</div>
      </div>
      <div class="prob-pills">
        <span class="prob-pill"><span class="prob-pill-dot pp-orange"></span>Over 2.5 <span class="prob-pill-val">{o:.0f}%</span></span>
        <span class="prob-pill"><span class="prob-pill-dot pp-purple"></span>Under 2.5 <span class="prob-pill-val">{u:.0f}%</span></span>
        <span class="prob-pill"><span class="prob-pill-dot pp-blue"></span>BTTS <span class="prob-pill-val">{bt:.0f}%</span></span>
        <span class="prob-pill"><span class="prob-pill-dot pp-green"></span>xG Local <span class="prob-pill-val">{p['lam_h']}</span></span>
        <span class="prob-pill"><span class="prob-pill-dot pp-green"></span>xG Visit. <span class="prob-pill-val">{p['lam_a']}</span></span>
      </div>
    </div>"""

def _corner_shot_detail_html(vb):
    parts = []
    cp = vb.get("corner_probs")
    sp = vb.get("shot_probs")
    sotp = vb.get("sot_probs")
    if cp:
        parts.append(
            f'<div class="vb-detail-item"><span class="vb-detail-label">{icon("flag-check",12,BRAND_STEEL)} Córners pred.</span>'
            f'<span class="vb-detail-val blue">{cp["lam_total"]} '
            f'<span style="font-size:.68rem;color:#94a3b8">({cp["lam_h"]} / {cp["lam_a"]})</span></span></div>'
        )
    if sp:
        parts.append(
            f'<div class="vb-detail-item"><span class="vb-detail-label">{icon("boot",12,BRAND_STEEL)} Tiros pred.</span>'
            f'<span class="vb-detail-val blue">{sp["lam_total"]} '
            f'<span style="font-size:.68rem;color:#94a3b8">({sp["lam_h"]} / {sp["lam_a"]})</span></span></div>'
        )
    if sotp:
        parts.append(
            f'<div class="vb-detail-item"><span class="vb-detail-label">{icon("target",12,BRAND_STEEL)} Al arco pred.</span>'
            f'<span class="vb-detail-val blue">{sotp["lam_total"]} '
            f'<span style="font-size:.68rem;color:#94a3b8">({sotp["lam_h"]} / {sotp["lam_a"]})</span></span></div>'
        )
    return "".join(parts)

def _prob_compare_html(vb):
    """Tres barras: lo que paga la cuota, lo que opinan las casas y lo que estima STATIUM."""
    rows = [("Cuota paga", vb.get("implied", 0), "a", "Probabilidad implícita en la cuota")]
    if vb.get("p_mkt") is not None:
        rows.append((f"{vb.get('n_books', 0)} casas", vb["p_mkt"], "b", "Consenso de casas, sin margen"))
    rows.append(("STATIUM", vb.get("model_p", 0), "c",
                 f"Ajustada (25% modelo, 75% casas). Modelo puro: {vb.get('p_raw', vb.get('model_p', 0))*100:.0f}%"))
    html = "".join(
        f'<div class="pc-row" title="{_esc(tip)}"><span class="pc-l">{_esc(lbl)}</span>'
        f'<div class="pc-bar"><i class="{cls}" style="width:{min(100, v*100):.0f}%"></i></div><b>{v*100:.0f}%</b></div>'
        for lbl, v, cls, tip in rows)
    return f'<div class="pc">{html}</div>'

def vb_card_html(vb, idx=0):
    """Tarjeta de un value bet: mercado, cuota, valor, señal, comparación de probabilidades y stake."""
    ck = str(vb.get("conf_key", "medium"))
    bk_tag = f'<div class="vb-bk-tag">{_esc(str(vb["bookmaker"]))}</div>' if vb.get("bookmaker") else ""
    blank = {"label": "", "emoji": "", "css": "ctx-mid"}
    hb, ab = ctx_badge_html(vb.get("home_ctx", blank)), ctx_badge_html(vb.get("away_ctx", blank))
    fh_l, fa_l = vb.get("home_form", []), vb.get("away_form", [])
    form_row = (
        '<div style="display:flex;gap:18px;margin-top:8px;align-items:center;flex-wrap:wrap">'
        f'<div style="display:flex;align-items:center;gap:5px"><span style="font-size:.68rem;color:#94a3b8">Local</span>{render_form_mini(fh_l) if fh_l else ""}</div>'
        f'<div style="display:flex;align-items:center;gap:5px"><span style="font-size:.68rem;color:#94a3b8">Visit.</span>{render_form_mini(fa_l) if fa_l else ""}</div></div>'
    ) if (fh_l or fa_l) else ""
    alerts = list(vb.get("ctx_alerts", []))
    if vb.get("diff_pp", 0) >= SIGNAL_ALERT_PP:
        alerts.insert(0, f"⚠️ El modelo difiere {vb['diff_pp']:.0f} pp del mercado: revisa lesiones y alineaciones.")
    alert_html = "".join(f'<div class="ctx-alert">{_alert_html_icon(a)}</div>' for a in alerts)
    stake = vb.get("kelly", 0)
    chips = (f'<span class="conf-tag {vb.get("conf_css", "conf-medium")}">{CONF_ICON_SVG.get(ck, "")} {vb.get("conf_label", "")}</span>'
             f'<span class="vb-chip" title="Ganancia media esperada por unidad apostada">Valor <b>{vb.get("ev", 0)*100:+.1f}%</b></span>'
             f'<span class="vb-chip" title="¼ Kelly, tope 2% del bankroll. Sin stake cuando hay discrepancia alta.">Stake <b>{(str(stake) + "u") if stake else "—"}</b></span>')
    return (
        f'<div class="vb-card vb-card-{ck}" style="animation-delay:{idx*0.07:.2f}s">'
        '<div class="vb-top"><div class="vb-main">'
        f'<div class="vb-mkt">{_esc(str(vb.get("label", "?")))}</div>'
        f'<div class="vb-chips">{chips}</div></div>'
        '<div class="vb-odds-hero">'
        '<div class="vb-odds-lbl">CUOTA</div>'
        f'<div class="vb-odds-num">{vb.get("bk_odds", "?")}</div>{bk_tag}</div></div>'
        f'{_prob_compare_html(vb)}'
        f'<div class="vb-ctx-row" style="margin-top:12px">{hb}<span class="vb-vs">vs</span>{ab}</div>'
        f'{form_row}{alert_html}</div>'
    )

# ═══════════════════════════════════════════════════════════
# SIDEBAR SUMMARY (rendered after pre-compute)
# ═══════════════════════════════════════════════════════════
def render_sidebar_summary(all_vb, lc, ev_min_pct):
    n_total  = len(all_vb)
    n_high   = sum(1 for v in all_vb if v["conf_key"]=="high")
    n_medium = sum(1 for v in all_vb if v["conf_key"]=="medium")
    n_low    = sum(1 for v in all_vb if v["conf_key"]=="low")
    avg_ev   = round(sum(v["ev"] for v in all_vb)*100/n_total, 1) if n_total else 0

    # Param bar helper
    def param_bar(label, val_str, pct):
        pct = max(2, min(100, pct))
        return f"""
        <div style="margin:8px 0">
          <div style="display:flex;justify-content:space-between;font-size:.72rem;margin-bottom:3px">
            <span style="color:var(--text-muted)">{label}</span>
            <span style="font-weight:700;color: var(--text)">{val_str}</span>
          </div>
          <div style="background:var(--surface-3);border-radius:4px;height:5px">
            <div style="background:linear-gradient(90deg,#00A86B,#0A0D12);width:{pct}%;height:100%;border-radius:4px"></div>
          </div>
        </div>"""

    decay_pct    = int(DECAY_RATE * 1000)        # 0.010 → 10 (out of ~20)
    shrink_pct   = int(SHRINKAGE_K / 20 * 100)  # 10 → 50%
    edge_pct_bar = int(MAX_EDGE * 100 / 25 * 100) # 17/25 → 68%
    ev_bar_pct   = int(ev_min_pct / 15 * 100)   # scaled to 15% max

    with st.sidebar:
        # ── Summary card ──
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#0A0D12,#171B22);border:1px solid var(--border);border-radius:10px;padding:18px;margin:4px 0 16px">
          <div style="color:#3A404A;font-size:.66rem;text-transform:uppercase;letter-spacing:.8px;margin-bottom:6px;font-family:'IBM Plex Mono',monospace">Picks detectados</div>
          <div style="font-size:2.4rem;font-weight:700;color:white;line-height:1;font-family:'IBM Plex Mono',monospace">{n_total}</div>
          <div style="color:#3A404A;font-size:.70rem;margin-bottom:14px;font-family:'IBM Plex Mono',monospace">value bets · EV medio +{avg_ev}%</div>
          <div style="display:flex;gap:8px">
            <div style="flex:1;background:rgba(0,168,107,0.15);border-radius:8px;padding:8px 6px;text-align:center;border:1px solid rgba(0,168,107,0.28)">
              <div style="color:#00A86B;font-size:1.3rem;font-weight:700;font-family:'IBM Plex Mono',monospace">{n_high}</div>
              <div style="color:#00A86B;font-size:.62rem;margin-top:1px;opacity:.75">Señal</div>
            </div>
            <div style="flex:1;background:rgba(58,64,74,0.20);border-radius:8px;padding:8px 6px;text-align:center;border:1px solid rgba(58,64,74,0.35)">
              <div style="color:#a0aec0;font-size:1.3rem;font-weight:700;font-family:'IBM Plex Mono',monospace">{n_medium}</div>
              <div style="color:#a0aec0;font-size:.62rem;margin-top:1px;opacity:.75">Marg.</div>
            </div>
            <div style="flex:1;background:rgba(217,119,6,0.14);border-radius:8px;padding:8px 6px;text-align:center;border:1px solid rgba(217,119,6,0.28)">
              <div style="color:#d97706;font-size:1.3rem;font-weight:700;font-family:'IBM Plex Mono',monospace">{n_low}</div>
              <div style="color:#d97706;font-size:.62rem;margin-top:1px;opacity:.75">Alerta</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Model parameters visual ──
        with st.expander(":material/settings: Parámetros del modelo", expanded=False):
            st.markdown(f"""
            <div style="padding:4px 0">
              {param_bar("EV mínimo", f"{ev_min_pct}%", ev_bar_pct)}
              {param_bar("Shrinkage K", str(SHRINKAGE_K), shrink_pct)}
              {param_bar("Decay λ", str(DECAY_RATE), decay_pct * 5)}
              {param_bar("Edge máx.", f"{int(MAX_EDGE*100)}pp", edge_pct_bar)}
            </div>
            <div style="margin-top:8px;font-size:.70rem;color:#94a3b8;line-height:1.5">
              <b>Shrinkage:</b> atrae ratings extremos al promedio cuando la muestra es pequeña.<br>
              <b>Decay:</b> pondera partidos recientes con mayor peso exponencial.<br>
              <b>Edge máx.:</b> filtra picks con ventaja irreal (&gt;{int(MAX_EDGE*100)}pp).
            </div>
            """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# TENDENCIAS — % de acierto histórico (inspirado en el enfoque "se cumplió en X de N")
# ═══════════════════════════════════════════════════════════
def _poisson_ou(lam, line, over=True):
    """P(X > línea) o P(X < línea) con X ~ Poisson(lam). Sirve para líneas .5 y enteras."""
    import math
    if lam is None or lam <= 0:
        return None
    if over:
        return float(1 - poisson.cdf(math.floor(line), lam))
    return float(poisson.cdf(math.ceil(line) - 1, lam))

def team_stat_history(df, tid, col_h, col_a, scope, venue, n):
    """Últimos n partidos de un equipo con el valor de una estadística.
    scope: 'total' (ambos equipos) | 'favor' | 'contra'. venue: 'Todos' | 'Local' | 'Visitante'."""
    needed = {"home_id", "away_id", "date", col_h, col_a}
    if df is None or df.empty or not needed.issubset(df.columns):
        return []
    d = df[(df["home_id"] == tid) | (df["away_id"] == tid)].sort_values("date", ascending=False)
    rows = []
    for _, r in d.iterrows():
        is_home = r["home_id"] == tid
        if venue == "Local" and not is_home:
            continue
        if venue == "Visitante" and is_home:
            continue
        vf = r[col_h] if is_home else r[col_a]
        vc = r[col_a] if is_home else r[col_h]
        if pd.isna(vf) or pd.isna(vc):
            continue
        val = vf + vc if scope == "total" else (vf if scope == "favor" else vc)
        opp = r.get("away_name") if is_home else r.get("home_name")
        rows.append({"val": float(val), "vf": float(vf), "vc": float(vc), "home": bool(is_home),
                     "opp": str(opp) if opp is not None and not pd.isna(opp) else "Rival"})
        if len(rows) >= n:
            break
    return rows

def tz_hits(rows, line, over=True):
    hits = [(r["val"] > line) if over else (r["val"] < line) for r in rows]
    n = len(rows)
    k = sum(hits)
    return hits, k, n, (round(k / n * 100) if n else 0)

def hit_rate_html(team, subtitle, rows, line, over, model_p, odds_val):
    """Bloque por equipo: % de acierto, chips (promedio / modelo / cuota) y grilla de partidos."""
    head = (f'<div class="hit-head"><div><div class="hit-team">{_esc(str(team))}</div>'
            f'<div class="hit-sub">{_esc(subtitle)}</div></div>')
    if not rows:
        return head + '</div><div class="hit-sub">Sin partidos con esta estadística en el historial.</div>'
    hits, k, n, pct = tz_hits(rows, line, over)
    avg = sum(r["val"] for r in rows) / n
    tone = "hi" if pct >= 70 else ("mid" if pct >= 40 else "lo")
    chips = f'<span class="hit-chip">Promedio {avg:.1f}</span>'
    if model_p is not None:
        chips += f'<span class="hit-chip">{icon("target", 11, BRAND_GREEN)} Modelo puro {model_p*100:.0f}%</span>'
    chips += (f'<span class="hit-chip">Cuota ref. {odds_val:.2f}</span>' if odds_val
              else '<span class="hit-chip">Sin cuota para esta línea</span>')
    cards = ""
    for i, (r, h) in enumerate(zip(rows, hits)):
        mark = icon("check-circle", 14, "#ffffff") if h else icon("x-circle", 14, "#ffffff")
        cards += (f'<div class="hit-card {"hit-ok" if h else "hit-no"}" style="animation-delay:{i*0.03:.2f}s">'
                  f'<div class="hit-opp" title="{_esc(r["opp"])}">{_esc(r["opp"])}</div>'
                  f'<div class="hit-top">{"L" if r["home"] else "V"} {r["vf"]:g} - {r["vc"]:g}</div>'
                  f'<div class="hit-val">{r["val"]:g}</div>'
                  f'<div class="hit-bar">{mark}</div></div>')
    return (head + f'<div><div class="hit-pct {tone}">{pct}%</div>'
            f'<div class="hit-of">Se cumplió en {k} de {n} partidos</div></div></div>'
            f'<div class="hit-chips">{chips}</div><div class="hit-grid">{cards}</div>')

def tz_confluence_html(pct_h, pct_a, model_p):
    """Cruza el % histórico de ambos equipos con la probabilidad del modelo."""
    if model_p is None:
        return ""
    hist, m = (pct_h + pct_a) / 2, model_p * 100
    if hist >= 65 and m >= 60:
        tone, ic, txt = "ok", icon("check-circle", 16, GREEN_700), f"Historial ({hist:.0f}%) y modelo ({m:.0f}%) coinciden: tendencia sólida."
    elif (hist >= 65 and m < 45) or (hist <= 35 and m >= 60):
        tone, ic, txt = "warn", icon("alert-triangle", 16, BRAND_AMBER), f"Señales encontradas: historial {hist:.0f}% vs modelo {m:.0f}%. Mira con cautela."
    elif hist <= 35 and m <= 40:
        tone, ic, txt = "mid", icon("info", 16, BRAND_STEEL), f"Historial ({hist:.0f}%) y modelo ({m:.0f}%) descartan esta línea."
    else:
        tone, ic, txt = "mid", icon("info", 16, BRAND_STEEL), f"Historial {hist:.0f}% · modelo {m:.0f}%: sin señal clara."
    return f'<div class="tz-conf {tone}">{ic}<span>{txt}</span></div>'

def best_pick(vbs):
    """Pick estrella: mayor valor entre los de señal moderada; si no hay, entre los marginales (nunca una discrepancia alta)."""
    if not vbs:
        return None
    pool = [v for v in vbs if v["conf_key"] == "high"] or [v for v in vbs if v["conf_key"] == "medium"]
    return max(pool, key=lambda v: v["ev"]) if pool else None

def radar_html(vbs):
    """Panel resumen de los picks visibles: total, EV medio, cuota media y reparto por confianza."""
    n = len(vbs)
    if not n:
        return ""
    cnt = {k: sum(1 for v in vbs if v["conf_key"] == k) for k in ("high", "medium", "low")}
    avg_ev = sum(v["ev"] for v in vbs) / n * 100
    avg_odds = sum(float(v["bk_odds"]) for v in vbs) / n
    matches = len({(v["home"], v["away"], v["date"]) for v in vbs})
    def row(lbl, k, color):
        return (f'<div class="rd-row"><span class="rd-lbl">{lbl}</span>'
                f'<div class="rd-bar"><i style="width:{cnt[k]/n*100:.0f}%;background:{color}"></i></div>'
                f'<span class="rd-n">{cnt[k]}</span></div>')
    return ('<div class="radar"><div class="rd-tag">RADAR</div>'
            f'<div class="rd-big"><span>{n}</span><small>picks en {matches} partido(s)</small></div>'
            f'<div class="rd-kpis"><div><b>{avg_ev:+.0f}%</b><span>Valor medio</span></div>'
            f'<div><b>{avg_odds:.2f}</b><span>Cuota media</span></div></div>'
            + row("Moderada", "high", BRAND_GREEN) + row("Marginal", "medium", "#7b8696") + row("Alerta", "low", BRAND_AMBER)
            + '</div>')

def match_header_html(home, away, date_str, n, matchday=None):
    jd = f'<span class="mh-chip">Jornada {matchday}</span>' if matchday else ""
    return ('<div class="mh">'
            f'<div class="mh-teams">{_esc(str(home))} <span>vs</span> {_esc(str(away))}</div>'
            '<div class="mh-meta">'
            f'<span class="mh-chip">{icon("calendar", 12, "#667385")} {date_str}</span>{jd}'
            f'<span class="mh-chip hi">{n} pick{"s" if n != 1 else ""}</span>'
            '</div></div>')

def empty_state_html(title, sub):
    pitch = ('<svg width="86" height="58" viewBox="0 0 86 58" fill="none" stroke="#9aa5b3" stroke-width="1.5" xmlns="http://www.w3.org/2000/svg">'
             '<rect x="1" y="1" width="84" height="56" rx="4"/><line x1="43" y1="1" x2="43" y2="57"/>'
             '<circle cx="43" cy="29" r="9"/><path d="M1 17h12v24H1M85 17H73v24h12"/></svg>')
    return f'<div class="empty">{pitch}<div class="empty-t">{title}</div><div class="empty-s">{sub}</div></div>'


def tape_html(vbs, limit=10):
    """Cinta de picks en movimiento (estilo terminal): los de mayor EV."""
    import math
    if not vbs:
        return ""
    def short(n):
        return _esc(str(n).replace(" AFC", "").replace(" FC", "").strip()[:18])
    top = sorted([v for v in vbs if v.get("conf_key") != "low"], key=lambda x: x["ev"], reverse=True)[:limit]
    if not top:
        return ""
    items = "".join(
        f'<span class="tape-item"><b>{short(v["home"])}</b> vs <b>{short(v["away"])}</b>'
        f'<span>{_esc(str(v["label"]))}</span><span class="tape-odds">{v["bk_odds"]}</span>'
        f'<span class="tape-ev">EV +{v["ev"]*100:.0f}%</span></span>' for v in top)
    items = items * max(1, math.ceil(8 / len(top)))
    return f'<div class="tape"><div class="tape-track">{items}{items}</div></div>'

def pick_of_day_html(vb, is_today):
    """Tarjeta hero con el mejor pick (mayor EV con confianza alta del día)."""
    tag = "PICK DEL DÍA" if is_today else "PRÓXIMO PICK ESTRELLA"
    dot = {"high": BRAND_GREEN, "medium": "#a0aec0", "low": BRAND_AMBER}.get(vb["conf_key"], "#a0aec0")
    return (
        '<div class="pod">'
        f'<div class="pod-tag"><span class="live-dot"></span>{tag}</div>'
        f'<div class="pod-match">{_esc(str(vb["home"]))} <span class="pod-vs">vs</span> {_esc(str(vb["away"]))}</div>'
        f'<div class="pod-sub">{icon("calendar", 12, "#94a3b8")} {fmt_match_dt(vb["date"])}</div>'
        '<div class="pod-row">'
        f'<div class="pod-market">{_esc(str(vb["label"]))}'
        f'<div class="pod-meta">{icon("circle-dot", 13, dot)} {vb["conf_label"]} · Prob. ajustada {vb["model_p"]*100:.0f}% · Valor {vb["ev"]*100:+.1f}%</div></div>'
        f'<div class="pod-odds"><div class="pod-odds-lbl">CUOTA</div><div class="pod-odds-num">{vb["bk_odds"]}</div></div>'
        '</div></div>'
    )

# ═══════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════
def main():
    # ── Picks tape (se llena cuando ya hay value bets calculados) ──
    _tape_ph = st.empty()
    # ── Header ──────────────────────────────────────────────
    st.markdown(f"""
    <div class="stat-header">
      <div class="stat-logo">{logo_img(64)}</div>
      <div>
        <div class="stat-title">STATIUM</div>
        <div class="stat-tagline">Sports Intelligence. Predict The Edge.</div>
        <div class="stat-subtitle">Detección de value bets · Modelo Poisson Calibrado · Contexto Competitivo · 2.0</div>
      </div>
    </div>
    <div class="grad-line"></div>
    """, unsafe_allow_html=True)

    # ── Secrets ──────────────────────────────────────────────
    try:
        FD_KEY   = st.secrets["FOOTBALL_API_KEY"]
        ODDS_KEY = st.secrets["ODDS_API_KEY"]
    except Exception:
        st.error("⚠️ Configura las API Keys en **Settings → Secrets**.")
        st.stop()

    # ── Sidebar – Part 1: Controls ────────────────────────
    with st.sidebar:
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:10px;padding:8px 0 14px">
          {logo_img(40)}
          <span style="font-weight:800;font-size:1.05rem;letter-spacing:2px;color: var(--text);font-family:'Space Grotesk',sans-serif">STATIUM</span>
        </div>
        """, unsafe_allow_html=True)
        st.divider()
        st.markdown(
            '<div style="background:linear-gradient(135deg,rgba(0,168,107,0.18),rgba(0,168,107,0.04));'
            f'border:1px solid {GREEN_600};border-radius:8px;padding:9px 12px;margin-bottom:10px;'
            'display:flex;align-items:center;gap:8px">'
            + _sidebar_banner_html() +
            '</div>',
            unsafe_allow_html=True
        )
        _off_season = _is_off_season()
        league_opts = list(LEAGUES.keys())
        league_name = st.selectbox(
            "Liga / Torneo", league_opts, index=0,
            format_func=lambda n: f"{n}  ✨" if LEAGUES[n].get("featured")
                         else f"{n}  · receso" if (_off_season and not LEAGUES[n].get("is_tournament")) else n,
        )
        if st.session_state.get("_last_league") != league_name:
            st.session_state["sel_date"] = "all"
            st.session_state["_last_league"] = league_name
        lc = LEAGUES[league_name]
        # ── Tema dinámico por liga ───────────────────────────
        _th = LEAGUE_THEMES.get(league_name, {"accent":"#00A86B","light":"rgba(0,168,107,0.07)","bg":"rgba(0,168,107,0.02)"})
        st.markdown(f"""<style>
        /* Bloquear edición del selectbox */
        [data-testid="stSelectbox"] input {{pointer-events:none!important;caret-color:transparent!important;}}
        /* Tema de liga */
        .vb-card-high   {{border-left-color:{_th['accent']}!important;box-shadow:0 4px 20px {_th['light']}!important;}}
        .vb-card-medium {{border-left-color:{_th['accent']}!important;opacity:.92;}}
        .vb-odds-hero   {{background:linear-gradient(135deg,{_th['accent']}dd,{BRAND_DARK})!important;}}
        section[data-testid="stMain"] > div:first-child {{background:{_th['bg']}!important;}}
        .vb-odds-num    {{color:white!important;}}
        .vb-odds-lbl,.vb-ev-sub,.vb-bk-tag {{color:rgba(255,255,255,0.88)!important;}}
        </style>""", unsafe_allow_html=True)
        if _off_season and not lc.get("is_tournament"):
            _now = datetime.utcnow()
            _wc_active = _now.month == 6 or (_now.month == 7 and _now.day <= 19)
            _wc_note = (f" Te recomendamos enfocarte en <b>{icon('globe',13,'#92400e')} Mundial 2026</b> para esta semana."
                        if _wc_active else f" La temporada <b>{_season_label()}</b> arranca en agosto.")
            st.markdown(
                '<div style="background:rgba(217,119,6,0.12);border:1px solid rgba(217,119,6,0.40);border-radius:8px;'
                'padding:8px 12px;margin-top:-2px;margin-bottom:10px;font-size:.74rem;color:#92400e;'
                'font-family:\'Space Grotesk\',sans-serif">'
                f'{icon("moon",13,"#92400e")} Esta liga está en receso — los datos corresponden a la última campaña finalizada.{_wc_note}'
                '</div>',
                unsafe_allow_html=True
            )
        # Ventana de búsqueda: torneos usan ventana amplia (90 días) para capturar
        # todo el calendario; ligas usan 21 días (filtrado por calendario en la vista)
        days_ahead  = 90 if lc.get("is_tournament") else 21
        ev_min_pct  = st.slider("Valor mínimo (EV %)", 2, 12, 3,
            help="Valor (EV) = ganancia media esperada por unidad apostada, calculada con la probabilidad ajustada (25% modelo + 75% consenso de casas). Un EV de +3% significa +3 por cada 100 apostados si la estimación es correcta. Súbelo para ver menos picks.")
        ev_threshold = ev_min_pct / 100
        bankroll = st.number_input("Bankroll (u.)", min_value=0.0, value=100.0, step=10.0,
                                   help="Tu bankroll total. Kelly 25% te dirá cuántas unidades apostar.")
        st.session_state["bankroll"] = bankroll
        st.divider()
        if st.button(":material/refresh: Actualizar datos", use_container_width=True):
            st.cache_data.clear(); st.rerun()

    # ── Carga ────────────────────────────────────────────────
    is_tournament = lc.get("is_tournament", False)
    hist_df = pd.DataFrame()
    with st.spinner("Cargando datos..."):
        if is_tournament:
            season_df  = fetch_intl_matches(FD_KEY)
            hist_mapped = pd.DataFrame()
        else:
            season_df    = fetch_season_matches(FD_KEY, lc["fd"])
            hist_df      = fetch_historical_seasons(lc["fd"], n_seasons=3)
            season_df, hist_mapped = enrich_with_history(season_df, hist_df)
        standings_df = fetch_standings(FD_KEY, lc["fd"])

    # ── Standings-based hist remap (early season fallback) ────
    # When hist_mapped is sparse (fuzzy matching via season_df names misses teams
    # that haven't played yet), re-map hist_df using standings which always has
    # all 20 teams with their API IDs regardless of whether they've played yet.
    if (not is_tournament and not standings_df.empty
            and "team_id" in standings_df.columns
            and len(hist_mapped) < 150
            and not hist_df.empty):
        _name_to_id = {str(r["team_name"]).lower().strip(): int(r["team_id"])
                       for _, r in standings_df.iterrows()}
        _id_to_name = {int(r["team_id"]): str(r["team_name"])
                       for _, r in standings_df.iterrows()}
        def _standings_remap(raw):
            q = str(raw).lower().strip()
            if q in _name_to_id:
                return _name_to_id[q]
            best_s, best_id = 0, None
            for key, tid in _name_to_id.items():
                s = _sim(q, key)
                if s > best_s:
                    best_s, best_id = s, tid
            return best_id if best_s >= 0.65 else None
        _extra = []
        _extra_cols = ["home_corners","away_corners","home_shots","away_shots",
                       "home_shots_ot","away_shots_ot","home_fouls","away_fouls",
                       "home_yellow","away_yellow"]
        for _, row in hist_df.iterrows():
            h_id = _standings_remap(row["home_name_raw"])
            a_id = _standings_remap(row["away_name_raw"])
            if h_id is None or a_id is None:
                continue
            _r = {"date":row["date"],"home_id":h_id,"away_id":a_id,
                  "home_name":_id_to_name.get(h_id, str(h_id)),
                  "away_name":_id_to_name.get(a_id, str(a_id)),
                  "home_goals":int(row["home_goals"]),"away_goals":int(row["away_goals"])}
            for col in _extra_cols:
                _r[col] = row.get(col, np.nan)
            _extra.append(_r)
        if _extra:
            _extra_df = pd.DataFrame(_extra)
            season_df   = pd.concat([season_df, _extra_df], ignore_index=True)
            season_df.drop_duplicates(subset=["date","home_id","away_id"], keep="first", inplace=True)
            hist_mapped = pd.concat([hist_mapped, _extra_df], ignore_index=True)
            hist_mapped.drop_duplicates(subset=["date","home_id","away_id"], keep="first", inplace=True)

    upcoming  = fetch_upcoming_matches(FD_KEY, lc["fd"], days_ahead)
    odds_list = fetch_odds(ODDS_KEY, lc["odds"])

    # Para torneos: combinar fixtures de football-data.org con los derivados de cuotas.
    # No nos quedamos solo con la 1ª fuente que responda — algunas casas de apuestas
    # publican partidos que aún no aparecen en football-data.org (y viceversa), por lo
    # que se fusionan ambas listas evitando duplicados (mismo día + nombres similares).
    if is_tournament and odds_list and not season_df.empty:
        odds_upcoming = upcoming_from_odds(odds_list, season_df, days_ahead=days_ahead)
        if odds_upcoming:
            existing_keys = []
            for m in upcoming:
                try:
                    d = datetime.fromisoformat(m["date"].replace("Z", "+00:00")).date().isoformat()
                except Exception:
                    d = str(m["date"])[:10]
                existing_keys.append((
                    d,
                    m.get("home_name") or "",
                    m.get("away_name") or "",
                ))

            def _is_dup(om):
                try:
                    d = datetime.fromisoformat(om["date"].replace("Z", "+00:00")).date().isoformat()
                except Exception:
                    d = str(om["date"])[:10]
                om_home = om.get("home_name") or ""
                om_away = om.get("away_name") or ""
                for ed, eh, ea in existing_keys:
                    if d != ed:
                        continue
                    # _sim normaliza alias de selecciones (Czechia/Czech Republic,
                    # South Korea/Korea Republic, etc.) antes de comparar
                    h_sim = _sim(om_home, eh)
                    a_sim = _sim(om_away, ea)
                    if h_sim >= 0.62 and a_sim >= 0.62:
                        return True
                return False

            added = [om for om in odds_upcoming if not _is_dup(om)]
            if added:
                upcoming = upcoming + added
                upcoming.sort(key=lambda x: x["date"])
                st.info(
                    f"📅 **{len(added)} partido(s) adicional(es) encontrados vía cuotas** "
                    f"que aún no figuran en football-data.org. Los equipos con historial "
                    f"disponible recibirán predicciones del modelo."
                )

    # ── Info de fuentes usadas (solo torneos) ─────────────────
    if is_tournament and not season_df.empty:
        if "comp_label" in season_df.columns:
            src_counts = season_df["comp_label"].value_counts()
            src_txt = " · ".join(f"**{lbl}** ({cnt})" for lbl, cnt in src_counts.items())
            st.info(f"📡 Fuentes de datos usadas: {src_txt}")

    if season_df.empty:
        if is_tournament:
            st.warning(
                "⚽ **Sin datos históricos disponibles para este torneo.** "
                "Posibles causas: el torneo aún no inició (el Mundial 2026 comienza en junio) "
                "o tu plan de football-data.org no incluye las competiciones internacionales necesarias "
                "(se requiere Tier 2+ para eliminatorias). "
                "El modelo necesita partidos jugados para calcular ratings. "
                "Mientras tanto puedes ver próximos partidos, cuotas y el Tracker."
            )
            ratings, avg_h, avg_a = {}, 1.35, 1.10
        elif not hist_mapped.empty:
            # Sin datos de la temporada actual aún (inicio de temporada o API pendiente)
            if _is_off_season():
                st.info("📅 Liga en receso — usando datos de temporadas anteriores para los ratings.")
            else:
                st.info("📊 Temporada 26/27 en sus primeras jornadas — ratings calibrados con historial 25/26 y 24/25.")
            # Remap CSV names → API team IDs usando standings (20 equipos de la liga)
            if not standings_df.empty and "team_id" in standings_df.columns:
                name_to_api_id = {}
                for _, row in standings_df.iterrows():
                    name_to_api_id[str(row["team_name"]).lower().strip()] = row["team_id"]
                def _remap_id(raw_name):
                    q = str(raw_name).lower().strip()
                    if q in name_to_api_id:
                        return name_to_api_id[q]
                    best_s, best_id = 0, None
                    for key, tid in name_to_api_id.items():
                        s = _sim(q, key)
                        if s > best_s:
                            best_s, best_id = s, tid
                    return best_id if best_s >= 0.55 else raw_name
                hist_mapped = hist_mapped.copy()
                hist_mapped["home_id"] = hist_mapped["home_id"].apply(_remap_id)
                hist_mapped["away_id"] = hist_mapped["away_id"].apply(_remap_id)
            ratings, avg_h, avg_a = build_ratings(hist_mapped, decay_rate=DECAY_RATE)
        else:
            st.error(
                "❌ No se pudieron cargar partidos históricos. "
                "Verifica que tu **FOOTBALL_API_KEY** esté correctamente configurada en "
                "Settings → Secrets y que tu plan incluya la liga seleccionada."
            )
            st.stop()
    else:
        ratings, avg_h, avg_a = build_ratings(
            season_df,
            decay_rate=INTL_DECAY if is_tournament else DECAY_RATE,
            intl_mode=is_tournament,
        )

    # Fuente de forma: temporada actual si tiene datos, sino histórico
    _form_src = season_df if (not season_df.empty and "home_goals" in season_df.columns) else hist_mapped

    # ── Ratings de corners, tiros y faltas (solo ligas, no torneos) ──
    corner_ratings = shot_ratings = sot_ratings = foul_ratings = {}
    avg_ch = avg_ca = avg_sh = avg_sa = avg_soth = avg_sota = 5.0
    avg_fh = avg_fa = 11.0
    if not is_tournament and not hist_mapped.empty:
        corner_ratings, avg_ch, avg_ca = build_stat_ratings(hist_mapped, "home_corners", "away_corners")
        shot_ratings,   avg_sh, avg_sa = build_stat_ratings(hist_mapped, "home_shots",   "away_shots")
        sot_ratings, avg_soth, avg_sota = build_stat_ratings(hist_mapped, "home_shots_ot","away_shots_ot")
        foul_ratings,   avg_fh, avg_fa  = build_stat_ratings(hist_mapped, "home_fouls",   "away_fouls")

    # ── Metrics bar ──────────────────────────────────────────
    # Collapsed by default: this is supporting context, not the primary
    # content — picks should be the entry point, not "20 equipos en tabla".
    _season_matches = len(season_df) if not season_df.empty else 0
    _hist_matches   = len(hist_mapped) if not hist_mapped.empty else 0
    _data_num       = _season_matches if _season_matches > 0 else _hist_matches
    _data_label     = "Jornadas temporada" if _season_matches > 0 else "Partidos históricos"
    with st.expander(":material/bar_chart: Datos del modelo", expanded=False):
        mc = st.columns(5)
        for col, num, label in zip(mc, [
            _data_num, len(ratings), len(upcoming),
            len(odds_list), len(standings_df)
        ], [_data_label,"Equipos con rating","Próximos partidos",
            "Mercados con cuotas","Equipos en tabla"]):
            col.markdown(f"""
            <div class="stat-card">
              <div class="stat-card-num">{num}</div>
              <div class="stat-card-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)

    if not odds_list and not is_tournament:
        st.warning(
            "⚠️ **Sin cuotas disponibles en este momento.** "
            "Posibles causas: la API de odds (The Odds API) no devuelve datos para esta liga ahora mismo — "
            "puede ser que no haya partidos con cuotas abiertas aún, o que la suscripción necesite revisión. "
            "El modelo sigue calculando probabilidades y puedes ver predicciones en el tab **Partidos**."
        )

    # ── Pre-compute ──────────────────────────────────────────
    match_map = {}
    all_vb    = []
    for m in upcoming:
        p     = match_probs(m["home_id"], m["away_id"], ratings, avg_h, avg_a, hist_df=hist_mapped)
        om    = find_odds_match(m["home_name"], m["away_name"], m["date"], odds_list)
        bk, bk_names = best_odds_for(om)
        md    = int(m["matchday"]) if m["matchday"] else 0
        avg_played = int(standings_df["played"].mean()) if not standings_df.empty else md
        remaining  = max(0, lc["games"] - avg_played)
        td    = is_title_decided(standings_df, remaining)
        # Suprimir contexto competitivo en jornadas iniciales (tabla sin datos reales)
        if avg_played < 3:
            hctx = actx = {"label":"Sin datos","emoji":"","css":"ctx-mid","alert":False,"dead":False}
        else:
            hctx  = get_team_context(m["home_id"], standings_df, lc, md, td)
            actx  = get_team_context(m["away_id"], standings_df, lc, md, td)
        alerts= match_alerts(hctx, actx, md, lc, m["home_name"], m["away_name"])
        # Form for card display
        hform = team_form(_form_src, m["home_id"], 3)
        aform = team_form(_form_src, m["away_id"], 3)
        # Corner / shot predictions
        CORNER_LINES = [8.5, 9.5, 10.5, 11.5]
        SHOT_LINES   = [20.5, 22.5, 24.5]
        SOT_LINES    = [7.5, 8.5, 9.5]
        cp   = stat_ou_probs(m["home_id"], m["away_id"], corner_ratings, avg_ch, avg_ca, CORNER_LINES) if corner_ratings else None
        sp   = stat_ou_probs(m["home_id"], m["away_id"], shot_ratings,   avg_sh, avg_sa, SHOT_LINES)   if shot_ratings   else None
        sotp = stat_ou_probs(m["home_id"], m["away_id"], sot_ratings, avg_soth, avg_sota, SOT_LINES)   if sot_ratings    else None

        vbets = detect_value_bets(p, bk, m["home_name"], m["away_name"], ev_threshold, corner_probs=cp, bk_names=bk_names,
                                  cons=market_consensus(om))
        for vb in vbets:
            vb = {**vb,
                "date":     m["date"],
                "matchday": md,
                "home_ctx": hctx,
                "away_ctx": actx,
                "ctx_alerts": alerts,
                "home_id":    m["home_id"],
                "away_id":    m["away_id"],
                "probs":      p,
                "home_form":  hform,
                "away_form":  aform,
                "corner_probs": cp,
                "shot_probs":   sp,
                "sot_probs":    sotp,
            }
            all_vb += [vb]
        match_map[m["id"]] = {"p":p,"bk":bk,"vbets":vbets,"hctx":hctx,"actx":actx,
                               "alerts":alerts,"md":md,"hform":hform,"aform":aform,
                               "cp":cp,"sp":sp,"sotp":sotp}

    all_vb.sort(key=lambda x: x["ev"], reverse=True)
    if all_vb:
        _tape_ph.markdown(tape_html(all_vb), unsafe_allow_html=True)

    # ── Sidebar – Part 2: Summary + Calendario ───────────────
    render_sidebar_summary(all_vb, lc, ev_min_pct)

    # Mapa de fechas con partidos
    match_dates_map: dict = {}
    for m in upcoming:
        d = m["date"][:10]
        match_dates_map[d] = match_dates_map.get(d, 0) + 1
    sorted_match_dates = sorted(match_dates_map.keys())

    # Session state
    if "sel_date" not in st.session_state:
        st.session_state["sel_date"] = "all"
    if "cal_month" not in st.session_state:
        # Mes inicial = mes del primer partido próximo o mes actual
        if sorted_match_dates:
            first_d = datetime.strptime(sorted_match_dates[0], "%Y-%m-%d")
            st.session_state["cal_month"] = (first_d.year, first_d.month)
        else:
            now = datetime.utcnow()
            st.session_state["cal_month"] = (now.year, now.month)

    # Renderizar calendario en sidebar
    with st.sidebar:
        if sorted_match_dates:
            st.divider()
            # ── CSS del calendario: grid uniforme + glow verde en hover/selección ──
            st.markdown(
                """
                <style>
                [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
                    gap: 0.30rem !important;
                    align-items: stretch !important;
                }
                [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="column"] {
                    min-width: 0 !important;
                    padding: 0 !important;
                    display: flex !important;
                    align-items: stretch !important;
                }
                [data-testid="stSidebar"] .stButton {
                    width: 100% !important;
                    margin: 0 !important;
                }
                [data-testid="stSidebar"] .stButton > button {
                    width: 100% !important;
                    min-height: 32px !important;
                    height: 32px !important;
                    padding: 0 2px !important;
                    margin: 1px 0 !important;
                    font-size: .70rem !important;
                    line-height: 1 !important;
                    border-radius: 8px !important;
                    font-family: 'IBM Plex Mono', monospace !important;
                    transition: transform .15s cubic-bezier(.2,.8,.2,1), box-shadow .18s ease, background .18s ease, color .18s ease, border-color .18s ease !important;
                }
                /* Glow verde al pasar el cursor sobre cualquier día */
                [data-testid="stSidebar"] .stButton > button:hover {
                    background: rgba(0,168,107,0.16) !important;
                    border-color: #00A86B !important;
                    color: #00A86B !important;
                    box-shadow: 0 0 0 2px rgba(0,168,107,0.32), 0 4px 12px rgba(0,168,107,0.20) !important;
                    transform: translateY(-1px) scale(1.04) !important;
                    z-index: 2 !important;
                }
                /* Día seleccionado: glow verde permanente */
                [data-testid="stSidebar"] .stButton > button[kind="primary"],
                [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
                    background: linear-gradient(135deg,#00A86B,#00c97f) !important;
                    border-color: #00A86B !important;
                    color: #ffffff !important;
                    font-weight: 700 !important;
                    box-shadow: 0 0 0 2px rgba(0,168,107,0.45), 0 4px 14px rgba(0,168,107,0.35) !important;
                }
                [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover,
                [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover {
                    box-shadow: 0 0 0 3px rgba(0,168,107,0.6), 0 6px 18px rgba(0,168,107,0.45) !important;
                    transform: translateY(-1px) scale(1.05) !important;
                }
                </style>
                """,
                unsafe_allow_html=True
            )
            st.markdown(
                '<div style="font-size:.72rem;font-weight:700;color:var(--text-muted);'
                'letter-spacing:.5px;text-transform:uppercase;margin-bottom:6px;'
                f'font-family:Space Grotesk,sans-serif">{icon("calendar",13,"#8b98a8")} Calendario</div>',
                unsafe_allow_html=True
            )

            # Navegación de mes
            cy, cm = st.session_state["cal_month"]
            nav1, nav2, nav3 = st.columns([1, 3, 1])
            if nav1.button("‹", key="cal_prev", use_container_width=True):
                if cm == 1:
                    st.session_state["cal_month"] = (cy - 1, 12)
                else:
                    st.session_state["cal_month"] = (cy, cm - 1)
                st.rerun()
            nav2.markdown(
                f'<div style="text-align:center;font-size:.75rem;font-weight:700;'
                f'color: var(--text);font-family:Space Grotesk,sans-serif;padding-top:6px">'
                f'{cal_module.month_name[cm].upper()} {cy}</div>',
                unsafe_allow_html=True
            )
            if nav3.button("›", key="cal_next", use_container_width=True):
                if cm == 12:
                    st.session_state["cal_month"] = (cy + 1, 1)
                else:
                    st.session_state["cal_month"] = (cy, cm + 1)
                st.rerun()

            # Encabezado de días (L M X J V S D)
            hdr_cols = st.columns(7)
            for hc, dname in zip(hdr_cols, ["L","M","X","J","V","S","D"]):
                hc.markdown(
                    f'<div style="text-align:center;font-size:.58rem;color:#94a3b8;'
                    f'font-family:\'IBM Plex Mono\',monospace">{dname}</div>',
                    unsafe_allow_html=True
                )

            # Grid de días — clicables (tap para filtrar por esa fecha)
            today = datetime.utcnow().date()
            sel_d = st.session_state["sel_date"]
            for week in cal_module.monthcalendar(cy, cm):
                wcols = st.columns(7)
                for wc, day in zip(wcols, week):
                    if day == 0:
                        wc.markdown("&nbsp;", unsafe_allow_html=True)
                        continue
                    ds = f"{cy}-{cm:02d}-{day:02d}"
                    n  = match_dates_map.get(ds, 0)
                    is_sel   = ds == sel_d
                    is_today = ds == today.isoformat()
                    if n:
                        cap = f"{day} •" if not is_sel else f"✓ {day}"
                        if wc.button(cap, key=f"cal_day_{ds}", use_container_width=True,
                                     type="primary" if is_sel else "secondary"):
                            st.session_state["sel_date"] = "all" if is_sel else ds
                            st.rerun()
                    else:
                        ring = f"box-shadow:0 0 0 1.5px rgba(26,111,168,0.30);" if is_today else ""
                        wc.markdown(
                            f'<div style="text-align:center;color:var(--text-dim);font-size:.70rem;'
                            f'padding:7px 0;border-radius:6px;{ring}font-family:\'IBM Plex Mono\',monospace">{day}</div>',
                            unsafe_allow_html=True
                        )

            st.markdown(
                '<div style="display:flex;gap:10px;margin:8px 0 2px;flex-wrap:wrap">'
                '<div style="display:flex;align-items:center;gap:4px;font-size:.60rem;color:var(--text-muted)">'
                '<div style="width:8px;height:8px;border-radius:2px;border:1px solid rgba(0,168,107,0.45);'
                'background:rgba(0,168,107,0.12)"></div>Con partidos · toca para filtrar</div></div>',
                unsafe_allow_html=True
            )

            # Botón para limpiar selección y ver todos los partidos
            if sel_d != "all":
                if st.button(":material/close: Ver todos los partidos", key="cal_clear", use_container_width=True):
                    st.session_state["sel_date"] = "all"
                    st.rerun()
                else:
                    st.markdown(
                        f'<div style="text-align:center;font-size:.70rem;color:#00A86B;'
                        f'font-weight:600;margin-top:2px;font-family:\'IBM Plex Mono\',monospace">'
                        f'{icon("calendar",13,BRAND_GREEN)} Filtrando: {datetime.strptime(sel_d,"%Y-%m-%d").strftime("%a %d/%m")}</div>',
                        unsafe_allow_html=True
                    )

    # Aplicar filtro de fecha a la lista de próximos partidos y value bets
    sel_date = st.session_state.get("sel_date", "all")
    if sel_date == "all":
        upcoming_view = upcoming
        all_vb_view   = all_vb
    else:
        upcoming_view = [m for m in upcoming if m["date"][:10] == sel_date]
        all_vb_view   = [v for v in all_vb if v["date"][:10] == sel_date]

    # ── Tabs ─────────────────────────────────────────────────
    t1, t_tz, t2, t3, t4, t5 = st.tabs([":material/track_changes: Value Bets",":material/query_stats: Tendencias",":material/sports_soccer: Partidos",":material/groups: Equipo",":material/leaderboard: Clasificación",":material/timeline: Tracker"])

    # ─── TAB 1: VALUE BETS ────────────────────────────────────
    with t1:
        st.markdown(f"### Value Bets · {league_name}")
        _top = st.container()
        ALL_CONF    = ["Señal moderada","Marginal","Discrepancia alta"]
        ALL_MARKETS = ["1X2","Over/Under Goles","BTTS","Córners","Tiros","Tiros al Arco"]

        def market_category(label):
            if label in ("1 Local","X Empate","2 Visitante"):           return "1X2"
            if any(label.startswith(x) for x in ("Over 1","Under 1","Over 2","Under 2","Over 3","Under 3")): return "Over/Under Goles"
            if label.startswith("BTTS"):                                 return "BTTS"
            if label.startswith("Córners"):                              return "Córners"
            if label.startswith("Tiros al"):                             return "Tiros al Arco"
            if label.startswith("Tiros"):                                return "Tiros"
            return "1X2"

        # ── Filtro de periodo ──────────────────────────────────
        _today    = datetime.utcnow().strftime("%Y-%m-%d")
        _tomorrow = (datetime.utcnow() + timedelta(days=1)).strftime("%Y-%m-%d")
        _week_end = (datetime.utcnow() + timedelta(days=7)).strftime("%Y-%m-%d")

        period_sel = st.radio(
            "Periodo", ["Todo","Hoy","Mañana","Esta semana"],
            horizontal=True, label_visibility="collapsed", key="vb_period"
        )
        if "Hoy" in period_sel:
            _period_vbs = [v for v in all_vb_view if str(v.get("date",""))[:10] == _today]
        elif "Mañana" in period_sel:
            _period_vbs = [v for v in all_vb_view if str(v.get("date",""))[:10] == _tomorrow]
        elif "semana" in period_sel:
            _period_vbs = [v for v in all_vb_view if str(v.get("date",""))[:10] <= _week_end]
        else:
            _period_vbs = list(all_vb_view)

        # ── Preset rápido + ordenar + filtros detallados ───────
        # Collapsed by default — the period filter above covers the most
        # common quick action; these are refinements, not the entry point.
        PRESETS = {
            "Mayor valor":  None,
            "1X2":          ["1X2"],
            "Goles O/U":    ["Over/Under Goles"],
            "Córners":      ["Córners"],
            "BTTS":         ["BTTS"],
        }
        SORT_KEYS = {
            "Mayor valor (EV)": "ev",
            "Mayor cuota":      "bk_odds",
            "Mayor ventaja":    "edge",
            "Mayor stake":      "kelly",
        }
        with st.expander(":material/tune: Filtros avanzados (vista rápida, orden, señal, mercado)", expanded=False):
            preset_col, sort_col = st.columns([3, 1])
            with preset_col:
                preset_sel = st.radio(
                    "Vista rápida", list(PRESETS.keys()),
                    horizontal=True, label_visibility="collapsed", key="vb_preset"
                )
            with sort_col:
                sort_sel = st.selectbox(
                    "Ordenar", list(SORT_KEYS.keys()),
                    label_visibility="collapsed", key="vb_sort"
                )

            st.markdown("<div style='margin:4px 0'></div>", unsafe_allow_html=True)

            col_l, col_r = st.columns([1,1])
            _preset_default = PRESETS[preset_sel] or ALL_MARKETS
            conf_filter   = col_l.multiselect("Señal", ALL_CONF, default=ALL_CONF[:2],
                                               help="Discrepancia alta = el modelo difiere mucho del mercado; en el backtest rinde peor, por eso está oculta por defecto. Si lo dejas vacío se muestran todas.")
            market_filter = col_r.multiselect("Mercado", ALL_MARKETS, default=_preset_default,
                                               help="Si lo dejas vacío se muestran todos los mercados.",
                                               key="vb_market")
        st.markdown("<div style='margin:6px 0'></div>", unsafe_allow_html=True)

        conf_eff   = conf_filter if conf_filter else ALL_CONF
        market_eff = market_filter if market_filter else ALL_MARKETS
        _sort_key  = SORT_KEYS[sort_sel]
        _sorted    = sorted(_period_vbs, key=lambda x: x.get(_sort_key, 0), reverse=True)
        filtered   = [v for v in _sorted if v["conf_label"] in conf_eff and market_category(v["label"]) in market_eff]

        # ── Hero + radar (según el periodo y filtros activos) ───
        with _top:
            _pod_pool = [v for v in all_vb_view if v.get("date")]
            _pod, _pod_day = None, ""
            if _pod_pool:
                _pod_day = min(str(v["date"])[:10] for v in _pod_pool)
                _pod = best_pick([v for v in _pod_pool if str(v["date"])[:10] == _pod_day])
            if filtered and _pod:
                _hc, _rc = st.columns([5, 3])
                _hc.markdown(pick_of_day_html(_pod, _pod_day == datetime.utcnow().strftime("%Y-%m-%d")), unsafe_allow_html=True)
                _rc.markdown(radar_html(filtered), unsafe_allow_html=True)
            with st.expander(":material/help: Cómo leer STATIUM y qué tan confiable es", expanded=False):
                st.markdown(GUIDE_MD)
                st.markdown(TRUST_MD)

        _hidden = [v for v in _sorted if v["conf_label"] not in conf_eff and market_category(v["label"]) in market_eff]
        if _hidden:
            st.caption(f"{len(_hidden)} pick(s) con discrepancia alta ocultos: el backtest muestra que rinden peor. Puedes mostrarlos en Filtros avanzados → Señal.")
        if not filtered:
            st.markdown(empty_state_html(
                "Sin picks con estos criterios",
                "Prueba bajando el EV mínimo en la barra lateral, ampliando el periodo o quitando filtros."),
                unsafe_allow_html=True)
        else:
            # ── Agrupar picks por partido (orden = mejor EV primero) ──
            from collections import OrderedDict
            groups = OrderedDict()
            for vb in filtered:
                groups.setdefault((vb["home"], vb["away"], vb["date"]), []).append(vb)

            for gi, ((g_home, g_away, g_date), vbs) in enumerate(groups.items()):
                try:
                    g_dt_str = fmt_match_dt(g_date)
                except Exception:
                    g_dt_str = g_date[:16]
                st.markdown(match_header_html(g_home, g_away, g_dt_str, len(vbs), vbs[0].get("matchday")),
                            unsafe_allow_html=True)
                for _r in range(0, len(vbs), 2):
                    _row = st.columns(2)
                    for _j, vb in enumerate(vbs[_r:_r + 2]):
                        with _row[_j]:
                            st.markdown(vb_card_html(vb, _r + _j), unsafe_allow_html=True)
                with st.expander(f":material/analytics: Análisis · {len(vbs)} pick{'s' if len(vbs) != 1 else ''}", expanded=False):
                    for vb in vbs:
                        st.markdown(f"**{vb['conf_icon']} {vb['label']}** · cuota {vb['bk_odds']} · EV +{vb['ev']*100:.1f}%")
                        st.markdown(generate_analysis(vb, ratings))
                        st.divider()

            st.markdown("<div style='margin-top:1.4rem'></div>", unsafe_allow_html=True)
            with st.expander(":material/table_view: Tabla completa y exportación CSV", expanded=False):
                df_vb = pd.DataFrame(filtered)
                df_vb["EV %"]     = (df_vb["ev"]*100).round(1)
                df_vb["Edge pp"]  = (df_vb["edge"]*100).round(1)
                df_vb["Ajustada %"] = (df_vb["model_p"]*100).round(1)
                df_vb["Casas %"]    = (df_vb["p_mkt"]*100).round(1)
                df_vb["Modelo puro %"] = (df_vb["p_raw"]*100).round(1)
                df_vb["Impl. %"]  = (df_vb["implied"]*100).round(1)
                df_vb["Ctx L"]    = df_vb["home_ctx"].apply(lambda x:f"{x['emoji']} {x['label']}")
                df_vb["Ctx V"]    = df_vb["away_ctx"].apply(lambda x:f"{x['emoji']} {x['label']}")
                show=["home","away","label","bk_odds","Ajustada %","Casas %","Modelo puro %","Impl. %","EV %","conf_label","Ctx L","Ctx V"]
                st.dataframe(df_vb[show].rename(columns={"home":"Local","away":"Visitante","label":"Mercado","bk_odds":"Cuota","conf_label":"Señal"}), use_container_width=True, hide_index=True)
                csv=df_vb[show].to_csv(index=False)
                st.download_button(":material/download: Exportar CSV", csv, f"statitum_{datetime.now().strftime('%Y%m%d')}.csv","text/csv",use_container_width=True)

    # ─── TAB: TENDENCIAS (explorador de % de acierto histórico) ──
    with t_tz:
        st.markdown("### Tendencias · % de acierto histórico")
        st.caption("Elige un partido, una estadística y una línea: ves en cuántos de sus últimos partidos se cumplió "
                   "y lo comparas con el modelo de STATIUM.")
        _tz_matches = upcoming_view or upcoming
        if is_tournament or hist_mapped.empty:
            st.info("Las tendencias están disponibles para ligas de clubes con historial de estadísticas.")
        elif not _tz_matches:
            st.info("No hay próximos partidos cargados para esta liga.")
        else:
            STAT_CFG = {
                "Goles":              ("home_goals",   "away_goals",   None,          None,    None),
                "Córners":            ("home_corners", "away_corners", corner_ratings, avg_ch, avg_ca),
                "Tiros":              ("home_shots",   "away_shots",   shot_ratings,  avg_sh,  avg_sa),
                "Tiros al arco":      ("home_shots_ot","away_shots_ot",sot_ratings,   avg_soth, avg_sota),
                "Faltas":             ("home_fouls",   "away_fouls",   foul_ratings,  avg_fh,  avg_fa),
                "Tarjetas amarillas": ("home_yellow",  "away_yellow",  None,          None,    None),
            }
            DEF_LINE = {"Goles": (2.5, 1.5), "Córners": (9.5, 4.5), "Tiros": (24.5, 12.5),
                        "Tiros al arco": (8.5, 4.5), "Faltas": (24.5, 12.5), "Tarjetas amarillas": (4.5, 2.5)}
            _avail = [k for k, v in STAT_CFG.items()
                      if v[0] in hist_mapped.columns and v[1] in hist_mapped.columns and hist_mapped[v[0]].notna().any()]
            if not _avail:
                st.info("Aún no hay estadísticas históricas cargadas para esta liga.")
            else:
                _labels = {f"{m['home_name']} vs {m['away_name']} · {fmt_match_dt(m['date'])}": m for m in _tz_matches}
                mm = _labels[st.selectbox("Partido", list(_labels.keys()), key="tz_match")]
                c_stat, c_scope = st.columns([1, 2])
                stat = c_stat.selectbox("¿Qué estadística?", _avail, key="tz_stat")
                scope = c_scope.radio("Ámbito", ["Total del partido", "A favor", "En contra"],
                                      horizontal=True, key="tz_scope")
                scope_key = {"Total del partido": "total", "A favor": "favor", "En contra": "contra"}[scope]
                c_side, c_line = st.columns([2, 1])
                side = c_side.radio("Condición", ["Más de", "Menos de"], horizontal=True, key="tz_side")
                _dl = DEF_LINE[stat][0 if scope_key == "total" else 1]
                line = c_line.number_input("Línea", min_value=0.0, max_value=100.0, value=_dl, step=0.5,
                                           format="%.1f", key=f"tz_line_{stat}_{scope_key}")
                with st.expander(":material/tune: Más filtros (cantidad de partidos y localía)", expanded=False):
                    n_last = st.selectbox("Últimos partidos", [5, 10, 15, 20], index=1, key="tz_n")
                    venue = st.radio("Localía", ["Todos", "Según el partido", "Local", "Visitante"],
                                     horizontal=True, key="tz_venue",
                                     help="'Según el partido' usa solo los partidos del local en casa y del visitante fuera.")
                over = side == "Más de"
                _ven_h, _ven_a = {"Todos": ("Todos", "Todos"), "Según el partido": ("Local", "Visitante"),
                                  "Local": ("Local", "Local"), "Visitante": ("Visitante", "Visitante")}[venue]
                ch, ca, _rat, _avx, _avy = STAT_CFG[stat]
                hid, aid = mm["home_id"], mm["away_id"]
                rows_h = team_stat_history(hist_mapped, hid, ch, ca, scope_key, _ven_h, n_last)
                rows_a = team_stat_history(hist_mapped, aid, ch, ca, scope_key, _ven_a, n_last)

                # Modelo: lambdas por equipo según la estadística
                lam_h = lam_a = None
                _pp = match_map[mm["id"]]["p"]
                if stat == "Goles":
                    if _pp:
                        lam_h, lam_a = _pp["lam_h"], _pp["lam_a"]
                elif _rat:
                    _sp = stat_ou_probs(hid, aid, _rat, _avx, _avy, [line])
                    if _sp:
                        lam_h, lam_a = _sp["lam_h"], _sp["lam_a"]

                def _model_p(is_home):
                    if scope_key == "total":
                        if stat == "Goles" and _pp and line in (1.5, 2.5, 3.5):
                            return _pp[f"{'over' if over else 'under'}{int(line * 10)}"]
                        return _poisson_ou(lam_h + lam_a, line, over) if lam_h is not None else None
                    if lam_h is None:
                        return None
                    lam = (lam_h if is_home else lam_a) if scope_key == "favor" else (lam_a if is_home else lam_h)
                    return _poisson_ou(lam, line, over)

                _odds = None
                _bkd = match_map[mm["id"]]["bk"] or {}
                if scope_key == "total":
                    if stat == "Goles" and line in (1.5, 2.5, 3.5):
                        _odds = _bkd.get(("o" if over else "u") + str(int(line * 10)))
                    elif stat == "Córners" and line in (8.5, 9.5, 10.5, 11.5):
                        _odds = _bkd.get(("c" if over else "uc") + str(int(line * 10)))
                if not _odds or _odds <= 1.0:
                    _odds = None

                _scope_txt = {"total": "Total del partido (ambos equipos)",
                              "favor": "A favor", "contra": "En contra"}[scope_key]
                _sub = f"{stat} · {_scope_txt} · {side} {line:g}"
                _, kh, nh, ph = tz_hits(rows_h, line, over)
                _, ka, na, pa = tz_hits(rows_a, line, over)
                _mp_total = _model_p(True) if scope_key == "total" else None
                if scope_key == "total" and nh and na:
                    st.markdown(tz_confluence_html(ph, pa, _mp_total), unsafe_allow_html=True)

                show_bars = st.toggle("Gráfico de barras", value=False, key="tz_bars")
                for _team, _rows, _is_home in ((mm["home_name"], rows_h, True), (mm["away_name"], rows_a, False)):
                    st.markdown(hit_rate_html(_team, _sub, _rows, line, over, _model_p(_is_home), _odds),
                                unsafe_allow_html=True)
                    if show_bars and _rows:
                        import plotly.graph_objects as go
                        _hh, _, _, _ = tz_hits(_rows, line, over)
                        _ordered = list(zip(_rows, _hh))[::-1]
                        _fig = go.Figure(go.Bar(
                            x=[f"{'L' if r['home'] else 'V'} {r['opp'][:10]}" for r, _ in _ordered],
                            y=[r["val"] for r, _ in _ordered],
                            marker_color=[BRAND_GREEN if h else "#ef4444" for _, h in _ordered]))
                        _fig.add_hline(y=line, line_dash="dot", line_color=BRAND_STEEL)
                        _fig.update_layout(height=220, margin=dict(l=0, r=0, t=6, b=0),
                                           paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#3b4655"),
                                           xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#e3e8ee"))
                        st.plotly_chart(_fig, use_container_width=True)

                with st.expander(":material/share: Compartir análisis (texto para copiar)", expanded=False):
                    _lines = [f"STATIUM · {mm['home_name']} vs {mm['away_name']} ({fmt_match_dt(mm['date'])})",
                              f"{stat} · {side} {line:g} · {_scope_txt} · últimos {n_last}",
                              f"{mm['home_name']}: {kh}/{nh} ({ph}%)",
                              f"{mm['away_name']}: {ka}/{na} ({pa}%)"]
                    if _mp_total is not None:
                        _lines.append(f"Modelo puro: {_mp_total*100:.0f}%")
                    if _odds:
                        _lines.append(f"Cuota ref.: {_odds:.2f}")
                    _lines.append("Dato estadístico histórico, no garantiza resultados.")
                    st.code("\n".join(_lines), language=None)
                st.caption("Dato estadístico histórico, no garantiza resultados. La cuota es de referencia y puede variar.")

    # ─── TAB 2: PARTIDOS ──────────────────────────────────────
    with t2:
        date_lbl = f"· {sel_date}" if sel_date != "all" else ""
        st.markdown(f"### Partidos · {league_name} {date_lbl}")
        if not upcoming_view:
            st.info("No hay partidos en este período. Selecciona otra fecha o pulsa 'Todos'.")
        for m in upcoming_view:
            info  = match_map[m["id"]]
            p,bk  = info["p"], info["bk"]
            hctx,actx,alerts = info["hctx"],info["actx"],info["alerts"]
            suffix = f"  🎯 {len(info['vbets'])}" if info["vbets"] else ""
            suffix += "  ⚠️" if alerts else ""
            h_emoji = "" if is_tournament or hctx["label"]=="Sin datos" else hctx["emoji"]+" "
            a_emoji = "" if is_tournament or actx["label"]=="Sin datos" else " "+actx["emoji"]
            with st.expander(
                f"{h_emoji}**{m['home_name']}** vs **{m['away_name']}**{a_emoji} "
                f"· {fmt_match_dt(m['date'])}{suffix}", expanded=False):
                if not is_tournament and hctx["label"] != "Sin datos":
                    col1,col2=st.columns(2)
                    col1.markdown(f"{ctx_badge_html(hctx)}", unsafe_allow_html=True)
                    col2.markdown(f"{ctx_badge_html(actx)}", unsafe_allow_html=True)
                for a in alerts: st.warning(a)
                if not p:
                    st.info("Datos insuficientes.")
                    continue
                fh=team_form(_form_src,m["home_id"]); fa=team_form(_form_src,m["away_id"])
                c1,c2,c3=st.columns([5,1,5])
                c1.markdown(f"**{icon('home',13,BRAND_DARK)} {m['home_name']}**<br>{render_form(fh)}", unsafe_allow_html=True)
                c2.markdown("**VS**")
                c3.markdown(f"**{icon('plane',13,BRAND_BLUE)} {m['away_name']}**<br>{render_form(fa)}", unsafe_allow_html=True)
                st.markdown(prob_bar_html(p,m["home_name"],m["away_name"]),unsafe_allow_html=True)
                if bk["h2h_1"]>0:
                    st.divider()
                    b1,b2,b3,b4,b5=st.columns(5)
                    b1.metric("🏠 Local",    bk["h2h_1"],f"Justa {p['fair_1']}")
                    b2.metric("🤝 Empate",   bk["h2h_x"],f"Justa {p['fair_x']}")
                    b3.metric("✈️ Visit.",   bk["h2h_2"],f"Justa {p['fair_2']}")
                    b4.metric("Over 2.5",    bk["o25"],  f"Justa {p['fair_o25']}")
                    b5.metric("Under 2.5",   bk["u25"],  f"Justa {p['fair_u25']}")
                if info["vbets"]:
                    for vb in info["vbets"]:
                        st.success(f"🎯 **{vb['label']}** @ {vb['bk_odds']} · Modelo {vb['model_p']*100:.1f}% · Implícita {vb['implied']*100:.1f}% · **EV +{vb['ev']*100:.1f}%** · {vb['conf_icon']} {vb['conf_label']}")
                else:
                    sugg = suggest_top_market(p, bk)
                    if sugg:
                        st.info(
                            f"💡 **Sugerencia del modelo (sin edge de valor):** "
                            f"**{sugg['label']}** @ {sugg['bk_odds']} · Modelo {sugg['model_p']*100:.1f}% "
                            f"· Implícita {sugg['implied']*100:.1f}% · cuota justa ≈ {sugg['fair']} — "
                            f"el mercado más probable según el modelo, aunque la cuota actual no ofrece valor (EV) suficiente."
                        )
                    else:
                        st.caption("Sin cuotas disponibles para sugerir un mercado en este partido todavía.")

    # ─── TAB 3: EQUIPO ────────────────────────────────────────
    with t3:
        st.markdown("### Análisis de equipo")
        # Fuente de equipos: temporada actual si disponible, sino histórico
        _has_ids = lambda d: not d.empty and "home_id" in d.columns
        _team_src = season_df if _has_ids(season_df) else hist_mapped if _has_ids(hist_mapped) else pd.DataFrame()
        all_t = {}
        if _has_ids(_team_src):
            all_t={row["home_id"]:row["home_name"] for _,row in _team_src.iterrows()}
            all_t.update({row["away_id"]:row["away_name"] for _,row in _team_src.iterrows()})
        # Para el Mundial: filtrar solo los 48 clasificados
        if is_tournament and lc.get("fd") == "WC":
            all_t = {k:v for k,v in all_t.items() if v in WC2026_QUALIFIED}
        n2id={v:k for k,v in all_t.items()}
        if not all_t:
            st.info("No hay datos de equipos disponibles para esta liga.")
        else:
            sel=st.selectbox("Equipo",sorted(all_t.values()))
            sid=n2id[sel]
            if not standings_df.empty:
                lmd=int(standings_df["played"].max())
                td=is_title_decided(standings_df,max(0,lc["games"]-lmd))
                sctx=get_team_context(sid,standings_df,lc,lmd,td)
                st.markdown(f'<div style="margin:8px 0">{ctx_badge_html(sctx)}</div>',unsafe_allow_html=True)
            if sid in ratings:
                r=ratings[sid]
                m1,m2,m3,m4,m5=st.columns(5)
                m1.metric("Partidos",r["n"]); m2.metric("N efectivo",r["n_eff"])
                m3.metric("Goles/pj",r["gs_avg"]); m4.metric("Recibidos/pj",r["gc_avg"])
                m5.metric("Diferencia",f"{round(r['gs_avg']-r['gc_avg'],2):+.2f}")
                # Contexto de competición (solo torneos internacionales)
                if is_tournament and "comp_label" in _team_src.columns:
                    comps = _team_src[
                        (_team_src["home_id"]==sid) | (_team_src["away_id"]==sid)
                    ]["comp_label"].value_counts()
                    if not comps.empty:
                        comp_txt = " · ".join(f"**{k}** ({v}pj)" for k,v in comps.items())
                        st.caption(f"Competiciones incluidas: {comp_txt}")
                st.markdown("**Forma reciente**")
                f=team_form(_team_src,sid,8)
                if f: st.markdown(render_form(f),unsafe_allow_html=True)
                st.divider()
                st.markdown("**Ratings calibrados (1.00 = media)**" if is_tournament else "**Ratings calibrados (1.00 = media de liga)**")
                r1,r2,r3,r4=st.columns(4)
                r1.metric("Ataque local",   round(r["att_h"],3),"↑" if r["att_h"]>1 else "↓")
                r2.metric("Ataque visitante",round(r["att_a"],3),"↑" if r["att_a"]>1 else "↓")
                r3.metric("Defensa local",  round(r["def_h"],3),"↓ sólida" if r["def_h"]<1 else "↑ porosa")
                r4.metric("Def. visitante", round(r["def_a"],3),"↓ sólida" if r["def_a"]<1 else "↑ porosa")
                hm_t=_team_src[_team_src["home_id"]==sid][["date","home_goals","away_goals"]].rename(columns={"home_goals":"gf","away_goals":"gc"})
                am_t=_team_src[_team_src["away_id"]==sid][["date","home_goals","away_goals"]].rename(columns={"away_goals":"gf","home_goals":"gc"})
                all_m=pd.concat([hm_t,am_t]).sort_values("date").reset_index(drop=True)
                if not all_m.empty:
                    import plotly.graph_objects as go
                    fig=go.Figure()
                    fig.add_trace(go.Scatter(x=all_m.index,y=all_m["gf"],name="Anotados",
                        line=dict(color=BRAND_GREEN,width=2.5),mode="lines+markers",
                        marker=dict(size=5)))
                    fig.add_trace(go.Scatter(x=all_m.index,y=all_m["gc"],name="Recibidos",
                        line=dict(color="#ef4444",width=2.5),mode="lines+markers",
                        marker=dict(size=5)))
                    fig.add_hline(y=r["gs_avg"],line_dash="dot",line_color=BRAND_GREEN,opacity=0.6)
                    fig.add_hline(y=r["gc_avg"],line_dash="dot",line_color="#ef4444",opacity=0.6)
                    fig.update_layout(height=260,margin=dict(l=0,r=0,t=10,b=0),
                        legend=dict(orientation="h"),
                        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color="#3b4655"),
                        xaxis=dict(showgrid=False),yaxis=dict(gridcolor="#e3e8ee"))
                    st.plotly_chart(fig,use_container_width=True)

                # ── Estadísticas avanzadas por partido ──────────────
                if not is_tournament and not hist_mapped.empty:
                    st.divider()
                    st.markdown("**Estadísticas por partido (histórico)**")
                    hm_stats = hist_mapped[hist_mapped["home_id"]==sid]
                    am_stats = hist_mapped[hist_mapped["away_id"]==sid]

                    def _avg_stat(col_h, col_a):
                        vals_h = hm_stats[col_h].dropna() if col_h in hm_stats.columns else pd.Series(dtype=float)
                        vals_a = am_stats[col_a].dropna() if col_a in am_stats.columns else pd.Series(dtype=float)
                        vals   = pd.concat([vals_h, vals_a])
                        return round(vals.mean(), 1) if not vals.empty else None

                    def _avg_stat_against(col_h, col_a):
                        vals_h = hm_stats[col_a].dropna() if col_a in hm_stats.columns else pd.Series(dtype=float)
                        vals_a = am_stats[col_h].dropna() if col_h in am_stats.columns else pd.Series(dtype=float)
                        vals   = pd.concat([vals_h, vals_a])
                        return round(vals.mean(), 1) if not vals.empty else None

                    stat_items = [
                        ("Córners",        "home_corners","away_corners"),
                        ("Tiros totales",  "home_shots",  "away_shots"),
                        ("Tiros al arco",  "home_shots_ot","away_shots_ot"),
                        ("Faltas",         "home_fouls",  "away_fouls"),
                    ]
                    sa_cols = st.columns(4)
                    for col_ui, (label, ch, ca) in zip(sa_cols, stat_items):
                        avg_f = _avg_stat(ch, ca)
                        avg_c = _avg_stat_against(ch, ca)
                        if avg_f is not None:
                            col_ui.metric(f"**{label}** a favor",  avg_f)
                            col_ui.metric(f"{label} en contra", avg_c if avg_c is not None else "—")
                        else:
                            col_ui.caption(f"{label}: sin datos")

            else:
                st.warning("Datos insuficientes para este equipo.")

    # ─── TAB 4: CLASIFICACIÓN ─────────────────────────────────
    with t4:
        st.markdown(f"### Clasificación · {league_name}")
        if standings_df.empty:
            st.warning("No disponible.")
        else:
            lmd=int(standings_df["played"].max())
            td=is_title_decided(standings_df,max(0,lc["games"]-lmd))
            def ctx_row(row):
                c=get_team_context(row["team_id"],standings_df,lc,lmd,td)
                return f"{c['emoji']} {c['label']}"
            sdf=standings_df.copy()
            sdf["Situación"]=sdf.apply(ctx_row,axis=1)
            sdf["gd"]=sdf["gd"].apply(lambda x:f"{int(x):+d}")
            st.dataframe(
                sdf.rename(columns={"position":"Pos","team_name":"Equipo","played":"PJ",
                    "points":"Pts","gf":"GF","ga":"GC","gd":"DG"})
                [["Pos","Equipo","PJ","Pts","GF","GC","DG","Situación"]],
                use_container_width=True, hide_index=True)

    # ─── TAB 5: TRACKER ──────────────────────────────────────
    with t5:
        st.markdown("### Tracker · Racha & Historial")
        history = load_history()
        streak_count, streak_type = get_streak(history)
        stats = get_stats(history)
        pending_picks = [p for p in history if p["result"] == "pending"]
        resolved_picks = sorted(
            [p for p in history if p["result"] in ("hit","miss")],
            key=lambda x: x.get("resolved_at") or "", reverse=True
        )

        # ── Stats row ──────────────────────────────────────
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        streak_color = BRAND_GREEN if streak_type == "hit" else ("#ef4444" if streak_type == "miss" else "#94a3b8")
        sc1.markdown(f"<div class='stat-card'><div class='stat-card-num' style='color:{streak_color}'>{streak_count}</div><div class='stat-card-label'>Racha activa</div></div>", unsafe_allow_html=True)
        sc2.markdown(f"<div class='stat-card'><div class='stat-card-num' style='color:{BRAND_GREEN}'>{stats['win_rate']}%</div><div class='stat-card-label'>Win rate · {stats['hits']}H / {stats['misses']}M</div></div>", unsafe_allow_html=True)
        roi_color = BRAND_GREEN if stats['roi'] >= 0 else "#ef4444"
        sc3.markdown(f"<div class='stat-card'><div class='stat-card-num' style='color:{roi_color}'>{stats['roi']:+.1f}%</div><div class='stat-card-label'>ROI</div></div>", unsafe_allow_html=True)
        pnl_color = BRAND_GREEN if stats['pnl'] >= 0 else "#ef4444"
        sc4.markdown(f"<div class='stat-card'><div class='stat-card-num' style='color:{pnl_color}'>{stats['pnl']:+.2f}</div><div class='stat-card-label'>P&L · Apostado {stats['staked']:.2f}</div></div>", unsafe_allow_html=True)
        if stats.get("avg_clv") is not None:
            clv_color = BRAND_GREEN if stats["avg_clv"] >= 0 else "#ef4444"
            sc5.markdown(f"<div class='stat-card'><div class='stat-card-num' style='color:{clv_color}'>{stats['avg_clv']:+.1f}%</div><div class='stat-card-label'>CLV medio · {stats['n_clv']} picks</div></div>", unsafe_allow_html=True)
        else:
            sc5.markdown("<div class='stat-card'><div class='stat-card-num' style='color:#94a3b8'>—</div><div class='stat-card-label'>CLV medio</div></div>", unsafe_allow_html=True)

        st.markdown("<div style='margin-top:1.2rem'></div>", unsafe_allow_html=True)

        # ── Streak visual + Calendario ─────────────────────
        col_streak, col_cal = st.columns([1, 2])

        with col_streak:
            st.markdown(streak_html(streak_count, streak_type), unsafe_allow_html=True)

        with col_cal:
            now = datetime.utcnow()
            cal_month = st.selectbox(
                "Mes",
                options=[(now.year, now.month),
                         (now.year, now.month-1) if now.month > 1 else (now.year-1, 12),
                         (now.year, now.month-2) if now.month > 2 else (now.year-1, 14-now.month)],
                format_func=lambda ym: f"{cal_module.month_name[ym[1]]} {ym[0]}",
                label_visibility="collapsed",
            )
            st.markdown(calendar_html_grid(history, cal_month[0], cal_month[1]), unsafe_allow_html=True)

        st.markdown("---")

        # ── Registrar pick ────────────────────────────────
        with st.expander(":material/add_circle: Registrar pick", expanded=(len(history)==0)):
            # Opciones: picks activos detectados + manual
            pick_options = {"✏️ Entrada manual": None}
            for vb in all_vb:
                key = f"🎯 {vb['home']} vs {vb['away']} · {vb['label']} @ {vb['bk_odds']}"
                pick_options[key] = vb

            with st.form("form_add_pick", clear_on_submit=True):
                sel_label = st.selectbox("Pick", list(pick_options.keys()))
                sel_vb    = pick_options[sel_label]

                fc1, fc2 = st.columns(2)
                home_val  = fc1.text_input("Local",   value=sel_vb["home"]  if sel_vb else "")
                away_val  = fc2.text_input("Visitante", value=sel_vb["away"] if sel_vb else "")
                fc3, fc4  = st.columns(2)
                league_val = fc3.text_input("Liga", value=league_name)
                market_val = fc4.selectbox("Mercado",
                    ["1 Local","X Empate","2 Visitante",
                     "Over 1.5","Under 1.5","Over 2.5","Under 2.5","Over 3.5","Under 3.5",
                     "BTTS Sí","BTTS No",
                     "Córners +8.5","Córners -8.5","Córners +9.5","Córners -9.5",
                     "Córners +10.5","Córners -10.5","Córners +11.5","Córners -11.5"],
                    index=["1 Local","X Empate","2 Visitante",
                           "Over 1.5","Under 1.5","Over 2.5","Under 2.5","Over 3.5","Under 3.5",
                           "BTTS Sí","BTTS No",
                           "Córners +8.5","Córners -8.5","Córners +9.5","Córners -9.5",
                           "Córners +10.5","Córners -10.5","Córners +11.5","Córners -11.5"].index(sel_vb["label"]) if sel_vb and sel_vb.get("label") in ["1 Local","X Empate","2 Visitante","Over 1.5","Under 1.5","Over 2.5","Under 2.5","Over 3.5","Under 3.5","BTTS Sí","BTTS No","Córners +8.5","Córners -8.5","Córners +9.5","Córners -9.5","Córners +10.5","Córners -10.5","Córners +11.5","Córners -11.5"] else 0)
                fc5, fc6, fc7 = st.columns(3)
                odds_val   = fc5.number_input("Cuota entrada", min_value=1.01, max_value=20.0,
                                              value=float(sel_vb["bk_odds"]) if sel_vb else 2.0, step=0.05)
                stake_val  = fc6.number_input("Stake (u.)", min_value=0.0, value=10.0, step=1.0)
                result_val = fc7.selectbox("Resultado", ["Pendiente","Hit ✅","Miss ❌"])
                fc8, fc9 = st.columns(2)
                closing_val = fc8.number_input("Cuota cierre (opcional)",
                                               min_value=0.0, max_value=20.0, value=0.0, step=0.05,
                                               help="Cuota justo antes del partido. Permite calcular CLV.")
                date_val   = fc9.date_input("Fecha del partido",
                                            value=datetime.fromisoformat(sel_vb["date"].replace("Z","+00:00")).date() if sel_vb else datetime.utcnow().date())

                submitted = st.form_submit_button(":material/save: Guardar pick", use_container_width=True)
                if submitted:
                    if not home_val or not away_val:
                        st.error("Completa Local y Visitante.")
                    else:
                        result_map = {"Pendiente":"pending","Hit ✅":"hit","Miss ❌":"miss"}
                        model_p_val = sel_vb["model_p"] if sel_vb else 0.5
                        ev_val      = sel_vb["ev"]      if sel_vb else 0.0
                        co = closing_val if closing_val > 1.0 else None
                        add_pick_to_history(
                            home=home_val, away=away_val, league=league_val,
                            market=market_val, odds=odds_val,
                            model_p=model_p_val, ev=ev_val,
                            stake=stake_val,
                            date_match=date_val.isoformat(),
                            closing_odds=co,
                        )
                        r = result_map[result_val]
                        if r != "pending":
                            new_hist = load_history()
                            if new_hist:
                                resolve_pick(new_hist[-1]["id"], r, stake_val, closing_odds=co)
                        st.success(f"✅ Pick guardado: {home_val} vs {away_val} · {market_val} @ {odds_val}")
                        st.rerun()

        # ── Pendientes ────────────────────────────────────
        if pending_picks:
            st.markdown(f"#### Pendientes de resolución ({len(pending_picks)})")
            for p in sorted(pending_picks, key=lambda x: x.get("date_match",""), reverse=True):
                with st.container():
                    pc1, pc_co, pc2, pc3, pc4 = st.columns([3, 1.2, 0.9, 0.9, 0.6])
                    pc1.markdown(
                        f"**{p['home']} vs {p['away']}**  \n"
                        f"<span style='font-size:.75rem;color:var(--text-muted);font-family:IBM Plex Mono'>"
                        f"{p['market']} @ {p['odds']} · EV +{p['ev']}% · Stake {p['stake']}</span>",
                        unsafe_allow_html=True
                    )
                    close_odds_val = pc_co.number_input(
                        "Cuota cierre", min_value=0.0, max_value=20.0, value=0.0, step=0.05,
                        key=f"co_{p['id']}", label_visibility="collapsed",
                        help="Cuota de cierre para calcular CLV (opcional)",
                    )
                    co_input = close_odds_val if close_odds_val > 1.0 else None
                    if pc2.button("✅ Hit",  key=f"hit_{p['id']}"):
                        resolve_pick(p["id"], "hit",  p["stake"], closing_odds=co_input); st.rerun()
                    if pc3.button("❌ Miss", key=f"miss_{p['id']}"):
                        resolve_pick(p["id"], "miss", p["stake"], closing_odds=co_input); st.rerun()
                    if pc4.button("🗑️",     key=f"del_{p['id']}"):
                        delete_pick(p["id"]); st.rerun()
            st.markdown("---")

        # ── Historial resuelto ────────────────────────────
        if resolved_picks:
            st.markdown(f"#### Historial ({len(resolved_picks)} picks resueltos)")
            df_hist = pd.DataFrame(resolved_picks)
            df_hist["Resultado"] = df_hist["result"].map({"hit":"✅ Hit","miss":"❌ Miss"})
            df_hist["P&L"]       = df_hist["pnl"].apply(lambda x: f"{x:+.2f}" if x is not None else "—")
            df_hist["ROI pick"]  = df_hist.apply(
                lambda r: f"{(r['pnl']/r['stake']*100):+.1f}%" if r.get('stake') and r['stake']>0 else "—", axis=1)
            df_hist["CLV"]       = df_hist.apply(
                lambda r: f"{r['clv']:+.1f}%" if r.get("clv") is not None else "—", axis=1)
            show_cols = ["home","away","league","market","odds","model_p","ev","stake","Resultado","P&L","ROI pick","CLV"]
            rename    = {"home":"Local","away":"Visitante","league":"Liga","market":"Mercado",
                         "odds":"Cuota","model_p":"P.Modelo%","ev":"EV%","stake":"Stake"}
            st.dataframe(
                df_hist[show_cols].rename(columns=rename),
                use_container_width=True, hide_index=True
            )
            csv_hist = df_hist[show_cols].rename(columns=rename).to_csv(index=False)
            st.download_button(":material/download: Exportar historial CSV", csv_hist,
                               f"statium_historial_{datetime.now().strftime('%Y%m%d')}.csv",
                               "text/csv", use_container_width=True)
        elif not pending_picks:
            st.info("Aún no hay picks registrados. Usa '➕ Registrar pick' para empezar a trackear.")

        # ── Tabla de precisión por fecha ──────────────────────
        all_resolved = [p for p in history if p["result"] in ("hit", "miss")]
        if all_resolved:
            st.markdown("---")
            st.markdown("#### Precisión del modelo por fecha de partido")

            # Agrupar por date_match
            from collections import defaultdict
            by_date = defaultdict(list)
            for p in all_resolved:
                by_date[p.get("date_match", "Sin fecha")].append(p)

            prec_rows = []
            for date_str in sorted(by_date.keys(), reverse=True):
                picks_day = by_date[date_str]
                hits   = sum(1 for p in picks_day if p["result"] == "hit")
                misses = sum(1 for p in picks_day if p["result"] == "miss")
                total  = hits + misses
                wr     = round(hits / total * 100, 1) if total else 0
                pnl_d  = sum((p.get("pnl") or 0) for p in picks_day)
                avg_ev = round(sum(p.get("ev", 0) for p in picks_day) / total, 1) if total else 0
                avg_odds = round(sum(p.get("odds", 0) for p in picks_day) / total, 2) if total else 0
                prec_rows.append({
                    "Fecha":     date_str,
                    "Picks":     total,
                    "✅ Hits":   hits,
                    "❌ Misses": misses,
                    "Win Rate":  f"{wr}%",
                    "P&L día":   f"{pnl_d:+.2f}",
                    "EV medio":  f"+{avg_ev}%",
                    "Cuota media": avg_odds,
                })

            df_prec = pd.DataFrame(prec_rows)

            # Colorear win rate con st.dataframe styler
            def color_wr(val):
                try:
                    v = float(val.replace("%",""))
                    if v >= 60:   return "color: #00A86B; font-weight: 700"
                    elif v >= 45: return "color: #d97706; font-weight: 600"
                    else:         return "color: #ef4444; font-weight: 600"
                except Exception:
                    return ""

            def color_pnl(val):
                try:
                    v = float(val)
                    return "color: #00A86B; font-weight:700" if v >= 0 else "color: #ef4444; font-weight:700"
                except Exception:
                    return ""

            styled = (
                df_prec.style
                .applymap(color_wr,  subset=["Win Rate"])
                .applymap(color_pnl, subset=["P&L día"])
            )

            st.dataframe(styled, use_container_width=True, hide_index=True)

            # Resumen acumulado al pie
            total_all  = len(all_resolved)
            hits_all   = sum(1 for p in all_resolved if p["result"] == "hit")
            wr_all     = round(hits_all / total_all * 100, 1) if total_all else 0
            pnl_all    = sum((p.get("pnl") or 0) for p in all_resolved)
            best_day   = max(prec_rows, key=lambda r: float(r["P&L día"]))
            worst_day  = min(prec_rows, key=lambda r: float(r["P&L día"]))

            ba1, ba2, ba3, ba4 = st.columns(4)
            ba1.metric("Win Rate total", f"{wr_all}%",   f"{hits_all}H / {total_all - hits_all}M")
            ba2.metric("P&L acumulado",  f"{pnl_all:+.2f}")
            ba3.metric("Mejor fecha",    best_day["Fecha"],  best_day["P&L día"])
            ba4.metric("Peor fecha",     worst_day["Fecha"], worst_day["P&L día"])

            st.download_button(
                "📥 Exportar tabla de precisión CSV",
                df_prec.to_csv(index=False),
                f"statium_precision_{datetime.now().strftime('%Y%m%d')}.csv",
                "text/csv", use_container_width=True
            )

    st.markdown("""
    <div class="footer">
      <b>STATIUM</b> · Sports Intelligence. Predict The Edge.<br>
      Poisson Calibrado · Shrinkage Bayesiano · Contexto Competitivo<br>
      Datos: football-data.org · Cuotas: the-odds-api.com · Las probabilidades son estimaciones estadísticas.<br>
      <b>+18</b> · STATIUM es un sitio de análisis estadístico: no acepta apuestas ni está vinculado a casas de apuestas.
      Dato estadístico histórico, no garantiza resultados. Juega con responsabilidad.
    </div>""", unsafe_allow_html=True)

if __name__ == "__main__":
    main()