"""Dark green theme for the Streamlit app."""

CSS = """
<style>
[data-testid="stAppViewContainer"] { background-color: #0a0f0d; color: #e8f5eb; }
[data-testid="stSidebar"] { background-color: #111a14; border-right: 1px solid #1e3023; }
[data-testid="stHeader"] { background: transparent; }
.result-card { background:#162019; border:1px solid #1e3023; border-radius:14px; padding:20px; margin-bottom:16px; }
.card-header { font-size:0.75rem; font-weight:700; color:#5a7a60; letter-spacing:2px; text-transform:uppercase; margin-bottom:14px; }
.badge-fresh { display:inline-block; background:rgba(45,255,110,0.15); color:#2dff6e; border:1px solid rgba(45,255,110,0.35); border-radius:100px; padding:6px 20px; font-size:1rem; font-weight:700; }
.badge-rotten { display:inline-block; background:rgba(255,77,77,0.15); color:#ff4d4d; border:1px solid rgba(255,77,77,0.35); border-radius:100px; padding:6px 20px; font-size:1rem; font-weight:700; }
.info-row { font-size:0.82rem; color:#5a7a60; margin-top:6px; }
.info-row span { color:#e8f5eb; font-weight:600; }
.stButton > button { background:#2dff6e !important; color:#0a0f0d !important; font-weight:800 !important; border-radius:10px !important; border:none !important; }
</style>
"""
