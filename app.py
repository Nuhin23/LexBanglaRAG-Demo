import html
import os
import random
import re

import streamlit as st

from engine import LegalEngine, bn_digits, norm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="LexBanglaRAG | Bengali Statutory Legal AI",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# 1. THESIS RESULTS  (single place to edit - copied from README / thesis Ch.4)
#    Please re-check every number against the final thesis PDF before the defence.
# =============================================================================
THESIS = {
    "retrieval": [
        # (label, MRR)
        ("BM25 (stemming ছাড়া)", 0.3842),
        ("BGE-M3 dense (raw ধারা)", 0.7118),
        ("BGE-M3 dense + SCE", 0.8087),
    ],
    "recall": {"R@1": 71.11, "R@5": 93.89, "R@20": 98.33},
    # (label, precision, act %, section %, token F1, is_champion, is_closed_book)
    "generation": [
        ("Qwen2.5-3B · Closed-book", "FP16", 13.89, 18.33, 0.1870, False, True),
        ("Qwen2.5-14B · Closed-book", "4-bit NF4", 16.67, 14.44, 0.1980, False, True),
        ("Gemma-2-2B + LexBanglaRAG", "FP16", 43.89, 46.11, 0.2974, False, False),
        ("Qwen2.5-3B + LexBanglaRAG", "FP16", 50.56, 50.00, 0.3370, False, False),
        ("Qwen2.5-14B + LexBanglaRAG", "4-bit NF4", 55.56, 53.89, 0.3528, True, False),
    ],
    "fabrication": {"closed_book": 73.89, "rag": 44.44},
    "strict_section": {"closed_book_14b": 1.67, "rag_14b": 53.89},
}

# Benchmark questions in the sample menu (the demo retriever finds the right section at
# rank 1 for all of them; the "random benchmark question" button shows typical behaviour)
SAMPLE_IDS = ["qa_0043", "qa_0016", "qa_0070", "qa_0143", "qa_0085",
              "qa_0021", "qa_0046", "qa_0144", "qa_0142", "qa_0052"]

# =============================================================================
# 2. STYLE
# =============================================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Hind+Siliguri:wght@400;500;600;700&display=swap');
:root{
  --navy:#0B1437; --indigo:#3B4BA8; --indigo2:#5B6CD6; --gold:#F2B84B;
  --emerald:#10B981; --emerald-d:#047857; --rose:#E11D48; --amber:#D97706;
  --ink:#1B2440; --muted:#64708F; --line:#E3E8F4; --bg:#F3F5FB;
}
.stApp, .stApp p, .stApp label, .stApp li, .stApp textarea, .stApp input, .stApp button,
.stApp [data-baseweb] div, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5{
  font-family:'Hind Siliguri','Nirmala UI','Noto Sans Bengali','Vrinda','Segoe UI',sans-serif;
}
.block-container{padding-top:1.4rem; max-width:1240px;}
#MainMenu, footer{visibility:hidden;}
header[data-testid="stHeader"]{background:transparent;}
section[data-testid="stSidebar"]{background:#fff; border-right:1px solid var(--line);}
section[data-testid="stSidebar"] h5{color:var(--indigo);}

/* ---------- hero ---------- */
.hero{position:relative; overflow:hidden; border-radius:22px; padding:30px 36px 26px; color:#fff;
  background:
   radial-gradient(800px 280px at 88% -20%, rgba(242,184,75,.30), transparent 60%),
   radial-gradient(700px 320px at -5% 115%, rgba(91,108,214,.60), transparent 60%),
   linear-gradient(135deg,#0B1437 0%,#18246B 55%,#2E3C9E 100%);
  box-shadow:0 22px 44px -22px rgba(11,20,55,.65);}
.hero .scale{position:absolute; right:30px; top:14px; font-size:96px; opacity:.13; line-height:1;}
.hero-kicker{font-size:12.5px; letter-spacing:1.6px; text-transform:uppercase; color:var(--gold); font-weight:600;}
.hero-title{font-size:33px; font-weight:700; margin:6px 0 4px; color:#fff; line-height:1.25;}
.hero-sub{font-size:15px; color:#C9D3F5; margin:0 0 6px; max-width:780px;}
.chip{display:inline-block; padding:5px 13px; margin:8px 8px 0 0; border-radius:999px; font-size:12.5px;
  color:#EAF0FF; background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.26);}
.stats{display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:18px 0 8px;}
.stat{background:#fff; border:1px solid var(--line); border-radius:16px; padding:15px 18px;
  box-shadow:0 8px 20px -14px rgba(27,36,64,.35);}
.stat b{display:block; font-size:27px; line-height:1.15; color:var(--indigo);}
.stat span{font-size:12.5px; color:var(--muted);}
@media (max-width:900px){ .stats{grid-template-columns:repeat(2,1fr);} .hero-title{font-size:25px;} }

/* ---------- tabs (ARIA selectors work on old and new Streamlit) ---------- */
.stTabs [role="tablist"]{gap:6px; background:#fff; border:1px solid var(--line);
  padding:6px; border-radius:16px; box-shadow:0 8px 20px -16px rgba(27,36,64,.4); border-bottom:1px solid var(--line);}
.stTabs [role="tab"]{height:44px; border-radius:11px; padding:0 18px; background:transparent;}
.stTabs [role="tab"] p{font-weight:600; color:var(--muted); font-size:15px;}
.stTabs [role="tab"][aria-selected="true"]{background:linear-gradient(135deg,#3B4BA8,#5B6CD6);}
.stTabs [role="tab"][aria-selected="true"] p{color:#fff;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"],
.stTabs [role="tab"] > div:not([data-testid="stMarkdownContainer"]){display:none;}
[data-testid="stAppDeployButton"], .stDeployButton{display:none;}

/* ---------- buttons ---------- */
button[kind="primary"], [data-testid="stBaseButton-primary"]{
  background:linear-gradient(135deg,#3B4BA8,#5B6CD6) !important; border:0 !important; color:#fff !important;
  border-radius:12px !important; font-weight:600 !important; box-shadow:0 10px 20px -10px rgba(59,75,168,.8);}
button[kind="primary"] p, [data-testid="stBaseButton-primary"] p{color:#fff !important;}
button[kind="secondary"], [data-testid="stBaseButton-secondary"]{border-radius:12px !important;
  border:1px solid var(--line) !important; background:#fff !important;}

/* ---------- generic cards ---------- */
.card{background:#fff; border:1px solid var(--line); border-radius:18px; padding:20px 22px; margin:0 0 14px;
  box-shadow:0 10px 24px -18px rgba(27,36,64,.5); color:var(--ink);}
.card h4{margin:0 0 8px; font-size:17px; color:var(--ink); padding:0;}
.muted{color:var(--muted); font-size:13px;}
.sec-title{font-size:12px; font-weight:700; letter-spacing:.9px; text-transform:uppercase; color:var(--indigo); margin:14px 0 6px;}

.scope{display:grid; grid-template-columns:1fr 1fr; gap:12px;}
.scope div{background:#F6F8FF; border:1px solid var(--line); border-left:4px solid var(--indigo2);
  border-radius:12px; padding:11px 14px; font-size:13.5px; line-height:1.65; color:var(--ink);}
.scope b{display:block; margin-bottom:3px; color:var(--indigo); font-size:14px;}
.scope .out{grid-column:1 / -1; background:#FFF5F6; border-left-color:var(--rose);}
@media (max-width:900px){ .scope{grid-template-columns:1fr;} }

/* ---------- answer ---------- */
.ans{border-left:6px solid var(--emerald);}
.ans.low{border-left-color:var(--amber);}
.cite{display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:10px;}
.tag{display:inline-block; padding:5px 12px; border-radius:999px; font-size:13px; font-weight:600;}
.tag-act{background:#FFF4D6; color:#7A5200; border:1px solid #F6DC9A;}
.tag-sec{background:#E0E7FF; color:#2D3A93; border:1px solid #C7D2FE;}
.pill{display:inline-block; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600;}
.pill-ok{background:#DCFCE7; color:#166534;} .pill-warn{background:#FEF3C7; color:#92400E;}
.pill-bad{background:#FFE4E6; color:#9F1239;} .pill-info{background:#E0E7FF; color:#3730A3;}
.clause{background:#F7F9FF; border:1px solid var(--line); border-radius:12px; padding:12px 15px; margin:8px 0;
  line-height:1.95; font-size:15.5px; color:var(--ink);}
mark{background:#FFE8A3; color:var(--ink); padding:0 3px; border-radius:4px;}
.gen{background:linear-gradient(180deg,#F1F4FF,#fff); border:1px solid #D5DBF7; border-radius:12px;
  padding:13px 16px; line-height:1.9; font-size:15.5px; margin:8px 0;}
.note{font-size:12.5px; color:var(--muted); border-top:1px dashed var(--line); margin-top:12px; padding-top:9px;}
.gold{border-left:6px solid var(--indigo);}
.bad{border-left:6px solid var(--rose); background:#FFFBFB;}
.abst{border-left:6px solid var(--amber); background:#FFFCF3;}
.example{background:#FFF5F6; border:1px dashed #F5B5C0; border-radius:12px; padding:11px 14px; color:#6B1D2B;
  font-size:14px; line-height:1.8; margin-top:10px;}

/* ---------- evidence ---------- */
.ev{display:flex; gap:14px; align-items:center;}
.rank{flex:0 0 38px; height:38px; border-radius:50%; background:linear-gradient(135deg,#3B4BA8,#5B6CD6); color:#fff;
  display:flex; align-items:center; justify-content:center; font-weight:700;}
.ev-body{flex:1;}
.ev-title{font-weight:600; font-size:14.5px; color:var(--ink);}
.meter{height:8px; background:#E8ECF8; border-radius:999px; overflow:hidden; margin-top:7px;}
.meter i{display:block; height:100%; background:linear-gradient(90deg,#5B6CD6,#10B981); border-radius:999px;}
.fulltext{line-height:1.95; font-size:15px; white-space:pre-wrap; color:var(--ink);}

/* ---------- results tab ---------- */
.kpis{display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin-bottom:16px;}
.kpi{background:linear-gradient(160deg,#fff,#F3F6FF); border:1px solid var(--line); border-radius:16px; padding:16px 18px;
  box-shadow:0 10px 22px -18px rgba(27,36,64,.5);}
.kpi small{color:var(--muted); font-size:12.5px;} .kpi b{display:block; font-size:26px; color:var(--indigo); margin:2px 0;}
.kpi b.sm{font-size:21px; padding:5px 0;}
.kpi em{font-style:normal; font-size:12px; color:var(--emerald-d); font-weight:600;}
@media (max-width:900px){ .kpis{grid-template-columns:repeat(2,1fr);} }
.rowbar{display:grid; grid-template-columns:210px 1fr 70px; gap:12px; align-items:center; margin:9px 0; font-size:14px;}
.rowbar.narrow{grid-template-columns:170px 1fr 64px;}
.track{height:14px; background:#E8ECF8; border-radius:999px; overflow:hidden;}
.track i{display:block; height:100%; border-radius:999px; background:linear-gradient(90deg,#5B6CD6,#3B4BA8);}
.track i.g{background:linear-gradient(90deg,#34D399,#10B981);} .track i.r{background:linear-gradient(90deg,#FB7185,#E11D48);}
table.t{width:100%; border-collapse:separate; border-spacing:0; font-size:14px; overflow:hidden; border-radius:14px; border:1px solid var(--line);}
table.t th{background:#EEF1FD; color:var(--indigo); text-align:left; padding:11px 14px; font-size:13px;}
table.t td{padding:10px 14px; border-top:1px solid var(--line); background:#fff; color:var(--ink); vertical-align:middle;}
table.t tr.champ td{background:#F0FDF7; font-weight:600;}
table.t .mini{display:inline-block; vertical-align:middle; width:70px; height:8px; background:#E8ECF8; border-radius:99px; margin-right:8px; overflow:hidden;}
table.t .mini i{display:block; height:100%; background:#5B6CD6;}
table.t tr.cb .mini i{background:#FB7185;} table.t tr.champ .mini i{background:#10B981;}
@media (max-width:900px){ .rowbar{grid-template-columns:130px 1fr 56px;} }

/* ---------- pipeline ---------- */
.flow{display:grid; grid-template-columns:repeat(5,1fr); gap:26px; margin:6px 0 4px;}
.step{background:#fff; border:1px solid var(--line); border-top:4px solid var(--indigo2); border-radius:14px;
  padding:12px 14px; font-size:13.5px; color:var(--ink); position:relative; line-height:1.6;}
.step:not(:last-child)::after{content:"➜"; position:absolute; right:-22px; top:50%; transform:translateY(-50%);
  color:var(--indigo2); font-weight:700; font-size:18px;}
.step b{display:block; color:var(--indigo); margin-bottom:3px; font-size:14px;}
.step.goldc{border-top-color:var(--gold);} .step.green{border-top-color:var(--emerald);}
@media (max-width:900px){ .flow{grid-template-columns:1fr;} .step::after{display:none;} }
.status{display:inline-block; margin:4px 8px 0 0;}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def H(markup):
    """Render an HTML snippet (whitespace collapsed so Markdown never treats it as a code block)."""
    markup = re.sub(r"\s*\n\s*", " ", markup).strip().replace("$", "&#36;")
    st.markdown(markup, unsafe_allow_html=True)


def esc(s):
    return html.escape(str(s))


def pct(x):
    return f"{x:.2f}%"


# =============================================================================
# 3. ENGINE (cached)
# =============================================================================
@st.cache_resource(show_spinner="করপাস ও সার্চ ইনডেক্স লোড হচ্ছে…")
def get_engine():
    return LegalEngine(BASE_DIR)


@st.cache_data(show_spinner=False)
def cached_self_check(sce: bool):
    return get_engine().self_check(sce=sce)


try:
    eng = get_engine()
except FileNotFoundError:
    st.error("Data ফোল্ডারে `bdlegalrag_corpus_v1.json` পাওয়া যায়নি। প্রজেক্ট ফোল্ডারের গঠন ঠিক আছে কিনা দেখুন।")
    st.stop()

gold_df = eng.gold
gold_by_id = {str(r["qa_id"]): r for _, r in gold_df.iterrows()} if not gold_df.empty else {}
sample_ids = [q for q in SAMPLE_IDS if q in gold_by_id]


def short_act(title, n=46):
    t = re.sub(r"\s+", " ", title)
    return t if len(t) <= n else t[: n - 1] + "…"


# =============================================================================
# 4. HEADER
# =============================================================================
total_tokens = eng.meta.get("total_tokens", 183635)
n_gold = len(gold_df) if not gold_df.empty else 180
H(f"""
<div class="hero">
  <div class="scale">⚖️</div>
  <div class="hero-kicker">Daffodil International University · Software Engineering (Data Science)</div>
  <div class="hero-title">LexBanglaRAG — বাংলা আইনি সহায়তাকারী AI</div>
  <p class="hero-sub">Evidence-Grounded Retrieval-Augmented Generation for Bengali Statutory Question Answering and Hallucination Analysis</p>
  <span class="chip">🏛️ {len(eng.acts)}টি সংসদীয় আইন</span>
  <span class="chip">📜 {len(eng.sections):,}টি ধারা</span>
  <span class="chip">🎯 BGE-M3 + Statutory Context Enrichment</span>
  <span class="chip">🤖 Qwen2.5-14B (4-bit NF4)</span>
  <span class="chip">🖥️ একক 16GB T4 GPU</span>
</div>
<div class="stats">
  <div class="stat"><b>{len(eng.acts)}</b><span>সংসদীয় আইন (1985–2025)</span></div>
  <div class="stat"><b>{len(eng.sections):,}</b><span>আইনি ধারা · {total_tokens:,} টোকেন</span></div>
  <div class="stat"><b>{n_gold}</b><span>BDLegal-GoldQA প্রশ্ন</span></div>
  <div class="stat"><b>{THESIS['retrieval'][-1][1]:.4f}</b><span>Retrieval MRR (BGE-M3 + SCE)</span></div>
</div>
""")

# =============================================================================
# 5. SIDEBAR
# =============================================================================
with st.sidebar:
    H('<div style="font-size:20px;font-weight:700;color:#3B4BA8;margin:2px 0 2px">⚖️ LexBanglaRAG</div>'
      '<div class="muted" style="margin-bottom:10px">ইন্টারঅ্যাক্টিভ ডেমো কনসোল</div>')
    st.markdown("##### 🔍 রিট্রিভাল সেটিংস")
    top_k = st.slider("Top-k প্রমাণ (ধারা)", 1, 5, 3)
    use_sce = st.toggle(
        "Statutory Context Enrichment (SCE)", value=True,
        help="প্রতিটি ধারার আগে আইনের নাম, সন ও ধারা নম্বর যুক্ত করে সার্চ করা হয়। বন্ধ করলে ফলাফল কমে যায় — ডেমোতেই তুলনা করা যায়।")
    backend = "lexical"
    if eng.dense_ready:
        pick = st.selectbox("Retriever", ["Lexical (BM25 · char 4-gram)", "BGE-M3 dense (embeddings)"])
        backend = "dense" if pick.startswith("BGE") else "lexical"
    elif eng.dense_error:
        st.warning(f"Dense embeddings লোড হয়নি: {eng.dense_error}")

    st.markdown("##### 🧪 প্রেজেন্টেশন")
    show_compare = st.toggle("Grounding তুলনা (Closed-book)", value=True,
                             help="প্রমাণসহ উত্তর বনাম প্রমাণ ছাড়া সাধারণ LLM — থিসিসের পরিমাপ করা ফলাফলসহ")
    H("""
    <div class="card" style="padding:14px 16px;margin-top:14px">
      <div class="sec-title" style="margin-top:0">থিসিস পাইপলাইন</div>
      <div style="font-size:13px;line-height:1.7">Retriever: <b>BGE-M3 dense + SCE</b><br>
      Generator: <b>Qwen2.5-14B-Instruct</b> (4-bit NF4)<br>Hardware: <b>16GB T4</b> (Colab/Kaggle)</div>
      <div class="sec-title">এই ডেমো</div>
      <div style="font-size:13px;line-height:1.7">ল্যাপটপে চলে, ইন্টারনেট লাগে না। উত্তর = ধারার প্রাসঙ্গিক অংশ হুবহু (extractive)।
      বিস্তারিত “পদ্ধতি ও ডেমো” ট্যাবে।</div>
    </div>
    <div class="muted" style="line-height:1.6;margin-top:6px">সফটওয়্যার ইঞ্জিনিয়ারিং বিভাগ (Data Science Major)<br>ড্যাফোডিল ইন্টারন্যাশনাল ইউনিভার্সিটি · ২০২৬</div>
    """)

# =============================================================================
# 6. TABS
# =============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    ["🔍 আইনি প্রশ্নোত্তর", "📊 গবেষণা ফলাফল", "📜 করপাস এক্সপ্লোরার", "🏗️ পদ্ধতি ও ডেমো"])

# -----------------------------------------------------------------------------
# TAB 1  -  Q&A
# -----------------------------------------------------------------------------
with tab1:
    with st.expander("🏛️ কোন কোন বিষয়ে প্রশ্ন করা যাবে? (৪৯টি আইনের পরিধি)", expanded=False):
        H("""
        <div class="scope">
          <div><b>👷 শ্রম ও কর্মক্ষেত্র</b>বাংলাদেশ শ্রম আইন ২০০৬ (ছাঁটাই, লে-অফ, ক্ষতিপূরণ, ছুটি) · ইপিজেড শ্রম আইন ২০১৯ · সড়ক পরিবহন শ্রমিক কল্যাণ তহবিল</div>
          <div><b>🛡️ নারী, শিশু ও পরিবার</b>শিশু আইন ২০১৩ · শিশু দিবাযত্ন কেন্দ্র আইন ২০২১ · যৌতুক নিরোধ ২০১৮ · বাল্যবিবাহ নিরোধ ২০১৭ · পারিবারিক আদালত আইন ২০২৩</div>
          <div><b>🏡 ভূমি ও সম্পত্তি</b>স্থাবর সম্পত্তি অধিগ্রহণ ও হুকুমদখল আইন ২০১৭ · ভূমি সংস্কার আইন ২০২৩ · যমুনা ও পদ্মা সেতু ভূমি অধিগ্রহণ আইন</div>
          <div><b>⚖️ জননিরাপত্তা ও নাগরিক সুরক্ষা</b>এসিড অপরাধ দমন · আইন-শৃঙ্খলা বিঘ্নকারী অপরাধ (দ্রুত বিচার) · পারিবারিক সহিংসতা (প্রতিরোধ ও সুরক্ষা)</div>
          <div class="out"><b>⚠️ কভারের বাইরে</b>সাধারণ ফৌজদারি অপরাধ (খুন, চুরি), ট্রাফিক/লাইসেন্স, প্রাণিকল্যাণ, মাদক, সাইবার অপরাধ। এসব প্রশ্নে সিস্টেম মনগড়া উত্তর না দিয়ে <b style="display:inline">বিরত থাকে (Appropriate Abstention)</b>।</div>
        </div>
        """)

    st.session_state.setdefault("query_text", "")
    st.session_state.setdefault("sample_sel", "")

    def _pick_sample():
        qid = st.session_state.get("sample_sel", "")
        if qid:
            st.session_state.query_text = str(gold_by_id[qid]["question"])
            st.session_state.auto_run = True

    def _random_question():
        if not gold_df.empty:
            row = gold_df.sample(1, random_state=random.randint(0, 10**6)).iloc[0]
            st.session_state.query_text = str(row["question"])
            st.session_state.sample_sel = ""
            st.session_state.auto_run = True

    c1, c2 = st.columns([3.4, 1])
    with c1:
        st.selectbox(
            "📌 বেঞ্চমার্ক নমুনা প্রশ্ন (BDLegal-GoldQA-180 থেকে)",
            [""] + sample_ids, key="sample_sel", on_change=_pick_sample,
            format_func=lambda q: "— নিজের প্রশ্ন লিখুন, অথবা একটি নমুনা বাছুন —" if not q
            else f"{short_act(str(gold_by_id[q]['act_title']), 34)}  ·  {str(gold_by_id[q]['question'])[:52]}…")
    with c2:
        st.write("")
        st.write("")
        st.button("🎲 র‍্যান্ডম বেঞ্চমার্ক প্রশ্ন", on_click=_random_question)

    st.text_area("✍️ আপনার প্রশ্ন (বাংলায়)", key="query_text", height=92,
                 placeholder="যেমন: পারিবারিক আদালতে কী কী বিষয় নিয়ে মামলা করা যায়?")
    go = st.button("🚀 আইনি অনুসন্ধান করুন", type="primary")

    if go or st.session_state.pop("auto_run", False):
        st.session_state.active_query = st.session_state.get("query_text", "").strip()

    query = st.session_state.get("active_query", "")

    if go and not query:
        st.warning("অনুগ্রহ করে একটি আইনি প্রশ্ন লিখুন বা নমুনা বাছুন।")
    elif query:
        with st.spinner("প্রাসঙ্গিক আইনি ধারা খোঁজা হচ্ছে…"):
            res = eng.search(query, k=top_k, sce=use_sce, backend=backend)
            abstain = eng.should_abstain(query, res)
            gold_row = eng.match_gold(query)
        index_for_idf = eng.index_sce if use_sce else eng.index_raw

        H(f'<div class="muted" style="margin:6px 0 10px">🔎 প্রশ্ন: <b style="color:#1B2440">{esc(query)}</b></div>')

        if abstain:
            H("""
            <div class="card abst">
              <h4>🛑 প্রাসঙ্গিক আইনি প্রমাণ পাওয়া যায়নি — সিস্টেম উত্তর দিতে বিরত থাকছে</h4>
              <div style="line-height:1.8">প্রশ্নটি এই ফ্রেমওয়ার্কের <b>৪৯টি সংসদীয় আইনের</b> আওতার বাইরে বলে মনে হচ্ছে, অথবা করপাসে যথেষ্ট সমর্থনকারী ধারা মেলেনি।
              সাধারণ LLM এ ক্ষেত্রে বানিয়ে ধারা নম্বর বলে দেয় (hallucination); LexBanglaRAG প্রমাণ না থাকলে
              <b>Appropriate Abstention (AA)</b> বেছে নেয়।</div>
              <div class="note">💡 শ্রম, ইপিজেড, শিশু আইন, যৌতুক, বাল্যবিবাহ, পারিবারিক আদালত বা জমি অধিগ্রহণ নিয়ে প্রশ্ন করে দেখুন।</div>
            </div>
            """)
        else:
            top_rank, top_score, top_idx = res["hits"][0]
            sec = eng.sections[top_idx]
            lvl, lvl_bn = eng.confidence_label(res["confidence"], res["backend"])
            clauses, extracted = eng.key_clauses(query, sec["text"], index_for_idf)
            clause_html = "".join(f'<div class="clause">{eng.highlight(query, c)}</div>' for c in clauses)
            pill_cls = {"high": "pill-ok", "mid": "pill-info", "low": "pill-warn"}[lvl]
            low_note = ""
            if lvl == "low":
                low_note = ('<div class="note" style="border-top:0;margin-top:2px;color:#92400E">⚠️ রিট্রিভাল কনফিডেন্স কম — '
                            'নিচের প্রমাণ-তালিকা মিলিয়ে দেখুন।</div>')

            cite = (f'<div class="cite"><span class="tag tag-act">📌 {esc(sec["act"])}</span>'
                    f'<span class="tag tag-sec">ধারা {esc(bn_digits(sec["no"]))}</span>'
                    f'<span class="pill {pill_cls}">রিট্রিভাল কনফিডেন্স: {lvl_bn}</span></div>')

            mo = eng.model_outputs.get(str(gold_row["qa_id"])) if gold_row is not None else None
            generated = ""
            if mo is not None and isinstance(mo.get("rag_answer"), str) and mo["rag_answer"].strip():
                generated = ('<div class="sec-title">🤖 Qwen2.5-14B + LexBanglaRAG উত্তর (অফলাইন রান)</div>'
                             f'<div class="gen">{esc(mo["rag_answer"]).replace(chr(10), "<br>")}</div>')

            answer_card = f"""
            <div class="card ans {'low' if lvl == 'low' else ''}">
              <h4>🛡️ LexBanglaRAG — প্রমাণভিত্তিক উত্তর</h4>
              {cite}{low_note}{generated}
              <div class="sec-title">📖 সংবিধিবদ্ধ ধারার প্রাসঙ্গিক অংশ{' (সংক্ষেপিত)' if extracted else ''}</div>
              {clause_html}
              <div class="note">উপরের অংশ গেজেটের ধারা থেকে হুবহু নেওয়া — কোনো শব্দ বানানো হয়নি।
              হলুদ চিহ্নিত শব্দগুলো আপনার প্রশ্নের সাথে মিলেছে।</div>
            </div>
            """

            if show_compare:
                cl, cr = st.columns(2)
                with cl:
                    H(answer_card)
                with cr:
                    cb = None
                    if mo is not None and isinstance(mo.get("closed_book_answer"), str) and mo["closed_book_answer"].strip():
                        cb = mo["closed_book_answer"]
                    fab = THESIS["fabrication"]
                    ss = THESIS["strict_section"]
                    if cb:
                        body = ('<div class="sec-title" style="color:#9F1239">🤖 Qwen2.5 Closed-book আউটপুট (অফলাইন রান)</div>'
                                f'<div class="gen" style="background:#FFF5F6;border-color:#F5B5C0">{esc(cb).replace(chr(10), "<br>")}</div>')
                    else:
                        body = (
                            '<div class="sec-title" style="color:#9F1239">থিসিসে পরিমাপ করা ফলাফল (১৮০ প্রশ্ন)</div>'
                            f'<div class="rowbar narrow"><span>Pure fabrication<br><span class="muted">closed-book</span></span>'
                            f'<div class="track"><i class="r" style="width:{fab["closed_book"]}%"></i></div><b>{pct(fab["closed_book"])}</b></div>'
                            f'<div class="rowbar narrow"><span>Pure fabrication<br><span class="muted">LexBanglaRAG</span></span>'
                            f'<div class="track"><i class="g" style="width:{fab["rag"]}%"></i></div><b>{pct(fab["rag"])}</b></div>'
                            f'<div class="rowbar narrow"><span>সঠিক ধারা নং (strict)<br><span class="muted">closed-book 14B</span></span>'
                            f'<div class="track"><i class="r" style="width:{ss["closed_book_14b"]}%"></i></div><b>{pct(ss["closed_book_14b"])}</b></div>'
                            f'<div class="rowbar narrow"><span>সঠিক ধারা নং (strict)<br><span class="muted">LexBanglaRAG 14B</span></span>'
                            f'<div class="track"><i class="g" style="width:{ss["rag_14b"]}%"></i></div><b>{pct(ss["rag_14b"])}</b></div>'
                            '<div class="example"><b>উদাহরণ (হাতে লেখা চিত্র — মডেলের আসল আউটপুট নয়):</b><br>'
                            '“এই ক্ষেত্রে শ্রম আইন ২০০৬-এর ধারা ১৯০ প্রযোজ্য।” — প্রমাণ ছাড়া মডেল আত্মবিশ্বাসের সাথে ভুল ধারা নম্বর বলে ফেলতে পারে।</div>')
                    H(f"""
                    <div class="card bad">
                      <h4>❌ Closed-book LLM (প্রমাণ ছাড়া)</h4>
                      <div class="muted">কোনো আইনি প্রমাণ না দিয়ে শুধু মডেলের মুখস্থ জ্ঞান থেকে উত্তর</div>
                      {body}
                    </div>
                    """)
            else:
                H(answer_card)

            # ---- benchmark reference panel
            if gold_row is not None:
                gi = eng.gold_section_idx(gold_row)
                hit_ids = [h[2] for h in res["hits"]]
                if res["backend"] == "dense":
                    rk = hit_ids.index(gi) + 1 if gi in hit_ids else None
                else:
                    rk = eng.rank_of(query, gi, sce=use_sce) if gi is not None else None
                if rk == 1:
                    chk = '<span class="pill pill-ok">✅ সঠিক ধারা Rank #1-এ পাওয়া গেছে</span>'
                elif rk and rk <= top_k:
                    chk = f'<span class="pill pill-ok">✅ সঠিক ধারা Rank #{rk}-এ পাওয়া গেছে (Top-{top_k}-এর ভেতরে)</span>'
                elif rk:
                    chk = f'<span class="pill pill-warn">⚠️ সঠিক ধারা Rank #{rk}-এ — Top-{top_k}-এর বাইরে</span>'
                else:
                    chk = '<span class="pill pill-bad">❌ সঠিক ধারা Top-k-এ নেই</span>'
                H(f"""
                <div class="card gold">
                  <h4>🎯 বেঞ্চমার্ক রেফারেন্স (BDLegal-GoldQA)</h4>
                  <div class="muted">এই প্রশ্নটি গোল্ড সেটের — নিচের উত্তর শুধু তুলনার জন্য; রিট্রিভালে এটি ব্যবহার করা হয়নি।</div>
                  <div class="cite" style="margin-top:10px"><span class="tag tag-act">{esc(gold_row['act_title'])}</span>
                  <span class="tag tag-sec">ধারা {esc(bn_digits(gold_row['section_number']))}</span>{chk}</div>
                  <div class="gen">{esc(gold_row['final_answer'])}</div>
                </div>
                """)

            # ---- evidence
            st.markdown("##### 📚 প্রাসঙ্গিক আইনি প্রমাণ (Retrieved Evidence)")
            for rank, score, idx in res["hits"]:
                s = eng.sections[idx]
                rel = max(4, min(100, int(round(100 * score / top_score)))) if top_score else 0
                H(f"""
                <div class="card" style="padding:14px 18px;margin-bottom:8px">
                  <div class="ev"><div class="rank">{rank}</div>
                  <div class="ev-body"><div class="ev-title">{esc(s['act'])} — ধারা {esc(bn_digits(s['no']))}</div>
                  <div class="meter"><i style="width:{rel}%"></i></div>
                  <div class="muted" style="margin-top:4px">শীর্ষ ফলাফলের তুলনায় প্রাসঙ্গিকতা {rel}% · সন {esc(bn_digits(s['year']))}</div></div></div>
                </div>
                """)
                with st.expander("পূর্ণ আইনি টেক্সট দেখুন", expanded=False):
                    H(f'<div class="fulltext">{eng.highlight(query, s["text"])}</div>')
    else:
        H("""
        <div class="card" style="text-align:center;padding:34px 20px">
          <div style="font-size:42px">⚖️</div>
          <div style="font-size:18px;font-weight:600;margin:6px 0 4px">একটি প্রশ্ন বেছে নিন বা নিজে লিখুন</div>
          <div class="muted">উপরের মেনু থেকে বেঞ্চমার্ক নমুনা বাছুন, কিংবা “র‍্যান্ডম বেঞ্চমার্ক প্রশ্ন” চাপুন</div>
        </div>
        """)

# -----------------------------------------------------------------------------
# TAB 2  -  RESULTS
# -----------------------------------------------------------------------------
with tab2:
    g14 = THESIS["generation"][-1]
    fab = THESIS["fabrication"]
    H(f"""
    <div class="kpis">
      <div class="kpi"><small>Retrieval MRR (BGE-M3 + SCE)</small><b>{THESIS['retrieval'][-1][1]:.4f}</b><em>Recall@5 {pct(THESIS['recall']['R@5'])}</em></div>
      <div class="kpi"><small>Act citation (Qwen2.5-14B + RAG)</small><b>{pct(g14[2])}</b><em>100 / 180 প্রশ্ন</em></div>
      <div class="kpi"><small>Strict section citation</small><b>{pct(g14[3])}</b><em>closed-book: {pct(THESIS['strict_section']['closed_book_14b'])}</em></div>
      <div class="kpi"><small>Pure fabrication</small><b class="sm">{pct(fab['closed_book'])} → {pct(fab['rag'])}</b><em>প্রমাণ যুক্ত করার ফলে হ্রাস</em></div>
    </div>
    """)

    st.markdown("#### 🎯 ১. রিট্রিভাল মান (MRR, ১৮০ গোল্ড প্রশ্ন)")
    rows = ""
    for i, (label, v) in enumerate(THESIS["retrieval"]):
        cls = "g" if i == len(THESIS["retrieval"]) - 1 else ""
        rows += (f'<div class="rowbar"><span>{esc(label)}</span><div class="track"><i class="{cls}" style="width:{v*100:.1f}%"></i></div>'
                 f'<b>{v:.4f}</b></div>')
    H(f'<div class="card">{rows}<div class="note">BGE-M3 + SCE: Recall@1 {pct(THESIS["recall"]["R@1"])} · '
      f'Recall@5 {pct(THESIS["recall"]["R@5"])} · Recall@20 {pct(THESIS["recall"]["R@20"])}</div></div>')

    st.markdown("#### 🧠 ২. জেনারেশন মান — মডেল ও কনফিগারেশন তুলনা")
    trs = ""
    for name, prec, act_v, sec_v, f1, champ, closed in THESIS["generation"]:
        cls = "champ" if champ else ("cb" if closed else "")
        trs += (f'<tr class="{cls}"><td>{esc(name)}{" 🏆" if champ else ""}</td><td>{prec}</td>'
                f'<td><span class="mini"><i style="width:{act_v}%"></i></span>{pct(act_v)}</td>'
                f'<td><span class="mini"><i style="width:{sec_v}%"></i></span>{pct(sec_v)}</td>'
                f'<td>{f1:.4f}</td></tr>')
    H(f"""
    <div class="card" style="padding:12px">
      <table class="t"><tr><th>কনফিগারেশন</th><th>Precision</th><th>Act citation</th><th>Section citation</th><th>Token F1</th></tr>{trs}</table>
      <div class="note">Closed-book = প্রমাণ ছাড়া মডেল · সব ফলাফল ১৮০টি গোল্ড প্রশ্নের ওপর।</div>
    </div>
    """)

    st.markdown("#### 🧪 ৩. Hallucination হ্রাস")
    H(f"""
    <div class="card">
      <div class="rowbar"><span>Closed-book LLM</span><div class="track"><i class="r" style="width:{fab['closed_book']}%"></i></div><b>{pct(fab['closed_book'])}</b></div>
      <div class="rowbar"><span>LexBanglaRAG (14B)</span><div class="track"><i class="g" style="width:{fab['rag']}%"></i></div><b>{pct(fab['rag'])}</b></div>
      <div class="note">Pure fabrication = সম্পূর্ণ বানানো আইন/ধারা উদ্ধৃতি। McNemar χ² = 55.36 (Act), 90.09 (strict section)।
      মনে রাখুন: প্রমাণ যুক্ত করলেও fabrication শূন্য হয়নি — এটি থিসিসের সৎ সীমাবদ্ধতা।</div>
    </div>
    """)
    H('<div class="muted">📎 সংখ্যাগুলো থিসিসের Colab/Kaggle T4 এক্সপেরিমেন্ট (নোটবুক ০৪–০৭) থেকে। এই ডেমো অ্যাপ নিজে মডেল ট্রেন/ইনফারেন্স চালায় না।</div>')

# -----------------------------------------------------------------------------
# TAB 3  -  CORPUS EXPLORER
# -----------------------------------------------------------------------------
with tab3:
    H(f'<div class="card" style="padding:14px 20px"><b>{len(eng.acts)}টি আইন</b> · <b>{len(eng.sections):,}টি ধারা</b> · '
      f'<b>{total_tokens:,}</b> টোকেন · বছর 1985–2025 · উৎস: BLAD (repealed আইন বাদ, শুধু বাংলা)</div>')
    labels = [f"{a['title']}  ({bn_digits(a['year'])})" for a in eng.acts]
    ca, cb_ = st.columns([2.2, 1.4])
    with ca:
        pick_i = st.selectbox("আইন নির্বাচন করুন", range(len(eng.acts)), format_func=lambda i: labels[i])
    with cb_:
        needle = st.text_input("🔎 ধারার ভেতরে খুঁজুন", placeholder="যেমন: ক্ষতিপূরণ")
    act = eng.acts[pick_i]
    act_secs = [s for s in eng.sections if s["act"] == act["title"]]
    H(f'<span class="tag tag-act">আইন নং {esc(bn_digits(act["no"]))}</span> <span class="tag tag-sec">সন {esc(bn_digits(act["year"]))}</span> '
      f'<span class="tag tag-sec">{len(act_secs)}টি ধারা</span>')
    if needle.strip():
        nn = norm(needle.strip())
        act_secs = [s for s in act_secs if nn in norm(s["text"])]
        st.caption(f"“{needle}” পাওয়া গেছে {len(act_secs)}টি ধারায়")
    for s in act_secs[:60]:
        with st.expander(f"ধারা {bn_digits(s['no'])}  ·  {s['text'][:70].strip()}…"):
            body = eng.highlight(needle, s["text"]) if needle.strip() else esc(s["text"])
            H(f'<div class="fulltext">{body}</div>')
    if len(act_secs) > 60:
        st.caption(f"প্রথম ৬০টি ধারা দেখানো হয়েছে (মোট {len(act_secs)}টি) — খুঁজে সংকীর্ণ করুন।")

# -----------------------------------------------------------------------------
# TAB 4  -  METHOD & DEMO HONESTY
# -----------------------------------------------------------------------------
with tab4:
    st.markdown("#### 🏗️ LexBanglaRAG পাইপলাইন")
    H("""
    <div class="card"><div class="flow">
      <div class="step"><b>১ · প্রশ্ন</b>নাগরিকের কথ্য বাংলা প্রশ্ন</div>
      <div class="step goldc"><b>২ · SCE</b>প্রতিটি ধারার আগে আইন + সন + ধারা নং যুক্ত করে এমবেড করা হয়</div>
      <div class="step"><b>৩ · BGE-M3 Retrieval</b>dense সার্চে Top-k ধারা</div>
      <div class="step"><b>৪ · Grounded Prompt</b>প্রমাণ + প্রশ্ন একসাথে LLM-এ</div>
      <div class="step green"><b>৫ · উত্তর / Abstention</b>Qwen2.5 উত্তর দেয়; প্রমাণ না থাকলে বিরত থাকে</div>
    </div></div>
    """)

    st.markdown("#### 🖥️ থিসিস সিস্টেম বনাম এই ডেমো")
    chk_on = cached_self_check(True)
    chk_off = cached_self_check(False)
    if chk_on:
        demo_ret = (f"BM25 (character 4-gram) + SCE<br><span class='muted'>১৮০ গোল্ড প্রশ্নে পরিমাপ: MRR {chk_on['mrr']:.3f} · "
                    f"R@1 {chk_on['r1']*100:.1f}% · R@5 {chk_on['r5']*100:.1f}% · R@20 {chk_on['r20']*100:.1f}%</span>")
    else:
        demo_ret = "BM25 (character 4-gram) + SCE"
    H(f"""
    <div class="card" style="padding:12px">
    <table class="t">
      <tr><th style="width:18%"></th><th style="width:41%">থিসিস পাইপলাইন (অফলাইন, Colab/Kaggle T4)</th><th>এই লাইভ ডেমো (ল্যাপটপ)</th></tr>
      <tr><td><b>Retriever</b></td><td>BGE-M3 dense + SCE<br><span class="muted">MRR {THESIS['retrieval'][-1][1]:.4f} · R@5 {pct(THESIS['recall']['R@5'])}</span></td><td>{demo_ret}</td></tr>
      <tr><td><b>উত্তর তৈরি</b></td><td>Qwen2.5-14B-Instruct (4-bit NF4) — প্রমাণসহ প্রম্পটে</td><td>ধারার প্রাসঙ্গিক অংশ হুবহু (extractive); রানটাইমে LLM নেই</td></tr>
      <tr><td><b>Abstention</b></td><td>থিসিসের grounding/abstention নিয়ম</td><td>আওতাবহির্ভূত বিষয়ের কীওয়ার্ড + কম কনফিডেন্স কাট-অফ</td></tr>
      <tr><td><b>চলে কোথায়</b></td><td>16GB T4 GPU, ইন্টারনেট দরকার</td><td>যেকোনো ল্যাপটপ (CPU), ইন্টারনেট ছাড়াই</td></tr>
    </table></div>
    """)
    if chk_on and chk_off:
        H(f'<div class="card" style="padding:14px 20px">🔬 <b>SCE-এর প্রভাব (এই ডেমোর retriever-এ, ১৮০ প্রশ্ন):</b> '
          f'MRR {chk_off["mrr"]:.3f} (SCE বন্ধ) → <b>{chk_on["mrr"]:.3f}</b> (SCE চালু); '
          f'Recall@5 {chk_off["r5"]*100:.1f}% → <b>{chk_on["r5"]*100:.1f}%</b>। থিসিসের দাবির সাথে একই দিকে — ধারার আগে আইনের মেটাডেটা যুক্ত করলে রিট্রিভাল ভালো হয়।</div>')

    def _ok(b):
        return '<span class="pill pill-ok">পাওয়া গেছে</span>' if b else '<span class="pill pill-warn">নেই (ঐচ্ছিক)</span>'

    H(f"""
    <div class="card" style="padding:14px 20px">
      <div class="sec-title" style="margin-top:0">ঐচ্ছিক ফাইল (থাকলে ডেমো স্বয়ংক্রিয়ভাবে ব্যবহার করে)</div>
      <span class="status">Data/model_outputs.csv {_ok(bool(eng.model_outputs))}</span>
      <span class="status">Data/sce_embeddings.npy {_ok(eng.dense_ready)}</span>
      <div class="muted" style="margin-top:8px">model_outputs.csv থাকলে বেঞ্চমার্ক প্রশ্নে আসল Qwen আউটপুট (RAG ও closed-book) দেখায়। sce_embeddings.npy থাকলে সাইডবারে BGE-M3 dense retriever বেছে নেওয়া যায়।</div>
    </div>
    """)
