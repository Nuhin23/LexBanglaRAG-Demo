"""
LexBanglaRAG demo engine
------------------------
Retrieval + grounded answer composition for the interactive demo.

What this module really does (so you can describe it honestly in the defence):
  * Lexical retriever: BM25 over character 4-grams (handles Bengali suffixes well),
    with optional Statutory Context Enrichment (SCE = Act title + year + section no.
    prepended to every section before indexing).
  * Optional dense retriever: if Data/sce_embeddings.npy exists (BGE-M3 embeddings of
    the SCE-enriched sections, same order as the corpus) the demo can use real BGE-M3.
  * Answer = the most relevant clauses of the retrieved statute (extractive, verbatim).
  * Benchmark questions are only *recognised* to show the gold answer for comparison;
    the gold answer is never used for retrieval.
"""
import collections
import html
import json
import math
import os
import re
import unicodedata

import pandas as pd

# ------------------------------------------------------------------ text utils
_BN_TO_EN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_EN_TO_BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")

STOPWORDS = set(
    """কি কী কেন কীভাবে হলে যদি কোনো তাহলে কত বা ও এবং এর কে হবে আছে করা যায় দিতে করে না হয়
    থাকলে কোন হতে পারে পাবে জন্য একটি একটা দিয়ে থেকে কীসে বলতে আসলে এখন ওই এই আমার আমাকে আমি তার
    তবে সে যে তো কিন্তু তাই হলো হয়ে হচ্ছে নিয়ে সব সকল কোথায় কখন কার কাকে কিছু বেশি পর পরে আগে
    মধ্যে ভাবে মতো সাথে ছাড়া তারা তাদের তিনি তাকে সেই এক দুই বলে করতে করবে করেন হন হবেন""".split()
)

_SUFFIXES = sorted(
    ["গুলোকে", "গুলিকে", "গুলোর", "গুলির", "গুলোতে", "গুলো", "গুলি", "দেরকে", "দের", "েরা", "গণ",
     "রা", "কে", "ের", "র", "তে", "েতে", "য়", "ে", "টি", "টা", "টির", "টার", "খানা", "ও", "ই"],
    key=len, reverse=True,
)

# Topics that the 49-Act corpus deliberately does NOT cover (used only together with a
# low retrieval confidence, so in-scope questions that merely mention e.g. "হত্যা" still work)
OUT_OF_SCOPE_PATTERNS = [
    r"কুকুর", r"বিড়াল", r"গরু", r"ছাগল", r"পশু", r"প্রাণী", r"প্রাণিকল্যাণ",
    r"খুন", r"হত্যা", r"ধর্ষণ", r"ডাকাতি", r"পেনাল\s*কোড", r"দণ্ডবিধি\s*1860",
    r"ড্রাইভিং\s*লাইসেন্স", r"হেলমেট", r"ট্রাফিক", r"বিআরটিএ",
    r"মাদক", r"ইয়াবা", r"ফেনসিডিল", r"হেরোইন", r"সাইবার", r"হ্যাকিং", r"ফেসবুক",
]


def norm(text):
    t = unicodedata.normalize("NFC", str(text)).translate(_BN_TO_EN).lower()
    return t.replace("\u200c", "").replace("\u200d", "")


def bn_digits(value):
    return str(value).translate(_EN_TO_BN)


def tokens(text):
    return re.findall(r"[\u0980-\u09FF]+|[a-z0-9]+", norm(text))


def content_tokens(text):
    return [t for t in tokens(text) if t not in STOPWORDS and len(t) > 1]


def stem(word):
    if len(word) < 4:
        return word
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 2:
            return word[: -len(suf)]
    return word


def char_ngrams(text, n=4):
    grams = []
    for w in content_tokens(text):
        w = f"#{w}#"
        if len(w) <= n:
            grams.append(w)
        else:
            grams.extend(w[i:i + n] for i in range(len(w) - n + 1))
    return grams


# ------------------------------------------------------------------------ BM25
class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.doc_len = [len(d) for d in docs]
        self.avg_len = sum(self.doc_len) / max(self.n, 1)
        self.postings = collections.defaultdict(list)
        for i, d in enumerate(docs):
            for term, c in collections.Counter(d).items():
                self.postings[term].append((i, c))
        self.idf = {
            t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()
        }

    def score(self, query_terms):
        scores = collections.defaultdict(float)
        for t in set(query_terms):
            post = self.postings.get(t)
            if not post:
                continue
            idf = self.idf[t]
            for i, c in post:
                denom = c + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                scores[i] += idf * c * (self.k1 + 1) / denom
        return scores

    def max_possible(self, query_terms):
        """Best score a document could get if it contained every query term. Terms that never
        occur in the corpus count as maximally informative, so off-topic questions (many unseen
        words) get a low confidence instead of a deceptively high one."""
        unseen = math.log(1 + (self.n + 0.5) / 0.5)
        return sum(self.idf.get(t, unseen) * (self.k1 + 1) for t in set(query_terms)) or 1.0


# ------------------------------------------------------------------- data load
def find_data_dir(base_dir):
    for name in ("Data", "data"):
        p = os.path.join(base_dir, name)
        if os.path.isdir(p):
            return p
    return os.path.join(base_dir, "Data")


def load_corpus(data_dir):
    path = os.path.join(data_dir, "bdlegalrag_corpus_v1.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    sections = []
    acts = []
    for a in data.get("acts", []):
        title = str(a.get("act_title", "")).strip()
        acts.append({
            "title": title, "year": str(a.get("act_year", "")), "no": str(a.get("act_no", "")),
            "n_sections": len(a.get("sections", [])),
        })
        for s in a.get("sections", []):
            sections.append({
                "act": title,
                "year": str(a.get("act_year", "")),
                "act_no": str(a.get("act_no", "")),
                "no": str(s.get("section_number", "")).strip(),
                "text": str(s.get("section_text", "") or "").strip(),
            })
    return data.get("meta", {}), acts, sections


def load_gold(data_dir):
    path = os.path.join(data_dir, "gold_qa_set_v2.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def load_model_outputs(data_dir):
    """Optional: real model outputs exported from your Colab notebooks (06a / 07).
    Columns: qa_id, rag_answer, closed_book_answer (either answer column may be missing)."""
    path = os.path.join(data_dir, "model_outputs.csv")
    if not os.path.exists(path):
        return {}
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
        return {str(r["qa_id"]): r for _, r in df.iterrows()}
    except Exception:
        return {}


# ----------------------------------------------------------------- the engine
class LegalEngine:
    def __init__(self, base_dir):
        self.data_dir = find_data_dir(base_dir)
        self.meta, self.acts, self.sections = load_corpus(self.data_dir)
        self.gold = load_gold(self.data_dir)
        self.model_outputs = load_model_outputs(self.data_dir)

        def enriched(s):
            return f"{s['act']} {s['year']} {s['no']} {s['text']}"

        self.index_sce = BM25([char_ngrams(enriched(s)) for s in self.sections])
        self.index_raw = BM25([char_ngrams(s["text"]) for s in self.sections])

        self._sec_key = {(s["act"], norm(s["no"])): i for i, s in enumerate(self.sections)}
        self._gold_words = []
        if not self.gold.empty:
            for q in self.gold["question"]:
                self._gold_words.append(set(stem(w) for w in content_tokens(q)))

        # optional dense backend
        self.dense_ready = False
        self.dense_error = None
        self._dense_emb = None
        self._dense_model = None
        emb_path = os.path.join(self.data_dir, "sce_embeddings.npy")
        if os.path.exists(emb_path):
            try:
                import numpy as np
                emb = np.load(emb_path)
                if emb.shape[0] != len(self.sections):
                    raise ValueError(
                        f"embeddings rows ({emb.shape[0]}) != corpus sections ({len(self.sections)})")
                self._dense_emb = emb.astype("float32")
                self.dense_ready = True
            except Exception as exc:  # never break the demo because of the optional path
                self.dense_error = str(exc)

    # ------------------------------------------------------------ retrieval
    def _dense_scores(self, query):
        import numpy as np
        if self._dense_model is None:
            from sentence_transformers import SentenceTransformer
            self._dense_model = SentenceTransformer("BAAI/bge-m3")
        q = self._dense_model.encode([query], normalize_embeddings=True)[0].astype("float32")
        q = q / (np.linalg.norm(q) + 1e-9)
        emb = self._dense_emb
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        sims = emb @ q
        return {i: float(v) for i, v in enumerate(sims)}

    def search(self, query, k=3, sce=True, backend="lexical"):
        """Return dict(hits=[(rank, score, section_idx)], confidence=float, backend=str)."""
        if backend == "dense" and self.dense_ready:
            scores = self._dense_scores(query)
            order = sorted(scores, key=scores.get, reverse=True)[:k]
            top = scores[order[0]]
            # cosine similarity of BGE-M3 is already in 0..1 for related text
            conf = max(0.0, min(1.0, (top - 0.35) / 0.35))
            hits = [(r + 1, scores[i], i) for r, i in enumerate(order)]
            return {"hits": hits, "confidence": conf, "backend": "dense"}

        index = self.index_sce if sce else self.index_raw
        grams = char_ngrams(query)
        if not grams:
            return {"hits": [], "confidence": 0.0, "backend": "lexical"}
        scores = index.score(grams)
        if not scores:
            return {"hits": [], "confidence": 0.0, "backend": "lexical"}

        # explicit "ধারা 23" / "section 23" in the question -> gentle boost
        nq = norm(query)
        m = re.search(r"(?:ধারা|section)\s*([0-9]+[\u0980-\u09FFa-z]?)", nq)
        if m:
            wanted = m.group(1)
            top0 = max(scores.values())
            for i, s in enumerate(self.sections):
                if norm(s["no"]) == wanted and i in scores:
                    scores[i] += 0.25 * top0

        order = sorted(scores, key=scores.get, reverse=True)[:k]
        top = scores[order[0]]
        conf = top / index.max_possible(grams)
        hits = [(r + 1, scores[i], i) for r, i in enumerate(order)]
        return {"hits": hits, "confidence": conf, "backend": "lexical"}

    def rank_of(self, query, section_idx, sce=True):
        index = self.index_sce if sce else self.index_raw
        scores = index.score(char_ngrams(query))
        order = sorted(scores, key=scores.get, reverse=True)
        return order.index(section_idx) + 1 if section_idx in scores else None

    # -------------------------------------------------------- scope checking
    def looks_out_of_scope(self, query):
        nq = norm(query)
        return any(re.search(p, nq) for p in OUT_OF_SCOPE_PATTERNS)

    # confidence thresholds were calibrated on the 180 gold questions vs. off-topic
    # questions; lexical confidence cannot perfectly separate them, so low-confidence
    # answers are also flagged visibly in the UI instead of being presented as certain
    MIN_CONF = 0.10           # below this: abstain
    LOW_CONF_SCOPE = 0.25     # below this AND an out-of-scope keyword: abstain

    def should_abstain(self, query, result):
        if not result["hits"]:
            return True
        c = result["confidence"]
        if result["backend"] == "dense":
            return c < 0.12
        if c < self.MIN_CONF:
            return True
        return self.looks_out_of_scope(query) and c < self.LOW_CONF_SCOPE

    @staticmethod
    def confidence_label(conf, backend="lexical"):
        if backend == "dense":
            hi, mid = 0.65, 0.35
        else:
            hi, mid = 0.35, 0.20
        if conf >= hi:
            return "high", "উচ্চ"
        if conf >= mid:
            return "mid", "মধ্যম"
        return "low", "নিম্ন"

    # ------------------------------------------------------- gold recognition
    def match_gold(self, query):
        """Recognise a benchmark question (for the gold-answer comparison panel only)."""
        if self.gold.empty:
            return None
        nq = re.sub(r"[^\u0980-\u09FF\w\s]", "", norm(query)).strip()
        qwords = set(stem(w) for w in content_tokens(query))
        best, best_sim = None, 0.0
        for pos, row in self.gold.iterrows():
            gq = re.sub(r"[^\u0980-\u09FF\w\s]", "", norm(row["question"])).strip()
            if nq == gq:
                return row
            gw = self._gold_words[pos] if pos < len(self._gold_words) else set()
            if not qwords or not gw:
                continue
            sim = len(qwords & gw) / len(qwords | gw)
            if sim > best_sim:
                best, best_sim = row, sim
        return best if best_sim >= 0.65 else None

    def gold_section_idx(self, gold_row):
        key = (str(gold_row["act_title"]).strip(), norm(str(gold_row["section_number"])).strip())
        return self._sec_key.get(key)

    # --------------------------------------------------- answer composition
    @staticmethod
    def split_clauses(text):
        text = re.sub(r"\s+", " ", text).strip()
        parts = re.split(
            r"(?<=[।৷;])\s*|(?<![\u0980-\u09FF0-9a-zA-Z])(?=\((?:[\u0995-\u09B9]{1,3}|[0-9০-৯]{1,2})\))", text)
        return [p.strip() for p in parts if p and len(p.strip()) > 1]

    def key_clauses(self, query, text, index, max_clauses=2, short_limit=650):
        """Pick the clauses of the statute that best match the question."""
        clauses = self.split_clauses(text)
        if len(text) <= short_limit or len(clauses) <= max_clauses:
            return clauses, False
        qg = set(char_ngrams(query))
        scored = []
        for pos, c in enumerate(clauses):
            cg = set(char_ngrams(c))
            s = sum(index.idf.get(g, 0.0) for g in qg & cg)
            scored.append((s, pos))
        scored.sort(reverse=True)
        chosen = sorted(pos for s, pos in scored[:max_clauses] if s > 0)
        if not chosen:
            chosen = list(range(min(max_clauses, len(clauses))))
        return [clauses[p] for p in chosen], True

    def highlight(self, query, text):
        qstems = {stem(w) for w in content_tokens(query) if len(w) >= 3}

        def is_match(tok):
            ts = stem(norm(tok))
            for qs in qstems:
                if ts == qs:
                    return True
                if len(qs) >= 4 and len(ts) >= 4 and (ts.startswith(qs) or qs.startswith(ts)):
                    return True
            return False

        out, last = [], 0
        for m in re.finditer(r"[\u0980-\u09FF]+|[A-Za-z0-9]+", text):
            out.append(html.escape(text[last:m.start()]))
            tok = m.group(0)
            if tok.lower() not in STOPWORDS and len(tok) > 2 and is_match(tok):
                out.append(f"<mark>{html.escape(tok)}</mark>")
            else:
                out.append(html.escape(tok))
            last = m.end()
        out.append(html.escape(text[last:]))
        return "".join(out)

    # ------------------------------------------------------------ evaluation
    def self_check(self, sce=True):
        """Retrieval quality of THIS demo's lexical retriever on the 180 gold questions."""
        if self.gold.empty:
            return None
        ranks = []
        for _, row in self.gold.iterrows():
            gi = self.gold_section_idx(row)
            if gi is None:
                continue
            ranks.append(self.rank_of(row["question"], gi, sce=sce))
        n = len(ranks)
        if not n:
            return None
        rr = [1 / r if r else 0.0 for r in ranks]
        out = {"n": n, "mrr": sum(rr) / n}
        for k in (1, 3, 5, 20):
            out[f"r{k}"] = sum(1 for r in ranks if r and r <= k) / n
        return out
