"""
extractor_consistency.py  (version 2)
=====================================
Run-to-run consistency of extractor outputs.

Expected sheet layout (one row per extractor per run):

    <metadata columns> | Run | Extractor | <field 1> | <field 2> | ...

Each extractor fills its own field column(s); its other field cells are blank.
An extractor may fill one column or many: the unit of analysis is the cell,
i.e. (row, column). For every extractor and every column it fills, the values
of that column across the repeated runs are compared with each other, so each
cell gets its own modal / non-modal label and its own medoid.

Main entry point
    analyze_excel("input.xlsx", "output.xlsx", sheet_name="Extractor Outputs")

Method, per extractor and field
  1. Field type. Taken from `field_settings`, else from the field name
     (DEFAULT_FIELD_TYPES), else detected from the values. The type fixes the
     rule deciding that two runs gave the same answer:

       text      free text: lexical similarity >= threshold (complete
                 linkage), and the same numbers
       words     same words (any order, repeats ignored) and same numbers in
                 the same order; case, punctuation, spacing ignored
       category  as words; yes/true/y and no/false/n are equal
       state     as words; US state name and 2-letter code are equal
       country   as words; US / UK synonyms are equal
       address   as words, after street abbreviations (Dr = Drive)
       company   as words, after suffix abbreviations (Inc = Incorporated)
       phrase    same words in the same order
       id        same letters and digits in order; separators, case ignored
       id_list   same set of ids, order ignored
       date      same date / time, format ignored
       phone     same digits (US country code dropped)
       email     same address, case ignored
       ignore    not analysed

     In every type except text, a cell holding only a date or only a number
     is compared as that date / number ("1,250.00" = "1250"). Empty answers
     (NULL_VALUES: N/A, none, not found, ...) are treated as blank.
     A column with dotted sub-columns (cc_parties next to
     cc_parties.1.address_city) is a container: it is left out and its parts
     are analysed. Fields of a list such as cc_parties.1 / .2 are compared by
     position, so the same parties in a different order show as differences.
  2. Modal cluster = largest group of agreeing runs.
  3. Modal medoid  = its most central member (ties: most frequent spelling).
  4. Spread        = distance (1 - similarity) from every run to the modal
                     medoid, under three metrics:
       rouge_l     ROUGE-L F1 on stemmed tokens (word order matters)
       token_sort  token-sort ratio (character level, word order ignored)
       jaccard     Jaccard on stemmed content words (stopwords removed)

Dependencies: numpy, pandas, and openpyxl for Excel files. nltk is optional
(Porter stemmer only, no corpus download); a small built-in stemmer is used
if nltk is not installed.
"""
from __future__ import annotations

import datetime as _dt
import io
import os
import re
import warnings
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd

__all__ = ["analyze_excel", "analyze_table", "analyze_values", "canonical", "default_type",
           "pairwise_matrices", "METRICS", "FIELD_TYPES", "DEFAULT_FIELD_TYPES",
           "DEFAULT_THRESHOLDS", "NULL_VALUES", "TEXT_MIN_TOKENS", "STEMMER_NAME"]

METRICS = ("rouge_l", "token_sort", "jaccard")

# Similarity cut-offs for grouping free text. Starting points only: calibrate
# on pairs judged equivalent / not equivalent before using them in a report.
DEFAULT_THRESHOLDS = {"rouge_l": 0.80, "token_sort": 0.80, "jaccard": 0.65}

# Free text needs sentence-like values: a median length of at least
# TEXT_MIN_TOKENS tokens and, when the type is detected from the values, at
# least MIN_STOPWORD_SHARE of them being function words (the, of, and, ...).
# Long lists of names or long addresses therefore stay on the strict rule.
TEXT_MIN_TOKENS = 12
MIN_STOPWORD_SHARE = 0.15

# Answers meaning "no value". Compared as blank. Pass null_values=() to disable.
NULL_VALUES = frozenset({
    "", "n/a", "na", "none", "null", "nan", "nil", "unknown", "-", "--", "[]", "{}",
    "not found", "not available", "not provided", "not specified", "not applicable", "not stated"})

FIELD_TYPES = ("text", "words", "category", "state", "country", "address", "company",
               "phrase", "id", "id_list", "date", "phone", "email", "ignore")
_WORDS_FAMILY = {"words", "category", "state", "country", "address", "company"}

RULES = {
    "words": "same words (any order) and same numbers in order",
    "category": "same words; yes/true/y = yes, no/false/n = no",
    "state": "same US state (name = 2-letter code)",
    "country": "same country (US / UK synonyms)",
    "address": "same words and numbers after street abbreviations",
    "company": "same words after suffix abbreviations",
    "phrase": "same words in the same order",
    "id": "same letters and digits in order (separators, case ignored)",
    "id_list": "same set of ids (order ignored)",
    "date": "same date / time",
    "phone": "same digits (US country code dropped)",
    "email": "same address (case ignored)",
}

# Field type from the field name: first matching pattern wins. Names are
# compared in snake_case ("dateOfLoss" -> "date_of_loss"). Edit freely.
DEFAULT_FIELD_TYPES = [
    (r"^llm_output|^thought_process$|^source_document_id$|^reasoning$", "ignore"),
    (r"summary|description|narrative|accusation|comment|notes?$", "text"),
    (r"e_?mail", "email"),
    (r"phone|fax|mobile", "phone"),
    (r"zip|postal", "id"),
    (r"address_line|street|(^|[._])address$", "address"),
    (r"(^|[._])state$", "state"),
    (r"country$", "country"),
    (r"company_or_individual|was_?found|_cd$|[._]type$|^subtype$|_cause$|suit_filed"
     r"|class_action|contact_method", "category"),
    (r"(^|[._])(company|employer|firm)", "company"),
    (r"(^|[._])date(_?time)?($|[._])", "date"),
    (r"policy_no|policy_num|_arr$", "id_list"),
    (r"claim_no|claim_num|_number$|_id$", "id"),
    (r"lawsuit_name|case_name|caption", "phrase"),
]

_STATES = dict(zip(
    "al ak az ar ca co ct de fl ga hi id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh nj "
    "nm ny nc nd oh ok or pa ri sc sd tn tx ut vt va wa wv wi wy dc".split(),
    ["alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut",
     "delaware", "florida", "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas",
     "kentucky", "louisiana", "maine", "maryland", "massachusetts", "michigan", "minnesota",
     "mississippi", "missouri", "montana", "nebraska", "nevada", "new hampshire", "new jersey",
     "new mexico", "new york", "north carolina", "north dakota", "ohio", "oklahoma", "oregon",
     "pennsylvania", "rhode island", "south carolina", "south dakota", "tennessee", "texas",
     "utah", "vermont", "virginia", "washington", "west virginia", "wisconsin", "wyoming",
     "district of columbia"]))
_WHOLE_CELL = {                                  # applied to the whole cell
    "state": _STATES,
    "country": {"us": "united states", "usa": "united states", "america": "united states",
                "united states of america": "united states",
                "uk": "united kingdom", "gb": "united kingdom", "great britain": "united kingdom"},
    "category": {"true": "yes", "t": "yes", "y": "yes", "false": "no", "f": "no", "n": "no"},
}
_TOKEN_MAPS = {                                  # applied word by word
    "address": {"st": "street", "str": "street", "ave": "avenue", "av": "avenue",
                "blvd": "boulevard", "dr": "drive", "rd": "road", "ln": "lane", "ct": "court",
                "pl": "place", "sq": "square", "ter": "terrace", "pkwy": "parkway",
                "hwy": "highway", "cir": "circle", "trl": "trail", "apt": "apartment",
                "ste": "suite", "fl": "floor", "flr": "floor", "bldg": "building", "rm": "room",
                "n": "north", "s": "south", "e": "east", "w": "west", "ne": "northeast",
                "nw": "northwest", "se": "southeast", "sw": "southwest"},
    "company": {"inc": "incorporated", "corp": "corporation", "co": "company", "ltd": "limited"},
    "phrase": {"vs": "v", "versus": "v"},
}

_EPS = 1e-12

# --------------------------------------------------------------------------
# Text normalisation
# --------------------------------------------------------------------------
# A token is a run of letters or a run of digits, so "HO-4482917-03" and
# "HO4482917-03" both become ["ho", "4482917", "03"].
_TOKEN = re.compile(r"[^\W\d_]+|\d+")
_DOTTED = re.compile(r"(?<![^\W\d_])(?:[^\W\d_]\.){2,}")      # U.S.A.  L.L.C.  P.O.

# Negations (no, not, nor, never, without) are deliberately NOT in this list.
STOPWORDS = frozenset(
    """
    a an the and or but if then than that this these those
    of in on at by for from to with as into about
    is are was were be been being has have had do does did
    will would shall should can could may might must
    it its their there here he she they them his her we our you your i me my
    such so also both each other which who whom whose what when where why how
    """.split()
)

try:  # Porter stemmer, same one the `rouge-score` package uses
    from nltk.stem.porter import PorterStemmer as _PorterStemmer

    _porter = _PorterStemmer()
    STEMMER_NAME = "nltk-porter"

    def _stem_word(tok: str) -> str:
        return _porter.stem(tok)

except Exception:  # nltk not installed -> light suffix stripper
    STEMMER_NAME = "builtin-light"

    def _stem_word(tok: str) -> str:
        for suf, rep in (("sses", "ss"), ("ies", "y"), ("ingly", ""), ("edly", ""),
                         ("ing", ""), ("ed", ""), ("ly", "")):
            if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                return tok[: -len(suf)] + rep
        if tok.endswith("es") and tok[:-2].endswith(("s", "x", "z", "ch", "sh")):
            return tok[:-2]
        if tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
            return tok[:-1]
        return tok


@lru_cache(maxsize=50_000)
def _stem(tok: str) -> str:
    # rouge-score convention: only tokens longer than 3 characters are stemmed
    return _stem_word(tok) if len(tok) > 3 else tok


def _to_text(v) -> str:
    """Cell value -> stripped string ('' for blank cells)."""
    if v is None or (not isinstance(v, str) and np.ndim(v) == 0 and pd.isna(v)):
        return ""
    if isinstance(v, _dt.datetime):
        midnight = (v.hour, v.minute, v.second) == (0, 0, 0)
        return v.strftime("%Y-%m-%d" if midnight else "%Y-%m-%d %H:%M:%S")
    if isinstance(v, _dt.date):
        return v.isoformat()
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def tokenize(text: str) -> list:
    """Lowercase tokens: runs of letters or runs of digits."""
    return _TOKEN.findall(text.lower())


def _numbers(text: str) -> list:
    """Numbers in the text, in order, leading zeros dropped."""
    return [t.lstrip("0") or "0" for t in tokenize(text) if t.isdigit()]


def _value_key(text: str) -> str:
    """Same key <=> same words (any order, repeats ignored) and same numbers in order."""
    toks = tokenize(text)
    words = sorted({t for t in toks if not t.isdigit()})
    return " ".join(words) + " # " + " ".join(t for t in toks if t.isdigit())


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace(".", "")).strip().lower()


_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_TIME = r"(?:[ t]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*(?:am|pm)?\s*(?:z|[+-]\d{2}:?\d{2})?)?"
_DATE = re.compile(
    rf"^(?:\d{{4}}[-/.]\d{{1,2}}[-/.]\d{{1,2}}{_TIME}"
    rf"|\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{2,4}}{_TIME}"
    rf"|{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH},?\s+\d{{4}})$", re.I)
_NUMBER = re.compile(r"^[$€£]?\s*([-+]?)(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?$")


@lru_cache(maxsize=50_000)
def _parse_date(text: str, dayfirst: bool = False):
    """'2026-11-03', '11/03/2026', 'November 3, 2026' -> '2026-11-03'.
    Returns None if the text is not a plain date or date-time."""
    if not _DATE.match(text):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ts = pd.to_datetime(text, dayfirst=dayfirst and not re.match(r"\d{4}", text))
        if pd.isna(ts):
            return None
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
    except Exception:
        return None
    midnight = (ts.hour, ts.minute, ts.second) == (0, 0, 0)
    return ts.strftime("%Y-%m-%d" if midnight else "%Y-%m-%d %H:%M:%S")


def _parse_number(text: str):
    """'1,250.00', '$1,250', '1250' -> '1250'. Leading zeros and non-zero decimals
    are kept. Returns None if the text is not a plain number."""
    m = _NUMBER.match(text)
    if not m:
        return None
    sign, whole, frac = m.group(1), m.group(2).replace(",", ""), m.group(3)
    return ("-" if sign == "-" else "") + whole + (f".{frac}" if frac and frac.strip("0") else "")


def canonical(text: str, ftype: str, dayfirst: bool = False, null_values=NULL_VALUES) -> str:
    """The form of a value that is compared, given its field type."""
    t = text.strip()
    if _squash(t) in null_values or t.lower() in null_values:
        return ""
    if ftype == "text":
        return t
    if ftype == "email":
        return re.sub(r"^mailto:|\s+", "", t.lower())
    if ftype == "phone":
        digits = re.sub(r"\D", "", t)
        if len(digits) == 11 and digits[0] == "1":
            digits = digits[1:]
        return digits if len(digits) >= 7 else " ".join(tokenize(t))
    if ftype == "id":
        return re.sub(r"[\W_]+", "", t.lower())
    if ftype == "id_list":
        items = {re.sub(r"[\W_]+", "", x.lower()) for x in re.split(r"[;,|\n]+", t)}
        return ", ".join(sorted(items - {""}))
    if ftype == "date":
        return _parse_date(t, dayfirst) or " ".join(tokenize(t))
    # words family and phrase
    whole = _WHOLE_CELL.get(ftype, {}).get(_squash(t))
    if whole is not None:
        return whole
    special = _parse_date(t, dayfirst) or _parse_number(t)
    if special:
        return special
    t = _DOTTED.sub(lambda m: m.group(0).replace(".", ""), t).replace("&", " and ")
    toks = tokenize(t)
    mapping = _TOKEN_MAPS.get(ftype)
    if mapping:
        toks = [mapping.get(w, w) for w in toks]
    return " ".join(toks)


def _key(canon: str, ftype: str) -> str:
    return _value_key(canon) if ftype in _WORDS_FAMILY else canon


def default_type(field_name):
    """Field type implied by the field name, or None."""
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(field_name))
    name = re.sub(r"[\s\-]+", "_", name.strip()).lower()
    for pattern, ftype in DEFAULT_FIELD_TYPES:
        if re.search(pattern, name):
            return ftype
    return None


def _median_length(texts) -> float:
    toks = [tokenize(t) for t in texts if t]
    return float(np.median([len(t) for t in toks])) if toks else 0.0


def detect_type(texts, text_min_tokens: int = TEXT_MIN_TOKENS,
                min_stopword_share: float = MIN_STOPWORD_SHARE) -> str:
    """'text' for long, sentence-like values; otherwise 'words'."""
    toks = [t for t in (tokenize(x) for x in texts if x) if t]
    if not toks or _median_length(texts) < text_min_tokens:
        return "words"
    share = float(np.median([sum(w in STOPWORDS for w in t) / len(t) for t in toks]))
    return "text" if share >= min_stopword_share else "words"


# --------------------------------------------------------------------------
# Similarity metrics (all symmetric, 0-1)
# --------------------------------------------------------------------------
def _lcs_len(a, b) -> int:
    """Length of the longest common subsequence (bit-parallel algorithm)."""
    if not a or not b:
        return 0
    masks = {}
    for i, x in enumerate(a):
        masks[x] = masks.get(x, 0) | (1 << i)
    full = (1 << len(a)) - 1
    v = full
    for y in b:
        u = v & masks.get(y, 0)
        v = ((v + u) | (v - u)) & full
    return len(a) - bin(v).count("1")


def _rouge_l_f1(ta: list, tb: list) -> float:
    if not ta and not tb:
        return 1.0
    lcs = _lcs_len(ta, tb)
    if lcs == 0:
        return 0.0
    p, r = lcs / len(tb), lcs / len(ta)
    return 2 * p * r / (p + r)


def _indel_ratio(sa: str, sb: str) -> float:
    if not sa and not sb:
        return 1.0
    return 2 * _lcs_len(sa, sb) / (len(sa) + len(sb))


def _jaccard(ca: frozenset, cb: frozenset) -> float:
    if not ca and not cb:
        return 1.0
    return len(ca & cb) / len(ca | cb)


def pairwise_matrices(texts) -> dict:
    """Return {metric: n x n similarity matrix} for a list of strings."""
    uniq = list(dict.fromkeys(texts))            # score each distinct string once
    toks = [tokenize(t) for t in uniq]
    stemmed = [[_stem(w) for w in t] for t in toks]
    sorted_str = [" ".join(sorted(t)) for t in toks]
    content = [frozenset(_stem(w) for w in t if w not in STOPWORDS) for t in toks]

    k = len(uniq)
    small = {m: np.eye(k) for m in METRICS}
    for i in range(k):
        for j in range(i + 1, k):
            small["rouge_l"][i, j] = small["rouge_l"][j, i] = _rouge_l_f1(stemmed[i], stemmed[j])
            small["token_sort"][i, j] = small["token_sort"][j, i] = _indel_ratio(sorted_str[i], sorted_str[j])
            small["jaccard"][i, j] = small["jaccard"][j, i] = _jaccard(content[i], content[j])
    where = {t: i for i, t in enumerate(uniq)}
    inv = np.array([where[t] for t in texts], dtype=int)
    return {m: small[m][np.ix_(inv, inv)] for m in METRICS}


# --------------------------------------------------------------------------
# Clustering, mode, medoid
# --------------------------------------------------------------------------
def complete_linkage_clusters(dist: np.ndarray, threshold: float) -> list:
    """Agglomerative complete-linkage clustering cut at `threshold`.

    Every pair of runs inside a returned cluster has distance <= threshold.
    Returns a list of clusters, each a sorted list of row indices.
    """
    n = dist.shape[0]
    w = dist.astype(float).copy()
    np.fill_diagonal(w, np.inf)
    members = {i: [i] for i in range(n)}
    active = list(range(n))
    while len(active) > 1:
        sub = w[np.ix_(active, active)]
        a, b = divmod(int(np.argmin(sub)), len(active))
        if sub[a, b] > threshold + _EPS:
            break
        i, j = sorted((active[a], active[b]))
        w[i, :] = np.maximum(w[i, :], w[j, :])
        w[:, i] = w[i, :]
        w[i, i] = np.inf
        members[i].extend(members.pop(j))
        active.remove(j)
    return [sorted(m) for m in members.values()]


def _mean_within(dist: np.ndarray, idx: list) -> float:
    if len(idx) < 2:
        return 0.0
    sub = dist[np.ix_(idx, idx)]
    return float(sub[np.triu_indices(len(idx), k=1)].mean())


def _order_clusters(dist: np.ndarray, clusters: list) -> list:
    """Largest first; ties broken by tighter cluster, then earliest run."""
    return sorted(clusters, key=lambda c: (-len(c), _mean_within(dist, c), c[0]))


def _medoid(dist: np.ndarray, idx: list, raw: list) -> int:
    """Member with the smallest total distance to the other members.
    Ties: most frequent spelling in the cluster, then most central overall,
    then earliest run."""
    sums = dist[np.ix_(idx, idx)].sum(axis=1)
    freq = Counter(raw[k] for k in idx)
    tied = [idx[k] for k in np.flatnonzero(sums <= sums.min() + _EPS)]
    return min(tied, key=lambda k: (-freq[raw[k]], round(float(dist[k].mean()), 12), k))


# --------------------------------------------------------------------------
# One extractor field: the values of its repeated runs
# --------------------------------------------------------------------------
def analyze_values(values, run_ids=None, ftype="text", metric="rouge_l", threshold=None,
                   numbers_must_match=True, dayfirst=False, null_values=NULL_VALUES,
                   sensitivity_thresholds=(0.70, 0.80, 0.90)):
    """Consistency analysis of one field across repeated runs.

    values    : one value per run
    ftype     : field type (see FIELD_TYPES and the module docstring)
    metric    : metric that groups free text and picks the medoid
    threshold : similarity cut-off for free text (default DEFAULT_THRESHOLDS[metric])

    Returns (summary dict, runs DataFrame, pairs DataFrame).
    """
    if ftype not in FIELD_TYPES or ftype == "ignore":
        raise ValueError(f"ftype must be one of {FIELD_TYPES[:-1]}")
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    if threshold is None:
        threshold = DEFAULT_THRESHOLDS[metric]

    raw = [_to_text(v) for v in values]
    n = len(raw)
    if n == 0:
        raise ValueError("no runs supplied")
    run_ids = list(run_ids) if run_ids is not None else list(range(1, n + 1))
    if len(run_ids) != n:
        raise ValueError("run_ids and values must have the same length")

    canon = [canonical(t, ftype, dayfirst, null_values) for t in raw]   # form compared
    sims = pairwise_matrices(canon)
    dists = {m: 1.0 - s for m, s in sims.items()}
    d_main = dists[metric]

    def clusters_at(cut):
        if ftype != "text":                      # identical normalised value
            groups = {}
            for i, c in enumerate(canon):
                groups.setdefault(_key(c, ftype), []).append(i)
            return list(groups.values())
        d = d_main
        if numbers_must_match:                   # different numbers never share a cluster
            nums = [tuple(sorted(_numbers(t))) for t in canon]
            differ = np.array([[a != b for b in nums] for a in nums])
            d = np.where(differ, 2.0, d)
        return complete_linkage_clusters(d, 1.0 - cut)

    clusters = _order_clusters(d_main, clusters_at(threshold))
    mode = clusters[0]
    medoid = _medoid(d_main, mode, raw)
    labels = np.empty(n, dtype=int)
    for k, c in enumerate(clusters):
        labels[c] = k
    in_mode = labels == 0

    if ftype == "text":
        rule = f"{metric} >= {threshold:.2f}" + (", same numbers" if numbers_must_match else "")
    else:
        rule = RULES[ftype]

    summary = {
        "field_type": ftype,
        "cluster_rule": rule,
        "n_runs": n,
        "n_empty": int(sum(1 for c in canon if not c)),
        "n_distinct_raw": len(set(raw)),
        "strict_modal_share": Counter(raw).most_common(1)[0][1] / n,   # exact same string
        "n_clusters": len(clusters),
        "modal_size": len(mode),
        "modal_share": len(mode) / n,
        "variation_ratio": 1.0 - len(mode) / n,
        "mode_tied": bool(len(clusters) > 1 and len(clusters[1]) == len(mode)),
        "off_mode_n": int(n - len(mode)),
        "medoid_run": run_ids[medoid],
        "medoid": raw[medoid],
    }
    iu = np.triu_indices(n, k=1)
    for m in METRICS:
        pair = sims[m][iu]
        d_med = dists[m][:, medoid]
        off = d_med[~in_mode]
        summary[f"{m}_pair_mean"] = float(pair.mean()) if n > 1 else np.nan
        summary[f"{m}_pair_min"] = float(pair.min()) if n > 1 else np.nan
        # spread around the modal medoid (RMS distance = standard-deviation analogue)
        summary[f"{m}_within_mode_rms"] = float(np.sqrt(np.mean(d_med[in_mode] ** 2)))
        summary[f"{m}_all_runs_rms"] = float(np.sqrt(np.mean(d_med ** 2)))
        # severity of the deviating runs
        summary[f"{m}_off_mode_mean_dist"] = float(off.mean()) if off.size else np.nan
        summary[f"{m}_off_mode_max_dist"] = float(off.max()) if off.size else np.nan
    for cut in sensitivity_thresholds:           # free text only: effect of the cut-off
        share = max(len(c) for c in clusters_at(cut)) / n if ftype == "text" else np.nan
        summary[f"modal_share_at_{int(round(cut * 100)):03d}"] = share
    summary["stemmer"] = STEMMER_NAME

    runs = pd.DataFrame({
        "run_id": run_ids,
        "value": raw,
        "normalized_value": [" ".join(tokenize(c)) if ftype == "text" else c for c in canon],
        "cluster": labels,                               # 0 = modal cluster
        "in_mode": in_mode,
        "is_medoid": np.arange(n) == medoid,
        "identical_to_medoid": [t == raw[medoid] for t in raw],
        **{f"{m}_dist_to_medoid": dists[m][:, medoid] for m in METRICS},
    })
    pairs = pd.DataFrame({
        "run_i": [run_ids[i] for i in iu[0]],
        "run_j": [run_ids[j] for j in iu[1]],
        **{m: sims[m][iu] for m in METRICS},
    })
    return summary, runs, pairs


# --------------------------------------------------------------------------
# Whole sheet: Run | Extractor | field columns
# --------------------------------------------------------------------------
def _find_column(df: pd.DataFrame, name):
    """Match a column name, ignoring case, spaces and underscores."""
    if name in df.columns:
        return name
    norm = lambda s: re.sub(r"[\s_]+", "", str(s)).lower()
    hits = [c for c in df.columns if norm(c) == norm(name)]
    if len(hits) != 1:
        raise KeyError(f"Column {name!r} not found. Columns available: {list(df.columns)}")
    return hits[0]


def _new_name(name: str, taken: set) -> str:
    out, k = name, 1
    while out in taken:
        k += 1
        out = f"{name}_{k}"
    taken.add(out)
    return out


def analyze_table(df: pd.DataFrame, run_col="Run", extractor_col="Extractor", case_cols=None,
                  fields_start=None, field_cols=None, ignore_cols=None, field_settings=None,
                  cluster_metric="rouge_l", sim_threshold=None, numbers_must_match=True,
                  text_min_tokens=TEXT_MIN_TOKENS, dayfirst=False, null_values=NULL_VALUES,
                  row_ids=None):
    """Consistency analysis for every extractor in a run-level table.

    run_col        column with the run number (None if there is none)
    extractor_col  column with the extractor name
    case_cols      columns identifying the claim / document when the table
                   holds more than one (runs are compared within a case only)
    fields_start   first field column; columns to its left are metadata and
                   are left out (default: every column is a candidate)
    field_cols     explicit list of field columns (overrides fields_start)
    ignore_cols    columns to leave out
    field_settings per-field overrides: a type, or a dict, e.g.
                   {"defendants": "words",
                    "summary": {"type": "text", "metric": "token_sort", "threshold": 0.85}}
    dayfirst       read 03/11/2026 as 3 November (default: 11 March)
    null_values    answers treated as blank (default NULL_VALUES; () to disable)

    Returns a dict of DataFrames
      labeled_rows       input rows + new columns; the LAST column is
                         modal_label ("modal" / "non-modal" / "not analyzed").
                         A row is modal only if every one of its fields is.
      field_detail       one row per run, extractor and field; last column
                         modal_label, with the medoid next to it
      extractor_summary  one row per extractor field (and case)
      variants           one row per distinct value of an extractor field
      pairs              one row per pair of runs
    """
    n = len(df)
    row_ids = list(row_ids) if row_ids is not None else list(range(1, n + 1))
    ext_c = _find_column(df, extractor_col)
    run_c = _find_column(df, run_col) if run_col else None
    case_c = [_find_column(df, c) for c in (case_cols or [])]
    skip = {ext_c, run_c, *case_c, *(_find_column(df, c) for c in (ignore_cols or []))}
    columns = list(df.columns)
    if field_cols:
        fields = [_find_column(df, c) for c in field_cols]
    else:
        start = columns.index(_find_column(df, fields_start)) if fields_start is not None else 0
        fields = [c for c in columns[start:] if c not in skip]
    settings = {_find_column(df, k): ({"type": v} if isinstance(v, str) else dict(v))
                for k, v in (field_settings or {}).items()}

    text = {f: [_to_text(v) for v in df[f]] for f in fields}
    ext = [_to_text(v) for v in df[ext_c]]
    case = list(zip(*[[_to_text(v) for v in df[c]] for c in case_c])) if case_c else [()] * n
    runs = df[run_c].tolist() if run_c else row_ids

    groups, rows_of_ext = {}, {}                 # (case, extractor) -> row positions
    for i in range(n):
        if ext[i]:
            groups.setdefault((case[i], ext[i]), []).append(i)
            rows_of_ext.setdefault(ext[i], []).append(i)
    if run_c:
        for (cs, e), idx in groups.items():
            if len({str(runs[i]) for i in idx}) < len(idx):
                raise ValueError(
                    f"Extractor {e!r} has several rows with the same {run_c!r} value. If the sheet "
                    f"holds more than one claim or document, pass case_cols=[...]; if there is no "
                    f"usable run column, pass run_col=None.")

    # a column with dotted sub-columns (cc_parties, cc_parties.1.city) is a container:
    # it is left out unless field_settings names it, since its parts are analysed
    # ("name.1" alone is how pandas renames a repeated header, not a sub-column)
    containers = {f for f in fields
                  if any(str(c).startswith(f"{f}.") and not str(c)[len(str(f)) + 1:].isdigit()
                         for c in columns)}

    # fields each extractor fills (in any run), and the type of each field
    type_of = {}
    for e, idx in rows_of_ext.items():
        for f in fields:
            vals = [text[f][i] for i in idx]
            if not any(vals):
                continue
            opt = settings.get(f, {})
            ftype = opt.get("type") or opt.get("kind")
            if not ftype:
                ftype = "ignore" if f in containers else default_type(f)
                if ftype == "text" and _median_length(vals) < text_min_tokens:
                    ftype = "words"              # short answers: strict rule
                ftype = ftype or detect_type(vals, text_min_tokens)
            if ftype not in FIELD_TYPES:
                raise ValueError(f"Unknown type {ftype!r} for field {f!r}; use one of {FIELD_TYPES}")
            if ftype != "ignore":
                type_of[e, f] = ftype
    owned = {e: [f for f in fields if (e, f) in type_of] for e in rows_of_ext}

    # report order: cases, then extractors, each in order of first appearance
    case_rank = {cs: k for k, cs in enumerate(dict.fromkeys(cs for cs, _ in groups))}
    ext_rank = {e: k for k, e in enumerate(rows_of_ext)}
    ordered = sorted(groups.items(), key=lambda kv: (case_rank[kv[0][0]], ext_rank[kv[0][1]]))

    per_row = {}                                 # row position -> one record per field
    summary_rows, detail_rows, variant_rows, pair_parts = [], [], [], []
    for (cs, e), idx in ordered:
        for f in owned[e]:
            opt = settings.get(f, {})
            summary, res, pairs = analyze_values(
                [text[f][i] for i in idx], [runs[i] for i in idx], type_of[e, f],
                opt.get("metric", cluster_metric), opt.get("threshold", sim_threshold),
                numbers_must_match, dayfirst, null_values)
            head = {**dict(zip(case_c, cs)), ext_c: e, "field": f}
            medoid_pos = idx[int(np.flatnonzero(res["is_medoid"].to_numpy())[0])]
            summary_rows.append({**head, **summary, "medoid_row": row_ids[medoid_pos]})
            records = res.to_dict("records")
            seen = {}
            for i, rec in zip(idx, records):
                label = "modal" if rec["in_mode"] else "non-modal"
                shared = {"value": rec["value"], "normalized_value": rec["normalized_value"],
                          "cluster": int(rec["cluster"])}
                tail = {"identical_to_medoid": bool(rec["identical_to_medoid"]),
                        **{f"{m}_dist_to_medoid": rec[f"{m}_dist_to_medoid"] for m in METRICS},
                        "medoid": summary["medoid"], "modal_label": label}
                per_row.setdefault(i, []).append({"field": f, **shared, **tail,
                                                  "is_medoid": bool(rec["is_medoid"])})
                detail_rows.append({**dict(zip(case_c, cs)), **({run_c: runs[i]} if run_c else {}),
                                    ext_c: e, "row": row_ids[i], "field": f,
                                    "field_type": type_of[e, f], **shared,
                                    "is_medoid": bool(rec["is_medoid"]), **tail})
                if rec["value"] not in seen:     # distinct values with their counts
                    seen[rec["value"]] = {**head, "field_type": type_of[e, f], **shared,
                                          "count": 0, "share": 0.0, **tail}
                seen[rec["value"]]["count"] += 1
            for v in seen.values():
                v["share"] = v["count"] / len(idx)
            variant_rows.extend(sorted(seen.values(), key=lambda v: (v["cluster"], -v["count"])))
            pairs.insert(0, "field", f)
            pairs.insert(0, ext_c, e)
            for c, val in reversed(list(zip(case_c, cs))):
                pairs.insert(0, c, val)
            pair_parts.append(pairs)

    # ---- row-level roll-up over the fields of the row
    obj = {k: np.full(n, None, dtype=object) for k in
           ("n_fields", "non_modal_fields", "is_medoid", "identical_to_medoid", "medoid")}
    dist = {m: np.full(n, np.nan) for m in METRICS}
    label = np.full(n, "not analyzed", dtype=object)
    for i, recs in per_row.items():
        off = [r for r in recs if r["modal_label"] != "modal"]
        obj["n_fields"][i] = len(recs)
        obj["non_modal_fields"][i] = " | ".join(r["field"] for r in off)
        obj["is_medoid"][i] = all(r["is_medoid"] for r in recs)
        obj["identical_to_medoid"][i] = all(r["identical_to_medoid"] for r in recs)
        # one field: its medoid. Several fields: the medoids of the deviating fields.
        obj["medoid"][i] = (recs[0]["medoid"] if len(recs) == 1
                            else " | ".join(f"{r['field']}: {r['medoid']}" for r in off))
        for m in METRICS:
            dist[m][i] = max(r[f"{m}_dist_to_medoid"] for r in recs)
        label[i] = "non-modal" if off else "modal"

    taken = {str(c) for c in df.columns}
    labeled = df.copy()
    for k in ("n_fields", "non_modal_fields"):
        labeled[_new_name(k, taken)] = obj[k]
    for m in METRICS:
        labeled[_new_name(f"{m}_dist_to_medoid", taken)] = dist[m]
    for k in ("is_medoid", "identical_to_medoid", "medoid"):
        labeled[_new_name(k, taken)] = obj[k]
    labeled[_new_name("modal_label", taken)] = label          # always the last column

    return {
        "labeled_rows": labeled,
        "field_detail": pd.DataFrame(detail_rows),
        "extractor_summary": pd.DataFrame(summary_rows),
        "variants": pd.DataFrame(variant_rows),
        "pairs": pd.concat(pair_parts, ignore_index=True) if pair_parts else pd.DataFrame(),
    }


# --------------------------------------------------------------------------
# Excel in, Excel out
# --------------------------------------------------------------------------
_ILLEGAL_XLSX = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def analyze_excel(input_file, output_file, sheet_name=0, header_row=0, include_pairs=False,
                  **kwargs):
    """Read the extractor-output sheet, analyse it, write a new workbook.

    input_file, output_file : path, or binary file object (e.g. a Foundry
                              filesystem handle). The input is never modified.
    sheet_name    sheet name or position (0 = first sheet)
    header_row    position of the header row, counted from 0
    include_pairs also write the pairwise scores to a "pairs" sheet
    **kwargs      passed to `analyze_table`

    Output workbook
      "labeled_rows"       original columns + new columns; every non-modal
                           cell is highlighted in light red; the last column,
                           modal_label, is a row-level roll-up
      "field_detail"       one line per (row, column) cell: value, medoid and
                           modal_label of that cell
      "extractor_summary"  one row per extractor field; `medoid_row` is the
                           Excel row number of the modal medoid in the input
      "variants"           distinct values per extractor field with counts
    A .csv / .tsv / .txt input path is read as delimited text.
    Returns the dict of DataFrames from `analyze_table`.
    """
    src = io.BytesIO(input_file.read()) if hasattr(input_file, "read") else input_file
    is_text = isinstance(src, (str, os.PathLike)) and str(src).lower().endswith((".csv", ".tsv", ".txt"))
    # keep_default_na=False: cells such as "N/A" or "None" stay as written
    if is_text:
        df = pd.read_csv(src, sep=None, engine="python", header=header_row, dtype=object,
                         keep_default_na=False)
    else:
        df = pd.read_excel(src, sheet_name=sheet_name, header=header_row, dtype=object,
                           keep_default_na=False)

    excel_rows = [header_row + 2 + i for i in range(len(df))]
    result = analyze_table(df, row_ids=excel_rows, **kwargs)

    from openpyxl.styles import PatternFill
    non_modal_fill = PatternFill("solid", fgColor="FFC7CE")          # light red

    names = ["labeled_rows", "field_detail", "extractor_summary", "variants"]
    names += ["pairs"] if include_pairs else []
    strip = lambda v: _ILLEGAL_XLSX.sub("", v)[:32000] if isinstance(v, str) else v
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name in names:
            table = result[name]
            cellwise = table.map if hasattr(table, "map") else table.applymap
            cellwise(strip).to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "A2"
            if ws.max_row > 1:
                ws.auto_filter.ref = ws.dimensions
            for cells in ws.iter_cols(min_row=1, max_row=min(ws.max_row, 200)):
                longest = max((len(str(c.value)) for c in cells if c.value is not None), default=0)
                ws.column_dimensions[cells[0].column_letter].width = min(max(longest + 2, 10), 60)
            detail = result["field_detail"]
            if name == "labeled_rows" and len(detail):
                # highlight every (row, column) cell that is non-modal for its extractor field
                col_of = {c: j + 1 for j, c in enumerate(table.columns)}
                off = detail[detail["modal_label"] == "non-modal"]
                for excel_row, field in zip(off["row"], off["field"]):
                    ws.cell(row=int(excel_row) - header_row, column=col_of[field]).fill = non_modal_fill
    if hasattr(output_file, "write"):
        output_file.write(buf.getvalue())
    else:
        with open(output_file, "wb") as f:
            f.write(buf.getvalue())
    return result


# --------------------------------------------------------------------------
# Usage
# --------------------------------------------------------------------------
# Notebook / Code Workspace (file paths):
#
#     from extractor_consistency import analyze_excel
#
#     result = analyze_excel(
#         "extraction_log.xlsx", "extraction_log_consistency.xlsx",
#         sheet_name="Extraction Log",       # or 0 for the first sheet
#         run_col="Run", extractor_col="Extractor",
#         fields_start="LLM Output Tx",      # columns left of it are metadata
#         case_cols=["source_document_id"],  # needed if the sheet holds several documents
#         # field_settings={"who": "text", "summary": {"metric": "token_sort"}},
#     )
#     result["extractor_summary"]            # check the field_type column first
#
# Code Repository transform (Excel file stored in a dataset):
#
#     from transforms.api import transform, Input, Output
#     from myproject.extractor_consistency import analyze_excel
#
#     @transform.using(
#         source=Input("/path/to/dataset_with_the_excel_file"),
#         out=Output("/path/to/consistency_output"),
#     )
#     def compute(source, out):
#         fs = source.filesystem()
#         path = next(f.path for f in fs.ls(glob="*.xlsx"))
#         with fs.open(path, "rb") as fin, \
#                 out.filesystem().open("extractor_consistency.xlsx", "wb") as fout:
#             analyze_excel(fin, fout, sheet_name="Extraction Log", fields_start="LLM Output Tx")
#
#     Older repositories use `@lightweight` on top of `@transform(...)` in place
#     of `@transform.using(...)`; the function body is the same.
#
# Table already loaded as a pandas DataFrame:
#
#     from extractor_consistency import analyze_table
#     result = analyze_table(df)          # dict of DataFrames


if __name__ == "__main__":
    demo_values = {
        "extractorParty": {"first_name": ["Dana"] * 4 + ["Dana K."], "state": ["OH", "Ohio", "OH", "OH", "OH"]},
        "extractorPolicy": {"policy_no_arr": ["AB-1234-07; CD-9"] * 4 + ["CD9, AB1234-07"]},
        "extractorDate": {"date_of_loss": ["2026-05-02"] * 3 + ["05/02/2026", "May 2, 2026"]},
    }
    rows = []
    for run in range(5):
        for extractor, fields in demo_values.items():
            rows.append({"Run": run + 1, "Extractor": extractor, **{f: v[run] for f, v in fields.items()}})
    out = analyze_table(pd.DataFrame(rows))
    print(out["variants"][["Extractor", "field", "field_type", "value", "count", "modal_label",
                           "identical_to_medoid"]].to_string(index=False))
    print(out["labeled_rows"][["Run", "Extractor", "n_fields", "non_modal_fields", "medoid",
                               "modal_label"]].tail(6).to_string(index=False))
