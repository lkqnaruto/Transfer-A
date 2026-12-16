"""
cluster_membership.py
=====================
Membership test for a new output (for example the output for a perturbed
input) against a frozen set of baseline runs that are already clustered.

Both methods use the same test statistic: the similarity between the new
output and the baseline outputs. They differ in the source of the threshold.

  Method A  fixed threshold            -> method_a_fixed_threshold
      The threshold is the similarity cut-off used for the clustering
      (0.85 for the Monge-Elkan clustering). The new output is an outlier
      if no baseline cluster accepts it at that cut-off.

  Method B  data-derived threshold     -> method_b_data_threshold
      Step 1  for every baseline run, take the highest similarity to any
              other baseline run (row maximum, diagonal excluded)
      Step 2  the smallest of those values is the threshold
      The new output is an outlier if its highest similarity to the baseline
      runs is below that threshold.

Combined reading                       -> assess_new_output, column `zone`
  outside  Method A rejects it: no cluster accepts it at the cut-off
  edge     Method A accepts it, Method B flags it: it joins a cluster by the
           rule, but it is looser than every existing member
  inside   both methods accept it

Table-level entry point                -> assess_table
  One call for many new outputs, optionally split by group columns
  (for example one group per extractor / field).

Requirements for valid results
  * The similarity function is the one used for the clustering, with the
    same text normalisation. The cut-off 0.85 is tied to that function.
  * The baseline is frozen: the new output is never added to it and the
    baseline is never re-clustered.
  * Similarities are on a 0-1 scale, 1 = identical.

Dependencies: numpy, pandas.
"""
from __future__ import annotations

import re
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "method_a_fixed_threshold",
    "method_b_data_threshold",
    "assess_new_output",
    "assess_table",
    "pairwise_similarity",
    "similarity_to_baseline",
    "baseline_nn_similarity",
    "monge_elkan",
    "jaro_winkler",
]

SimFn = Callable[[str, str], float]

# Reduction of the similarities between the new output and the members of one
# cluster. It mirrors the linkage of the clustering.
#   single    highest similarity to a member   (one close member is enough)
#   average   mean similarity to the members
#   complete  lowest similarity to a member    (every member must be close)
_LINKAGE_AGG = {"single": "max", "average": "mean", "complete": "min"}


# ---------------------------------------------------------------------------
# Similarity helpers
# ---------------------------------------------------------------------------
def _clean(text) -> str:
    """Missing values become an empty string."""
    if text is None:
        return ""
    if isinstance(text, float) and np.isnan(text):
        return ""
    return str(text)


def _pair(sim_fn: SimFn, a: str, b: str, symmetrize: str) -> float:
    ab = float(sim_fn(a, b))
    ba = float(sim_fn(b, a))
    if symmetrize == "mean":
        return (ab + ba) / 2.0
    if symmetrize == "min":
        return min(ab, ba)
    if symmetrize == "max":
        return max(ab, ba)
    raise ValueError("symmetrize must be 'mean', 'min' or 'max'")


def pairwise_similarity(
    texts: Sequence[str], sim_fn: SimFn, symmetrize: str = "mean"
) -> np.ndarray:
    """n x n similarity matrix of the baseline outputs, diagonal = 1.

    Monge-Elkan is not symmetric in its basic form: sim(a, b) != sim(b, a).
    `symmetrize` combines the two directions ('mean', 'min' or 'max'). It has
    no effect on a function that is already symmetric. Use the same setting
    as the clustering.
    """
    texts = [_clean(t) for t in texts]
    n = len(texts)
    sim = np.ones((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            sim[i, j] = sim[j, i] = _pair(sim_fn, texts[i], texts[j], symmetrize)
    return sim


def similarity_to_baseline(
    new_text: str, baseline_texts: Sequence[str], sim_fn: SimFn, symmetrize: str = "mean"
) -> np.ndarray:
    """Similarity of one new output to every baseline output (length n)."""
    new_text = _clean(new_text)
    return np.array(
        [_pair(sim_fn, new_text, _clean(t), symmetrize) for t in baseline_texts],
        dtype=float,
    )


def baseline_nn_similarity(baseline_sim) -> np.ndarray:
    """Nearest-neighbour similarity of every baseline run.

    Row maximum of the baseline similarity matrix with the diagonal excluded.
    """
    sim = np.array(baseline_sim, dtype=float, copy=True)
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1]:
        raise ValueError("baseline_sim must be a square matrix")
    if sim.shape[0] < 2:
        raise ValueError("at least 2 baseline runs are required")
    if not np.allclose(sim, sim.T, atol=1e-9):
        raise ValueError(
            "baseline_sim is not symmetric. Symmetrize it first, for example "
            "(S + S.T) / 2, and compute the new output's similarities the same way."
        )
    np.fill_diagonal(sim, -np.inf)
    return sim.max(axis=1)


# ---------------------------------------------------------------------------
# Method A: fixed threshold (the clustering cut-off)
# ---------------------------------------------------------------------------
def method_a_fixed_threshold(
    new_sims,
    labels=None,
    threshold: float = 0.85,
    linkage: str = "single",
) -> dict:
    """Outlier test against the clustering cut-off.

    Parameters
    ----------
    new_sims : similarity of the new output to each baseline run (length n).
    labels   : cluster label of each baseline run (length n). Optional for
               linkage='single', required for 'average' and 'complete'.
    threshold: similarity cut-off used for the clustering.
    linkage  : 'single'   the new output joins a cluster if its similarity to
                          at least one member is >= threshold. Equivalent to
                          the rule "all similarities < threshold -> outlier".
               'average'  mean similarity to the members >= threshold.
               'complete' similarity to every member >= threshold.
               Use the linkage of the clustering to reproduce its rule.

    Returns
    -------
    dict with
      max_similarity       highest similarity to any baseline run
      nearest_index        position of that baseline run
      nearest_cluster      its cluster label (None without labels)
      threshold, linkage   settings used
      best_cluster         cluster with the highest score under the linkage
      best_cluster_score   that score
      assigned_cluster     best_cluster if its score >= threshold, else None
      is_outlier           True if no cluster accepts the new output
    """
    sims = np.asarray(new_sims, dtype=float).ravel()
    if sims.size == 0:
        raise ValueError("new_sims is empty")
    if linkage not in _LINKAGE_AGG:
        raise ValueError("linkage must be 'single', 'average' or 'complete'")

    nearest = int(np.argmax(sims))
    max_sim = float(sims[nearest])

    if labels is None:
        if linkage != "single":
            raise ValueError("labels are required for linkage='%s'" % linkage)
        accepted = max_sim >= threshold
        return {
            "max_similarity": max_sim,
            "nearest_index": nearest,
            "nearest_cluster": None,
            "threshold": float(threshold),
            "linkage": linkage,
            "best_cluster": None,
            "best_cluster_score": max_sim,
            "assigned_cluster": None,
            "is_outlier": not accepted,
        }

    labels = np.asarray(labels, dtype=object).ravel()
    if labels.size != sims.size:
        raise ValueError("labels and new_sims must have the same length")

    scores = pd.Series(sims).groupby(labels, sort=False).agg(_LINKAGE_AGG[linkage])
    best_cluster = scores.idxmax()
    best_score = float(scores.loc[best_cluster])
    accepted = best_score >= threshold
    return {
        "max_similarity": max_sim,
        "nearest_index": nearest,
        "nearest_cluster": labels[nearest],
        "threshold": float(threshold),
        "linkage": linkage,
        "best_cluster": best_cluster,
        "best_cluster_score": best_score,
        "assigned_cluster": best_cluster if accepted else None,
        "is_outlier": not accepted,
    }


# ---------------------------------------------------------------------------
# Method B: data-derived threshold (row maximum, then minimum)
# ---------------------------------------------------------------------------
def method_b_data_threshold(
    baseline_sim,
    new_sims,
    labels=None,
    min_cluster_size: int = 2,
    kth_smallest: int = 1,
) -> dict:
    """Outlier test against a threshold computed from the baseline runs.

    Step 1  row maximum of `baseline_sim`, diagonal excluded: the
            nearest-neighbour similarity of every baseline run.
    Step 2  the smallest of those values is the threshold (the most isolated
            baseline run).
    Test    the new output is an outlier if its highest similarity to the
            baseline runs is below the threshold.

    Parameters
    ----------
    baseline_sim     : n x n similarity matrix of the baseline runs.
    new_sims         : similarity of the new output to each baseline run.
    labels           : cluster label of each baseline run. With labels, runs
                       in clusters smaller than `min_cluster_size` are left
                       out of step 2. A baseline run that sits alone has a
                       low nearest-neighbour similarity and would pull the
                       threshold down.
    min_cluster_size : smallest cluster that contributes to the threshold.
                       Use 1 to keep every run.
    kth_smallest     : 1 = minimum. 2 = second smallest, a more robust choice
                       if one baseline run is nearly isolated.

    Returns
    -------
    dict with
      max_similarity   highest similarity of the new output to a baseline run
      threshold        data-derived threshold (NaN if no run qualifies)
      n_reference      number of baseline runs used for the threshold
      p_value          (count of reference values <= max_similarity + 1)
                       / (n_reference + 1). Smallest possible value is
                       1 / (n_reference + 1). Approximate, since the cluster
                       labels come from the same baseline.
      is_outlier       True / False, or None if no threshold is available
    """
    nn = baseline_nn_similarity(baseline_sim)
    sims = np.asarray(new_sims, dtype=float).ravel()
    if sims.size != nn.size:
        raise ValueError("new_sims and baseline_sim must cover the same runs")
    if kth_smallest < 1:
        raise ValueError("kth_smallest must be >= 1")

    if labels is None:
        eligible = np.ones(nn.size, dtype=bool)
    else:
        labels = np.asarray(labels, dtype=object).ravel()
        if labels.size != nn.size:
            raise ValueError("labels and baseline_sim must cover the same runs")
        sizes = pd.Series(labels).map(pd.Series(labels).value_counts()).to_numpy()
        eligible = sizes >= min_cluster_size

    max_sim = float(sims.max())
    reference = np.sort(nn[eligible])
    if reference.size == 0:
        return {
            "max_similarity": max_sim,
            "threshold": float("nan"),
            "n_reference": 0,
            "p_value": float("nan"),
            "is_outlier": None,
        }

    threshold = float(reference[min(kth_smallest, reference.size) - 1])
    p_value = (int(np.sum(reference <= max_sim)) + 1) / (reference.size + 1)
    return {
        "max_similarity": max_sim,
        "threshold": threshold,
        "n_reference": int(reference.size),
        "p_value": float(p_value),
        "is_outlier": bool(max_sim < threshold),
    }


# ---------------------------------------------------------------------------
# Both methods together
# ---------------------------------------------------------------------------
def assess_new_output(
    new_sims,
    baseline_sim,
    labels=None,
    threshold: float = 0.85,
    linkage: str = "single",
    min_cluster_size: int = 2,
    kth_smallest: int = 1,
) -> dict:
    """Run Method A and Method B for one new output and combine them.

    zone
      outside  Method A outlier (primary rule: it is the cluster definition)
      edge     accepted by Method A, flagged by Method B
      inside   accepted by both
    """
    a = method_a_fixed_threshold(new_sims, labels, threshold, linkage)
    b = method_b_data_threshold(baseline_sim, new_sims, labels, min_cluster_size, kth_smallest)

    if a["is_outlier"]:
        zone = "outside"
    elif b["is_outlier"]:
        zone = "edge"
    else:
        zone = "inside"

    return {
        "max_similarity": a["max_similarity"],
        "nearest_index": a["nearest_index"],
        "nearest_cluster": a["nearest_cluster"],
        "a_threshold": a["threshold"],
        "a_cluster_score": a["best_cluster_score"],
        "a_assigned_cluster": a["assigned_cluster"],
        "a_is_outlier": a["is_outlier"],
        "b_threshold": b["threshold"],
        "b_n_reference": b["n_reference"],
        "b_p_value": b["p_value"],
        "b_is_outlier": b["is_outlier"],
        "zone": zone,
    }


_RESULT_COLUMNS = [
    "max_similarity",
    "nearest_baseline_index",
    "nearest_cluster",
    "a_threshold",
    "a_cluster_score",
    "a_assigned_cluster",
    "a_is_outlier",
    "b_threshold",
    "b_n_reference",
    "b_p_value",
    "b_is_outlier",
    "zone",
    "note",
]
_OBJECT_COLUMNS = {
    "nearest_baseline_index",
    "nearest_cluster",
    "a_assigned_cluster",
    "a_is_outlier",
    "b_is_outlier",
    "zone",
    "note",
}


def assess_table(
    baseline_df: pd.DataFrame,
    new_df: pd.DataFrame,
    text_col: str,
    sim_fn: SimFn,
    label_col: Optional[str] = None,
    group_cols: Optional[Sequence[str]] = None,
    threshold: float = 0.85,
    linkage: str = "single",
    min_cluster_size: int = 2,
    kth_smallest: int = 1,
    symmetrize: str = "mean",
) -> pd.DataFrame:
    """Assess every row of `new_df` against the matching baseline runs.

    Parameters
    ----------
    baseline_df : one row per baseline run. Columns: `text_col`, optionally
                  `label_col` (cluster label from the clustering step) and
                  the `group_cols`.
    new_df      : one row per new output. Columns: `text_col` and the
                  `group_cols`.
    text_col    : column with the output text, same name in both tables.
    sim_fn      : sim_fn(text_a, text_b) -> similarity in [0, 1]. Pass the
                  function used for the clustering.
    label_col   : cluster label column in `baseline_df`. Without it Method A
                  uses the rule "all similarities < threshold -> outlier" and
                  Method B keeps every baseline run.
    group_cols  : columns that split the data into independent baselines,
                  for example ["Extractor"] or ["Extractor", "field"]. A new
                  output is compared only with baseline runs of its own group.
                  Group columns must not contain missing values.

    Returns
    -------
    `new_df` with the result columns appended (see `assess_new_output`).
    `nearest_baseline_index` is the index label of the nearest baseline run
    in `baseline_df`. `note` is filled if a row could not be assessed.
    """
    group_cols = list(group_cols or [])
    clash = [c for c in _RESULT_COLUMNS if c in new_df.columns]
    if clash:
        raise ValueError("new_df already has result columns: %s" % clash)

    if group_cols:
        grouped = baseline_df.groupby(group_cols, sort=False)
        base_groups = {
            (key if isinstance(key, tuple) else (key,)): frame for key, frame in grouped
        }
    else:
        base_groups = {(): baseline_df}

    cache = {}

    def prepare(key):
        if key not in cache:
            frame = base_groups.get(key)
            if frame is None or len(frame) < 2:
                cache[key] = None
            else:
                texts = frame[text_col].tolist()
                cache[key] = {
                    "texts": texts,
                    "sim": pairwise_similarity(texts, sim_fn, symmetrize),
                    "labels": frame[label_col].to_numpy(dtype=object) if label_col else None,
                    "index": frame.index.to_numpy(),
                }
        return cache[key]

    rows = []
    for _, row in new_df.iterrows():
        key = tuple(row[c] for c in group_cols)
        base = prepare(key)
        if base is None:
            result = {c: None for c in _RESULT_COLUMNS}
            result["b_n_reference"] = 0
            result["note"] = "fewer than 2 baseline runs for this group"
            rows.append(result)
            continue
        new_sims = similarity_to_baseline(row[text_col], base["texts"], sim_fn, symmetrize)
        res = assess_new_output(
            new_sims, base["sim"], base["labels"], threshold, linkage, min_cluster_size, kth_smallest
        )
        res["nearest_baseline_index"] = base["index"][res.pop("nearest_index")]
        notes = []
        if not _clean(row[text_col]).strip():
            notes.append("new output is empty")
        if not res["b_n_reference"]:
            notes.append("no baseline cluster of the minimum size: Method B not available")
        res["note"] = "; ".join(notes) or None
        rows.append(res)

    # Label, index and flag columns stay as objects, so integer cluster labels
    # and True/False are not turned into floats by a missing value.
    results = pd.DataFrame(
        {
            c: pd.Series(
                [r[c] for r in rows],
                index=new_df.index,
                dtype=object if c in _OBJECT_COLUMNS else None,
            )
            for c in _RESULT_COLUMNS
        }
    )
    return pd.concat([new_df, results], axis=1)


# ---------------------------------------------------------------------------
# Reference similarity: Monge-Elkan with Jaro-Winkler
# ---------------------------------------------------------------------------
# Provided for convenience and for the demo below. If the clustering used a
# different Monge-Elkan implementation or a different text normalisation
# (stemming, stop-word removal), pass that function as `sim_fn` instead:
# the 0.85 cut-off is valid only for the function it was set on.
_TOKEN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list:
    return _TOKEN.findall(_clean(text).lower())


def _jaro(s1: str, s2: str) -> float:
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    if not len1 or not len2:
        return 0.0
    window = max(max(len1, len2) // 2 - 1, 0)
    hit1, hit2 = [False] * len1, [False] * len2
    matches = 0
    for i, ch in enumerate(s1):
        for j in range(max(0, i - window), min(len2, i + window + 1)):
            if not hit2[j] and s2[j] == ch:
                hit1[i] = hit2[j] = True
                matches += 1
                break
    if not matches:
        return 0.0
    transpositions, k = 0, 0
    for i in range(len1):
        if hit1[i]:
            while not hit2[k]:
                k += 1
            if s1[i] != s2[k]:
                transpositions += 1
            k += 1
    transpositions //= 2
    return (matches / len1 + matches / len2 + (matches - transpositions) / matches) / 3.0


def jaro_winkler(s1: str, s2: str, prefix_weight: float = 0.1) -> float:
    """Jaro-Winkler similarity in [0, 1] (prefix up to 4, boost above 0.7)."""
    jaro = _jaro(s1, s2)
    if jaro <= 0.7:
        return jaro
    prefix = 0
    for a, b in zip(s1[:4], s2[:4]):
        if a != b:
            break
        prefix += 1
    return jaro + prefix * prefix_weight * (1.0 - jaro)


def monge_elkan(
    text_a: str,
    text_b: str,
    inner: Callable[[str, str], float] = jaro_winkler,
    tokenizer: Callable[[str], list] = _tokenize,
    symmetric: bool = True,
) -> float:
    """Monge-Elkan similarity between two texts.

    One direction: for every token of `text_a`, the best `inner` similarity
    to a token of `text_b`, averaged over the tokens of `text_a`.
    symmetric=True returns the mean of the two directions.
    """
    tokens_a, tokens_b = tokenizer(text_a), tokenizer(text_b)
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0

    def one_way(source, target):
        return sum(max(inner(s, t) for t in target) for s in source) / len(source)

    forward = one_way(tokens_a, tokens_b)
    if not symmetric:
        return forward
    return (forward + one_way(tokens_b, tokens_a)) / 2.0


# ---------------------------------------------------------------------------
# Foundry usage (templates, not run inside Foundry)
# ---------------------------------------------------------------------------
# 1) Code Workspaces (Jupyter) or any code with pandas DataFrames
#
#     from cluster_membership import assess_table
#
#     result = assess_table(
#         baseline_df,                 # 30 baseline runs, with the cluster label
#         perturbed_df,                # outputs for the perturbed inputs
#         text_col="summary",
#         sim_fn=my_monge_elkan,       # the function used for the clustering
#         label_col="cluster",
#         group_cols=["Extractor"],    # omit for a single baseline
#         threshold=0.85,
#         linkage="single",            # or the linkage of the clustering
#     )
#
# 2) Code Repositories, Python transform on a single node
#
#     from transforms.api import transform, Input, Output
#     from myproject.cluster_membership import assess_table
#     from myproject.similarity import my_monge_elkan
#
#     @transform.using(
#         out=Output("/path/to/perturbation_membership"),
#         baseline=Input("/path/to/baseline_runs_clustered"),
#         perturbed=Input("/path/to/perturbed_outputs"),
#     )
#     def compute(out, baseline, perturbed):
#         result = assess_table(
#             baseline.pandas(),
#             perturbed.pandas(),
#             text_col="summary",
#             sim_fn=my_monge_elkan,
#             label_col="cluster",
#             group_cols=["Extractor"],
#             threshold=0.85,
#         )
#         out.write_pandas(result)
#
# 3) Older repositories without `transform.using`
#
#     from transforms.api import transform_pandas, Input, Output
#
#     @transform_pandas(
#         Output("/path/to/perturbation_membership"),
#         baseline=Input("/path/to/baseline_runs_clustered"),
#         perturbed=Input("/path/to/perturbed_outputs"),
#     )
#     def compute(baseline, perturbed):
#         return assess_table(baseline, perturbed, text_col="summary",
#                             sim_fn=my_monge_elkan, label_col="cluster",
#                             group_cols=["Extractor"], threshold=0.85)


if __name__ == "__main__":
    # Synthetic demo: 8 baseline runs, 3 new outputs.
    baseline_texts = [
        "The claimant alleges water damage to the kitchen after a pipe burst on March 3.",
        "The claimant alleges water damage to the kitchen following a pipe burst on March 3.",
        "Claimant alleges water damage to the kitchen after a burst pipe on March 3.",
        "The claimant alleges water damage in the kitchen after a pipe burst on March 3.",
        "The claimant alleges kitchen water damage after a pipe burst on March 3.",
        "Heavy rainfall flooded the basement; coverage review is pending with the adjuster.",
        "Heavy rainfall flooded the basement and coverage review is pending with the adjuster.",
        "Policy documents were received and no loss details are available yet.",
    ]
    cutoff = 0.85
    sim = pairwise_similarity(baseline_texts, monge_elkan)

    # Demo labels: connected groups at the cut-off (single linkage).
    labels = list(range(len(baseline_texts)))
    for i in range(len(labels)):
        for j in range(len(labels)):
            if sim[i, j] >= cutoff and labels[i] != labels[j]:
                old, new = labels[j], labels[i]
                labels = [new if lab == old else lab for lab in labels]

    baseline = pd.DataFrame({"summary": baseline_texts, "cluster": labels})
    perturbed = pd.DataFrame(
        {
            "perturbation": ["typo in input", "reordered input", "entity swapped"],
            "summary": [
                "The claimant alleges water damage to the kitchen after a pipe burst on March 3.",
                "On March 3 a pipe burst and the claimant alleges damage from water to the kitchen area.",
                "The insured reports theft of a vehicle from a parking garage in April.",
            ],
        }
    )
    out = assess_table(baseline, perturbed, "summary", monge_elkan, label_col="cluster", threshold=cutoff)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("baseline clusters:", labels)
    print("baseline nearest-neighbour similarity:", np.round(baseline_nn_similarity(sim), 3))
    print(
        out[
            ["perturbation", "max_similarity", "a_assigned_cluster", "a_is_outlier",
             "b_threshold", "b_p_value", "b_is_outlier", "zone"]
        ].round(3).to_string(index=False)
    )
