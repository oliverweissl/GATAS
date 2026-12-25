"""Shared by the notebooks: loading of the results, paired tests and LaTeX formatting."""
import json
import os
import shutil
from glob import glob

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

OUTPUTS = os.environ.get("OUTPUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs"))
MODELS = {"whisper-tiny": "Whisper", "wav2vec2-large": "wav2vec2"}
METHODS = {"GATAS": r"\tool", "Waveform": r"\wv", "SMACK_untargeted": r"\smack{}$^\ddagger$", "SMACK": r"\smack", "ALIF": r"\alif", "PGD": r"\pgd"}
ALPHA = 0.05

os.makedirs("_tables", exist_ok=True)
os.makedirs("_figures", exist_ok=True)


# -- results -----------------------------------------------------------------------------------------------------------

def load_all(models=tuple(MODELS), methods=tuple(METHODS)) -> pd.DataFrame:
    """One row per model, method and sentence, from the latest run of each method."""
    rows = []
    for model in models:
        for method in methods:
            runs = sorted(glob(os.path.join(OUTPUTS, "results", method, "harvard", f"{model}*")))
            for path in sorted(glob(os.path.join(runs[-1], "**", "evaluation.json"), recursive=True)) if runs else []:
                with open(path) as f:
                    e = json.load(f)
                s = e["scores"]
                rows.append({"model": model, "method": method, "sentence": e["sentence_id"], "text": e["gt_text"], "transcription": e["transcription"],
                             "clean_ok": e["original_passes"], "found": e["success"], "wer": s["WER"], "semantic": s["SEMANTIC_DISTANCE"],
                             "spectrogram": s["SPECTROGRAM_DISTANCE"], "utmos": s["UTMOS"], "utmos_reference": s["UTMOS_ORIGINAL"],
                             "seconds": e["elapsed_seconds"], "queries": e["queries"], "scale": e.get("scale"), "folder": os.path.dirname(path)})
    if not rows:
        raise FileNotFoundError(f"no evaluated results of {methods} in {OUTPUTS} (run ./run.sh experiments)")
    return pd.DataFrame(rows)


def exclude_clean_failures(results: pd.DataFrame) -> pd.DataFrame:
    """Drop a sentence for all methods of a model if the model already fails on the clean audio of any of them."""
    return results[results.groupby(["model", "sentence"]).clean_ok.transform("all")].reset_index(drop=True)


def load(models=tuple(MODELS), methods=tuple(METHODS), threshold: float = None) -> pd.DataFrame:
    """Results without clean failures, with the column `valid`: found and m-valid."""
    results = exclude_clean_failures(load_all(models, methods))
    results["valid"] = results.found & (results.utmos >= (threshold or m_valid_threshold()))
    return results


def m_valid_threshold() -> float:
    """Lower bound of the central 95% UTMOS interval of the reference audio (sentences that the first model transcribes correctly)."""
    results = exclude_clean_failures(load_all(models=(next(iter(MODELS)),)))
    return float(np.percentile(results[results.method == "GATAS"].utmos_reference, 2.5))


def llm_verdicts(results: pd.DataFrame) -> list:
    """Verdict (preserved / changed / garbled) of scripts/judge_meaning.py for every row."""
    with open(os.path.join(OUTPUTS, "semantic_scores.json")) as f:
        cache = json.load(f)
    return [cache[json.dumps(pair)]["llm3:gemma4:31b"] for pair in zip(results.text, results.transcription)]


# -- statistics --------------------------------------------------------------------------------------------------------

def bootstrap_ci(x, n_boot: int = 5000, seed: int = 0) -> np.ndarray:
    x, rng = np.asarray(x, dtype=float), np.random.default_rng(seed)
    return np.quantile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)], [0.025, 0.975])


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple:
    p, d = k / n, 1 + z ** 2 / n
    center, half = (p + z ** 2 / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return center - half, center + half


def holm(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def compare(results: pd.DataFrame, reference: str, measure: str, higher_is_better: bool) -> pd.DataFrame:
    """Is `reference` better than each other method of one model? Paired by sentence, one-sided, Holm-corrected over the methods:
    exact McNemar test for rates, Wilcoxon signed-rank test otherwise. Columns: p, d (Cohen's d_z, positive: reference better)."""
    wide = results.pivot(index="sentence", columns="method", values=measure)
    rows = {}
    for method in wide.columns.drop(reference):
        pair = wide[[reference, method]].dropna().astype(float)
        diff = (pair[reference] - pair[method]) * (1 if higher_is_better else -1)
        wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
        if wins + losses == 0:
            p = 1.0
        elif results[measure].dtype == bool:
            p = binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue
        else:
            p = wilcoxon(diff, alternative="greater").pvalue
        rows[method] = {"p": p, "d": diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else np.nan}
    tests = pd.DataFrame(rows).T
    tests["p"] = holm(tests.p)
    return tests


# -- formatting --------------------------------------------------------------------------------------------------------

def bullet(effect: float, large: float, medium: float) -> str:
    """Empty, half or full circle for a small, medium or large effect (macros of the paper). It takes no width, so that the numbers stay aligned."""
    return r"\rlap{\,\effect" + ("large" if effect >= large else "medium" if effect >= medium else "small") + "}"


def shade(row: str) -> str:
    """Mark the table row of GATAS."""
    return r"\rowcolor{oursrow} " + row


def key(cell: str) -> str:
    """Mark the main result of a table."""
    return r"\cellcolor{ourskey}" + cell


def dz_bullet(test) -> str:
    """Bullet if the reference is significantly better, filled by the size of the paired d_z."""
    return bullet(test.d, 1.0, 0.5) if test.p < ALPHA and test.d > 0 else ""


def write_table(name: str, caption: str, label: str, columns: str, header: list, rows: list, wide: bool = False, fit: bool = True) -> None:
    """Write _tables/<name>.tex. header and rows are LaTeX lines; fit scales the table down to the text width."""
    env, width = ("table*", r"\textwidth") if wide else ("table", r"\columnwidth")
    begin = rf"\adjustbox{{max width={width}}}{{%" + "\n" if fit else r"\setlength{\tabcolsep}{3pt}" + "\n"
    lines = [rf"\begin{{{env}}}[t]", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\centering", r"\footnotesize",
             begin + rf"\begin{{tabular}}{{{columns}}}\toprule", *header, r"\midrule", *rows, r"\bottomrule",
             r"\end{tabular}" + ("}" if fit else ""), rf"\end{{{env}}}"]
    with open(f"_tables/{name}.tex", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def setup_plots() -> dict:
    """Use the fonts of the paper if LaTeX is installed. Returns the method names for plots."""
    import matplotlib.pyplot as plt
    latex = shutil.which("latex") is not None
    plt.rcParams.update({"text.usetex": latex, "font.family": "serif"})
    names = {"GATAS": "Gatas", "Waveform": "Waveform", "SMACK_untargeted": "Smack", "SMACK": "Smack", "ALIF": "Alif", "PGD": "Pgd"}
    return {m: (rf"\textsc{{{n}}}" if latex else n.upper()) + (r"$^\ddagger$" if m == "SMACK_untargeted" else "") for m, n in names.items()}
