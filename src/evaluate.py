"""Evaluasi: MAE, bias, konsistensi, dan grafik."""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DIMS = ("panjang", "lebar")
COLORS = {"otsu": "#257de0", "adaptive": "#f47230"}
LABELS = {"otsu": "Otsu", "adaptive": "Adaptive"}
NAMA_EN = {"panjang": "Length", "lebar": "Width", "terang": "bright", "redup": "dim", "samping": "side"}


def summarize(rows, group_key=None):
    """Hitung metrik per metode (dan per kelompok, misalnya 'cahaya')."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["metode"], r[group_key] if group_key else "semua")].append(r)
    out = []
    for (method, group), items in sorted(groups.items(), key=lambda t: (str(t[0][1]), t[0][0])):
        ok = [r for r in items if r["status"] == "ok"]
        s = {"pembanding": group_key or "keseluruhan", "kelompok": group, "metode": method,
             "jumlah_foto": len(items), "gagal": len(items) - len(ok)}
        for d in DIMS:
            e = np.array([r[f"error_{d}"] for r in ok], dtype=float)
            s[f"mae_{d}"] = round(float(np.abs(e).mean()), 3) if len(e) else ""
            s[f"bias_{d}"] = round(float(e.mean()), 3) if len(e) else ""
            s[f"std_{d}"] = round(float(e.std(ddof=1)), 3) if len(e) > 1 else ""
        out.append(s)
    return out


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def plot_mae(summary, group_key, order, title, path):
    """Grafik batang MAE per kelompok, satu panel untuk tiap dimensi."""
    rows = {(s["kelompok"], s["metode"]): s for s in summary if s["pembanding"] == group_key}
    groups = [g for g in order if any(k[0] == g for k in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, d in zip(axes, DIMS):
        for i, m in enumerate(COLORS):
            for x, g in enumerate(groups):
                v = rows.get((g, m), {}).get(f"mae_{d}", "")
                pos = x + (i - 0.5) * 0.36
                if v == "":
                    ax.text(pos, 0, "failed", ha="center", va="bottom", fontsize=8)
                    continue
                ax.bar(pos, v, 0.33, color=COLORS[m])
                ax.text(pos, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(groups)), [NAMA_EN.get(str(g), str(g)) for g in groups])
        ax.set_title(NAMA_EN[d], fontsize=10)
        _style(ax)
    axes[0].set_ylabel("MAE (mm)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in COLORS]
    fig.legend(handles, [LABELS[m] for m in COLORS], loc="outside lower center",
               ncols=2, frameon=False)
    fig.suptitle(title)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_consistency(rows, gt, path):
    """Semua hasil ukur dibandingkan garis ukuran asli."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    rng = np.random.default_rng(0)
    for ax, d in zip(axes, DIMS):
        for x, m in enumerate(COLORS):
            v = np.array([r[f"{d}_mm"] for r in rows if r["metode"] == m and r["status"] == "ok"],
                         dtype=float)
            ax.scatter(x + rng.uniform(-0.15, 0.15, len(v)), v, s=40, color=COLORS[m],
                       edgecolor="white", lw=1)
        ax.axhline(gt[d], color="#191919", lw=1.2, ls="--")
        ax.set_title(f"{NAMA_EN[d]} (dashed line = true size, {gt[d]:.1f} mm)", fontsize=10)
        ax.set_xticks(range(len(COLORS)), [LABELS[m] for m in COLORS])
        ax.set_xlim(-0.5, len(COLORS) - 0.5)
        ax.set_ylabel("Measured size (mm)")
        _style(ax)
    fig.suptitle("Measurement consistency: one dot = one photo")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(rows, gt, out_dir):
    """Tulis summary.csv dan grafik, lalu cetak ringkasan."""
    summary = summarize(rows)
    for key in ("cahaya", "jarak_cm", "rotasi"):
        summary += summarize(rows, key)
    write_csv(out_dir / "summary.csv", summary)

    plot_mae(summary, "cahaya", ["terang", "redup", "samping"],
             "Measurement error by lighting condition", out_dir / "grafik_cahaya.png")
    plot_mae(summary, "jarak_cm", sorted({r["jarak_cm"] for r in rows}),
             "Measurement error by camera distance (cm)", out_dir / "grafik_jarak.png")
    plot_consistency(rows, gt, out_dir / "grafik_konsistensi.png")

    print(f"\n{'method':<10}{'photos':>7}{'failed':>7}{'MAE length':>12}{'MAE width':>11}")
    for s in summary[:2]:
        print(f"{s['metode']:<10}{s['jumlah_foto']:>7}{s['gagal']:>7}"
              f"{s['mae_panjang']!s:>12}{s['mae_lebar']!s:>11}")
