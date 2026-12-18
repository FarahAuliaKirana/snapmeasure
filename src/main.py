"""Aplikasi pengukur panjang dan lebar HP dari foto.

Semua foto :  python src/main.py
Satu foto  :  python src/main.py --foto "dataset/raw/terang_r30_d40.jpg"
              (menampilkan tahapan program, cocok untuk demo)

Foto  : dataset/raw/<cahaya>_r<rotasi>_d<jarak>.jpg   contoh: terang_r30_d40.jpg
        HP dan marker ada di foto yang sama, jadi setiap foto punya skala sendiri.
"""
import argparse
import re
import textwrap
import time
from pathlib import Path

import cv2
import numpy as np

from calibration import MAX_TILT, get_scale, load_ground_truth, rectify
from evaluate import DIMS, evaluate, write_csv
from measurement import annotate, measure, samarkan_label
from segmentation import METHODS, segment

ROOT = Path(__file__).resolve().parents[1]
PERSPEKTIF = False  # True: luruskan foto dengan homografi dari marker (--perspektif)
NAME = re.compile(r"^(?:ms_)?(terang|gelap|redup|samping)_r(\d+)_d(\d+)$", re.I)
MAX_SIDE = 2000  # foto dikecilkan supaya parameter berlaku sama untuk semua HP kamera


def read_image(path):
    if path.suffix.lower() == ".heic":
        import pillow_heif  # hanya perlu untuk foto iPhone
        rgb = np.array(pillow_heif.open_heif(path).to_pillow().convert("RGB"))
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("photo could not be read")
    f = MAX_SIDE / max(img.shape[:2])
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img


def save_image(path, img):
    cv2.imencode(".jpg", img)[1].tofile(path)


def process(path, method, hp, gt, img_dir):
    light, rot, dist = NAME.match(path.stem).groups()
    row = {"file": path.name, "cahaya": light.lower().replace("gelap", "redup"), "rotasi": int(rot), "jarak_cm": int(dist),
           "metode": method, "status": "ok", "catatan": "", "mm_per_pixel": ""}
    for d in DIMS:
        row.update({f"{d}_mm": "", f"{d}_asli_mm": round(gt[d], 2), f"error_{d}": ""})
    start = time.perf_counter()
    mask = None
    try:
        img = read_image(path)
        start = time.perf_counter()  # waktu membaca file tidak dihitung
        scale, marker, tilt = get_scale(img)
        if PERSPEKTIF:
            img, marker = rectify(img, marker)
        row["mm_per_pixel"] = round(scale, 5)
        if tilt > MAX_TILT:
            row["catatan"] = "camera is probably tilted"
        mask = segment(img, method, hp, marker)
        size, box = measure(mask, img, scale)
        for d in DIMS:
            row[f"{d}_mm"] = round(size[d], 2)
            row[f"error_{d}"] = round(size[d] - gt[d], 2)
        row["runtime_ms"] = round((time.perf_counter() - start) * 1000, 1)
        save_image(img_dir / f"{path.stem}_{method}.jpg",
                   annotate(samarkan_label(img, box), size, box, method))
    except ValueError as e:
        row.update(status="gagal", catatan=str(e),
                   runtime_ms=round((time.perf_counter() - start) * 1000, 1))
    if mask is not None:
        save_image(img_dir / f"{path.stem}_{method}_mask.jpg", mask)
    return row


def demo(path, hp, out, tampil):
    """Ukur satu foto, lalu tampilkan tahapannya. Nama file boleh bebas."""
    import matplotlib
    matplotlib.use("TkAgg" if tampil else "Agg", force=True)
    import matplotlib.pyplot as plt

    img = read_image(path)
    scale, marker, tilt = get_scale(img)
    if PERSPEKTIF:
        img, marker = rectify(img, marker)
    print(f"Scale: {scale:.4f} mm/pixel")
    if tilt > MAX_TILT:
        print("Warning: camera is probably tilted")

    fig, axes = plt.subplots(1, 5, figsize=(15, 5), layout="constrained")
    hasil_metode = []
    for m in METHODS:
        mask = segment(img, m, hp, marker)
        try:
            size, box = measure(mask, img, scale)
            hasil_metode.append((m, mask, size, box, f"{size['panjang']:.1f} x {size['lebar']:.1f} mm"))
        except ValueError as e:
            hasil_metode.append((m, mask, None, None, f"FAILED: {e}"))
    # Stiker di belakang HP (berisi IMEI) diburamkan di semua gambar yang ditampilkan
    kotak = next((h[3] for h in hasil_metode if h[3] is not None), None)
    tampil_img = img if kotak is None else samarkan_label(img, kotak)
    foto = tampil_img.copy()
    cv2.polylines(foto, [np.int32(marker)], True, (0, 0, 230), 8)
    panels = [("Photo and marker", foto)]
    for m, mask, size, box, teks in hasil_metode:
        hasil = tampil_img if size is None else annotate(samarkan_label(img, box), size, box, m)
        print(f"{m:<10}{teks}")
        panels += [(f"{m.capitalize()} mask", mask), (f"{m.capitalize()}\n{textwrap.fill(teks, 26)}", hasil)]
    for ax, (judul, gbr) in zip(axes, panels):
        ax.imshow(gbr if gbr.ndim == 2 else gbr[:, :, ::-1], cmap="gray")
        ax.set_title(judul)
        ax.axis("off")
    out.mkdir(parents=True, exist_ok=True)
    simpan = out / f"demo_{path.stem}.png"
    fig.savefig(simpan, dpi=130)
    print(f"Image saved: {simpan}")
    if tampil:
        plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--foto", type=Path, help="measure one photo and show each step")
    p.add_argument("--tanpa-jendela", action="store_true", help="with --foto: save the image without opening a window")
    p.add_argument("--raw", type=Path, default=ROOT / "dataset/raw")
    p.add_argument("--gt", type=Path, default=ROOT / "dataset/annotations/ground_truth.csv")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--perspektif", action="store_true",
                   help="correct perspective with a homography from the marker corners")
    p.add_argument("--hp", choices=("gelap", "terang"), default="gelap", help="object colour (gelap = dark, terang = light)")
    a = p.parse_args()
    global PERSPEKTIF
    PERSPEKTIF = PERSPEKTIF or a.perspektif

    if a.foto:
        if not a.foto.is_file():
            raise SystemExit(f"Photo not found: {a.foto}")
        try:
            return demo(a.foto, a.hp, a.out, not a.tanpa_jendela)
        except ValueError as e:
            raise SystemExit(f"Photo could not be measured: {e}")

    gt = load_ground_truth(a.gt)
    photos = sorted(f for f in a.raw.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic"))
    for f in photos:
        if not NAME.match(f.stem):
            print(f"SKIPPED, file name does not match the format: {f.name}")
    photos = [f for f in photos if NAME.match(f.stem)]
    if not photos:
        raise SystemExit(f"No photos with a matching name in {a.raw}")

    img_dir = a.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in photos:
        for m in METHODS:
            r = process(f, m, a.hp, gt, img_dir)
            rows.append(r)
            hasil = (f"{r['panjang_mm']} x {r['lebar_mm']} mm" if r["status"] == "ok" else "FAILED")
            print(f"{f.name:<24}{m:<10}{hasil}  {r['catatan']}")
    write_csv(a.out / "metrics.csv", rows)
    evaluate(rows, gt, a.out)
    print(f"\nDone. See {a.out}")


if __name__ == "__main__":
    main()
