"""Kalibrasi: mencari marker dan menghitung skala pixel -> mm."""
import csv

import cv2
import numpy as np

MARKER_MM = 38.0  # sisi kotak hitam marker hasil cetak, diukur dari ujung ke ujung

ARUCO_DICT = cv2.aruco.DICT_4X4_50
MARKER_ID = 0
MAX_TILT = 1.04  # rasio sisi terpanjang/terpendek marker; di atas ini foto dianggap miring


def get_scale(img):
    """Return (mm_per_pixel, corners 4x2, tilt). Melempar ValueError kalau marker tidak ada."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or MARKER_ID not in ids.flatten():
        raise ValueError("marker not detected")

    c = corners[list(ids.flatten()).index(MARKER_ID)].reshape(4, 2)
    sides = np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)
    mm_per_pixel = MARKER_MM / sides.mean()
    tilt = float(sides.max() / sides.min())
    return float(mm_per_pixel), c, tilt


def load_ground_truth(path):
    """Baca ground_truth.csv -> {'panjang': mm, 'lebar': mm} (rata-rata dua pengukur)."""
    gt = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            vals = [row["pengukur_1_mm"], row["pengukur_2_mm"]]
            vals = [float(v) for v in vals if v and v.strip()]
            if not vals:
                raise SystemExit(f"Fill in the true size of '{row['dimensi']}' in {path}")
            gt[row["dimensi"].strip()] = sum(vals) / len(vals)
    return gt
