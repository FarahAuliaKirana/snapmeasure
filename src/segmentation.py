"""Segmentasi: memisahkan HP dari alas dengan dua metode."""
import cv2
import numpy as np

METHODS = ("otsu", "adaptive")

BLUR_KSIZE = 7        # ganjil
BLOCK_SIZE = 151      # ganjil, khusus adaptive
ADAPTIVE_C = 10       # khusus adaptive
OPEN_KSIZE = 5        # menghapus bintik kecil
MARKER_AREA = 1.9     # area yang dihapus = 1,9 kali marker (marker + balok ganjalan)
CLOSE_KSIZE = 9       # menutup celah kecil


def segment(img, method, hp="gelap", marker=None):
    """Return mask biner 0/255: HP putih, alas hitam. marker = 4 sudut marker, dihapus dari mask."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (BLUR_KSIZE, BLUR_KSIZE), 0)

    # HP gelap di alas putih -> INV. HP terang di alas hitam -> tanpa INV.
    mode = cv2.THRESH_BINARY_INV if hp == "gelap" else cv2.THRESH_BINARY

    if method == "otsu":
        _, mask = cv2.threshold(gray, 0, 255, mode + cv2.THRESH_OTSU)
    elif method == "adaptive":
        c = ADAPTIVE_C if hp == "gelap" else -ADAPTIVE_C
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     mode, BLOCK_SIZE, c)
    else:
        raise ValueError(f"metode tidak dikenal: {method}")

    if marker is not None:
        mid = marker.mean(axis=0)
        cv2.fillConvexPoly(mask, np.int32(mid + (marker - mid) * MARKER_AREA), 0)

    k_open = np.ones((OPEN_KSIZE, OPEN_KSIZE), np.uint8)
    k_close = np.ones((CLOSE_KSIZE, CLOSE_KSIZE), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
