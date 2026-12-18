"""Pengukuran: mencari kontur HP, menghitung ukuran, menggambar anotasi."""
import cv2
import numpy as np

MIN_AREA = 0.02         # luas minimal kontur: 2% dari foto
MIN_RECTANGULARITY = 0.85  # luas kontur / luas kotak; HP mendekati 1
BUANG_BAYANGAN = True  # False: hasil mentah, untuk perbandingan di laporan
TEPI = 30              # pixel tambahan di luar kotak


def find_phone(mask):
    """Return kontur HP. Melempar ValueError kalau tidak ada yang cocok."""
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    candidates = []
    for c in contours:
        c = cv2.convexHull(c)  # tutup lekukan akibat pantulan lampu
        area = cv2.contourArea(c)
        if area < MIN_AREA * h * w:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue  # menyentuh tepi foto: alas/meja, atau HP terpotong
        candidates.append((area, c))
    if not candidates:
        raise ValueError("kontur HP tidak ditemukan")

    area, c = max(candidates, key=lambda t: t[0])
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    if area / (rw * rh) < MIN_RECTANGULARITY:
        raise ValueError("kontur tidak berbentuk persegi panjang")
    return c


def cari_tepi(k):
    # k = kecerahan dari luar ke dalam HP
    # +10 supaya perubahan kecil di daerah yang hampir hitam tidak dianggap tepi
    turun = (k[:-4] + 10) / (k[4:] + 10)         # dibandingkan dengan 4 pixel lebih dalam
    tepi = None
    for i in range(len(turun)):
        if turun[i] > 1.45:
            tepi = i                             # penurunan tajam, simpan yang terakhir
        elif tepi is not None and turun[i] < 1 / 1.3:
            break                                # kecerahan naik lagi: sudah di badan HP
    if tepi is None:
        return TEPI                              # tidak ada penurunan, pakai tepi semula

    # Cari posisi tepatnya: pixel dengan penurunan paling curam
    awal = max(tepi - 4, 0)
    langkah = (k[:-1] + 10) / (k[1:] + 10)
    t = awal + int(np.argmax(langkah[awal:tepi + 4]))
    awal = max(t - 2, 0)
    tepi = awal + int(np.argmax(k[awal:t + 3] - k[awal + 1:t + 4]))

    # Bayangan hitam pekat (minimal 8 pixel): tepi HP ada di tempat kecerahan naik lagi
    if k[tepi + 1:tepi + 7].min() < 15:
        for j in range(tepi + 3, min(tepi + 45, len(k))):
            dasar = k[max(j - 6, tepi + 1):j].min()
            if (k[j] + 10) / (dasar + 10) > 1.45:
                return j - 0.5 if j - tepi >= 8 else tepi + 0.5
    return tepi + 0.5


def buang_bayangan(foto, kotak):
    (cx, cy), (w, h), sudut = kotak
    gray = cv2.GaussianBlur(cv2.cvtColor(foto, cv2.COLOR_BGR2GRAY), (3, 3), 0)

    # Putar foto supaya HP tegak lurus, lalu potong di sekitar HP
    putar = cv2.getRotationMatrix2D((cx, cy), sudut, 1)
    tegak = cv2.warpAffine(gray, putar, (gray.shape[1], gray.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    W, H = int(w) + 2 * TEPI, int(h) + 2 * TEPI
    potongan = cv2.getRectSubPix(tegak, (W, H), (cx, cy)).astype(float)

    # Kecerahan rata-rata (median) sepanjang arah x dan y, ujung HP tidak dipakai
    arah_x = np.median(potongan[int(H * 0.2):int(H * 0.8)], axis=0)
    arah_y = np.median(potongan[:, int(W * 0.2):int(W * 0.8)], axis=1)

    # Cari tepi HP dari keempat sisi, paling jauh 25% ke dalam
    nx, ny = TEPI + int(w * 0.25), TEPI + int(h * 0.25)
    kiri, kanan = cari_tepi(arah_x[:nx]), W - 1 - cari_tepi(arah_x[::-1][:nx])
    atas, bawah = cari_tepi(arah_y[:ny]), H - 1 - cari_tepi(arah_y[::-1][:ny])

    # Kembalikan 4 sudut kotak ke posisi di foto asli
    titik = np.float32([[[kiri, atas], [kanan, atas], [kanan, bawah], [kiri, bawah]]])
    titik += np.float32([cx - (W - 1) / 2, cy - (H - 1) / 2])
    return cv2.minAreaRect(cv2.transform(titik, cv2.invertAffineTransform(putar))[0])


def measure(mask, img, mm_per_pixel):
    """Return ({'panjang': mm, 'lebar': mm}, kotak 4x2)."""
    rect = cv2.minAreaRect(find_phone(mask))
    if BUANG_BAYANGAN:
        rect = buang_bayangan(img, rect)
    long_px, short_px = max(rect[1]), min(rect[1])
    size = {"panjang": long_px * mm_per_pixel, "lebar": short_px * mm_per_pixel}
    return size, cv2.boxPoints(rect)


def samarkan_label(img, box):
    """Return salinan foto dengan stiker di belakang HP diburamkan.

    Stiker berisi nomor IMEI. Letaknya selalu sama pada HP, yaitu di tengah
    lebar HP dan sekitar 2/3 panjang HP dari sisi kamera. Hanya gambar yang
    disimpan yang diburamkan, perhitungan ukuran tetap memakai foto asli.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b = np.float32(box)
    s1, s2 = b[1] - b[0], b[2] - b[1]
    sb_panjang, sb_lebar = (s1, s2) if np.linalg.norm(s1) > np.linalg.norm(s2) else (s2, s1)
    tengah = b.mean(axis=0)
    def kotak_di(pusat, setengah_panjang, setengah_lebar):
        area = np.zeros_like(gray)
        sudut = [pusat + a * setengah_panjang * sb_panjang + c * setengah_lebar * sb_lebar
                 for a, c in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
        cv2.fillConvexPoly(area, np.int32(sudut), 255)
        return area

    # Kamera bisa di ujung mana saja. Petunjuk utama: tengah stiker jauh lebih terang
    # dari badan HP. Kalau sama-sama terang karena pantulan, pakai ujung kamera,
    # yang lingkaran lensanya membuat variasi kecerahan paling besar.
    terang = [np.median(gray[kotak_di(tengah + a * 0.17 * sb_panjang, 0.08, 0.2) > 0]) for a in (1, -1)]
    if abs(terang[0] - terang[1]) > 30:
        arah = 1 if terang[0] > terang[1] else -1
    else:
        arah = max((1, -1), key=lambda a: gray[kotak_di(tengah - a * 0.38 * sb_panjang, 0.11, 0.4) > 0].std())
    area = kotak_di(tengah + arah * 0.17 * sb_panjang, 0.15, 0.33)
    k = int(np.linalg.norm(sb_lebar) // 6) * 2 + 1
    buram = cv2.GaussianBlur(cv2.GaussianBlur(img, (k, k), 0), (k, k), 0)
    out = img.copy()
    out[area > 0] = buram[area > 0]
    return out


def annotate(img, size, box, title):
    """Return salinan foto dengan kotak HP dan teks ukuran."""
    out = img.copy()
    cv2.polylines(out, [np.int32(box)], True, (0, 200, 0), 4)
    lines = [title, f"Panjang: {size['panjang']:.1f} mm", f"Lebar: {size['lebar']:.1f} mm"]
    for i, text in enumerate(lines):
        pos = (30, 60 + i * 55)
        cv2.putText(out, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 10)
        cv2.putText(out, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    return out
