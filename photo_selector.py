#!/usr/bin/env python3
"""
Photo Selector — автоматический отбор лучших фотографий.

Что делает:
  1. Читает все фото из папки (включая подпапки), в том числе RAW
     (CR2, CR3, NEF, ARW, DNG, ORF, RW2, RAF и др.).
  2. Оценивает каждое: резкость, экспозиция, контраст, лица и открытые глаза.
  3. Группирует похожие кадры (серии, дубли).
  4. Из каждой группы выбирает лучший кадр и копирует в отдельную папку.
  5. Сохраняет отчёт report.csv с оценками всех фото.

Установка:   pip install "opencv-python<5" numpy rawpy
Запуск GUI:  python photo_selector.py
Запуск CLI:  python photo_selector.py --src "D:/Фото/Свадьба" --dst "D:/Фото/Лучшие"
"""

import argparse
import csv
import shutil
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

RAW_EXTS = {".cr2", ".cr3", ".nef", ".nrw", ".arw", ".dng", ".orf", ".rw2",
            ".raf", ".pef", ".srw"}
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"} | RAW_EXTS
MAX_SIDE = 1600  # для скорости и честного сравнения все фото уменьшаются до этого размера

_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml")


# ---------- чтение и оценка ----------

def read_raw(path: Path):
    """Для RAW берём встроенное превью (быстро); если оно мелкое — проявляем сами."""
    import rawpy
    with rawpy.imread(str(path)) as raw:
        img = None
        try:
            thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                img = cv2.imdecode(np.frombuffer(thumb.data, np.uint8), cv2.IMREAD_COLOR)
            elif thumb.format == rawpy.ThumbFormat.BITMAP:
                img = cv2.cvtColor(thumb.data, cv2.COLOR_RGB2BGR)
        except Exception:
            img = None
        if img is None or max(img.shape[:2]) < 1000:
            rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return img


def read_image(path: Path):
    """Читает файл, в том числе с кириллицей в пути (на Windows cv2.imread это не умеет)."""
    try:
        if path.suffix.lower() in RAW_EXTS:
            img = read_raw(path)
        else:
            data = np.fromfile(str(path), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def sharpness_value(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def norm_sharp(v):
    # лог-шкала: ~1000 и выше = отлично
    return float(np.clip(np.log10(v + 1) / 3.0, 0, 1))


def dhash(gray, size=8):
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    return int("".join("1" if b else "0" for b in diff.flatten()), 2)


def hamming(a, b):
    return bin(a ^ b).count("1")


def analyze(path: Path):
    img = read_image(path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    sharp = norm_sharp(sharpness_value(gray))

    # экспозиция: штраф за пересвет/провалы и за слишком тёмный/светлый кадр
    dark = float(np.mean(gray < 10))
    bright = float(np.mean(gray > 245))
    mean = float(gray.mean())
    exposure = 1.0 - min(1.0, 3 * (dark + bright)) - abs(mean - 118) / 255 * 0.5
    exposure = float(np.clip(exposure, 0, 1))

    contrast = float(np.clip(gray.std() / 64.0, 0, 1))

    # лица
    if _face_cascade.empty() or _eye_cascade.empty():
        faces = []  # каскады не загрузились — оцениваем без лиц
    else:
        faces = _face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=6,
            minSize=(max(40, gray.shape[1] // 25),) * 2)
    face_score = None
    if len(faces) > 0:
        fs, es = [], []
        for (x, y, w, h) in faces:
            roi = gray[y:y + h, x:x + w]
            fs.append(norm_sharp(sharpness_value(roi)))
            upper = roi[: int(h * 0.6), :]
            eyes = _eye_cascade.detectMultiScale(upper, 1.1, 5, minSize=(w // 10, w // 10))
            es.append(1.0 if len(eyes) >= 2 else 0.5 if len(eyes) == 1 else 0.0)
        face_score = 0.5 * float(np.mean(fs)) + 0.5 * float(np.mean(es))

    if face_score is not None:
        score = 0.30 * sharp + 0.15 * exposure + 0.10 * contrast + 0.45 * face_score
    else:
        score = 0.60 * sharp + 0.25 * exposure + 0.15 * contrast

    return {
        "path": path,
        "score": round(score * 100, 1),
        "sharpness": round(sharp * 100, 1),
        "exposure": round(exposure * 100, 1),
        "contrast": round(contrast * 100, 1),
        "faces": int(len(faces)),
        "face_score": None if face_score is None else round(face_score * 100, 1),
        "hash": dhash(gray),
    }


# ---------- группировка и выбор ----------

def group_similar(items, threshold):
    groups = []
    for it in items:
        for g in groups:
            if hamming(it["hash"], g[0]["hash"]) <= threshold:
                g.append(it)
                break
        else:
            groups.append([it])
    return groups


def unique_dest(dst_dir: Path, name: str) -> Path:
    target = dst_dir / name
    i = 1
    while target.exists():
        target = dst_dir / f"{Path(name).stem}_{i}{Path(name).suffix}"
        i += 1
    return target


def run(src, dst, per_group=1, similarity=10, min_score=0, log=print, progress=None):
    src, dst = Path(src), Path(dst)
    if not src.is_dir():
        log("Папка с фото не найдена.")
        return
    dst.mkdir(parents=True, exist_ok=True)

    all_files = sorted(p for p in src.rglob("*")
                       if p.suffix.lower() in EXTS and dst not in p.parents)
    # пары RAW+JPEG: оцениваем JPEG, а при копировании берём и RAW
    raw_pairs = {}
    files = []
    for p in all_files:
        if p.suffix.lower() in RAW_EXTS:
            twin = next((q for q in all_files
                         if q.parent == p.parent and q.stem == p.stem
                         and q.suffix.lower() in {".jpg", ".jpeg"}), None)
            if twin:
                raw_pairs.setdefault(twin, []).append(p)
                continue
        files.append(p)
    if not files:
        log("В папке нет подходящих фото (JPG, PNG, TIFF, BMP, WEBP, RAW).")
        return
    log(f"Найдено фото: {len(files)}")

    items = []
    for i, p in enumerate(files, 1):
        res = analyze(p)
        if res:
            items.append(res)
        else:
            log(f"Пропущен (не читается): {p.name}")
        if progress:
            progress(i, len(files))

    groups = group_similar(items, similarity)
    log(f"Групп похожих кадров: {len(groups)}")

    chosen = set()
    for g in groups:
        g.sort(key=lambda x: x["score"], reverse=True)
        for it in g[:per_group]:
            if it["score"] >= min_score:
                chosen.add(it["path"])

    for p in sorted(chosen):
        shutil.copy2(p, unique_dest(dst, p.name))
        for raw_file in raw_pairs.get(p, []):
            shutil.copy2(raw_file, unique_dest(dst, raw_file.name))

    with open(dst / "report.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["Файл", "Оценка", "Резкость", "Экспозиция", "Контраст",
                    "Лиц", "Оценка лиц", "Выбран"])
        for it in sorted(items, key=lambda x: x["score"], reverse=True):
            w.writerow([str(it["path"]), it["score"], it["sharpness"], it["exposure"],
                        it["contrast"], it["faces"], it["face_score"],
                        "да" if it["path"] in chosen else ""])

    log(f"Готово. Скопировано лучших фото: {len(chosen)} → {dst}")
    log("Отчёт с оценками: report.csv")


# ---------- интерфейс ----------

def gui():
    import tkinter as tk
    from tkinter import filedialog, ttk

    root = tk.Tk()
    root.title("Photo Selector — отбор лучших фото")
    root.geometry("640x480")

    src_var, dst_var = tk.StringVar(), tk.StringVar()
    per_var, sim_var, min_var = tk.IntVar(value=1), tk.IntVar(value=10), tk.IntVar(value=0)

    def row(r, label, var, browse=True):
        ttk.Label(root, text=label).grid(row=r, column=0, sticky="w", padx=10, pady=6)
        ttk.Entry(root, textvariable=var, width=50).grid(row=r, column=1, padx=5)
        if browse:
            ttk.Button(root, text="Выбрать…",
                       command=lambda: var.set(filedialog.askdirectory() or var.get())
                       ).grid(row=r, column=2, padx=5)

    row(0, "Папка с фото:", src_var)
    row(1, "Папка для лучших:", dst_var)

    ttk.Label(root, text="Лучших из каждой серии:").grid(row=2, column=0, sticky="w", padx=10, pady=6)
    ttk.Spinbox(root, from_=1, to=10, textvariable=per_var, width=6).grid(row=2, column=1, sticky="w", padx=5)

    ttk.Label(root, text="Схожесть кадров (0–20):").grid(row=3, column=0, sticky="w", padx=10, pady=6)
    ttk.Spinbox(root, from_=0, to=20, textvariable=sim_var, width=6).grid(row=3, column=1, sticky="w", padx=5)

    ttk.Label(root, text="Мин. оценка (0–100):").grid(row=4, column=0, sticky="w", padx=10, pady=6)
    ttk.Spinbox(root, from_=0, to=100, textvariable=min_var, width=6).grid(row=4, column=1, sticky="w", padx=5)

    bar = ttk.Progressbar(root, length=400)
    bar.grid(row=5, column=0, columnspan=3, pady=10)

    text = tk.Text(root, height=12, width=76, state="disabled")
    text.grid(row=7, column=0, columnspan=3, padx=10)

    def log(msg):
        def _do():
            text.config(state="normal")
            text.insert("end", msg + "\n")
            text.see("end")
            text.config(state="disabled")
        root.after(0, _do)

    def progress(i, n):
        root.after(0, lambda: bar.config(value=100 * i / n))

    def start():
        if not src_var.get() or not dst_var.get():
            log("Выберите обе папки.")
            return
        btn.config(state="disabled")

        def work():
            try:
                run(src_var.get(), dst_var.get(), per_var.get(), sim_var.get(),
                    min_var.get(), log, progress)
            except Exception as e:
                log(f"Ошибка: {e}")
            root.after(0, lambda: btn.config(state="normal"))

        threading.Thread(target=work, daemon=True).start()

    btn = ttk.Button(root, text="Найти лучшие фото", command=start)
    btn.grid(row=6, column=0, columnspan=3, pady=5)
    root.mainloop()


def main():
    ap = argparse.ArgumentParser(description="Автоотбор лучших фото")
    ap.add_argument("--src", help="папка с фото")
    ap.add_argument("--dst", help="папка для лучших фото")
    ap.add_argument("--per-group", type=int, default=1, help="сколько лучших брать из серии")
    ap.add_argument("--similarity", type=int, default=10,
                    help="порог схожести 0–20 (больше = шире группы)")
    ap.add_argument("--min-score", type=float, default=0, help="минимальная оценка 0–100")
    a = ap.parse_args()
    if a.src and a.dst:
        run(a.src, a.dst, a.per_group, a.similarity, a.min_score)
    else:
        gui()


if __name__ == "__main__":
    sys.exit(main())
