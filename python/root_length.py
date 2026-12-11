#!/usr/bin/env python3
"""根の長さ一括測定スクリプト

黒い背景（黒画用紙＋水）に写った明るい根の画像から、
  二値化 → 小さなゴミ除去 → 細線化(スケルトン) → 長さ集計
を行い、CSV と確認用オーバーレイ画像を出力する。

使い方の例:
  python root_length.py images/ --px-per-mm 11.8 --out results.csv --overlay-dir overlays
  python root_length.py a.jpg b.jpg --dpi 600 --roi 100,50,3000,2000 --per-root
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from skimage import color, filters, io, measure, morphology
from skimage.util import img_as_float, img_as_ubyte

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def trace_chains(sk: np.ndarray) -> list[np.ndarray]:
    """スケルトンを「端点・分岐点の間をつなぐ点列」に分解する。

    斜めの隣は、同じ角が縦横でもつながっている場合は隣とみなさない
    (m-連結)。こうすると階段状の線でも各画素の隣は2つになり、迷わずたどれる。
    """
    S = np.pad(sk.astype(bool), 1)

    def nbrs(r: int, c: int) -> list[tuple[int, int]]:
        out = []
        for dr, dc in OFFSETS:
            if S[r + dr, c + dc]:
                if dr and dc and (S[r + dr, c] or S[r, c + dc]):
                    continue
                out.append((r + dr, c + dc))
        return out

    nb = {(int(r), int(c)): nbrs(r, c) for r, c in np.argwhere(S)}
    nodes = {p for p, n in nb.items() if len(n) != 2}
    seen: set[tuple[int, int]] = set()
    chains: list[list[tuple[int, int]]] = []

    def walk(start, first):
        path, prev, cur = [start, first], start, first
        while cur not in nodes:
            seen.add(cur)
            nxt = [x for x in nb[cur] if x != prev]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            path.append(cur)
            if cur == start or (cur in seen and cur not in nodes):
                break
        return path

    for n in nodes:
        for q in nb[n]:
            if q in nodes:
                if n < q:
                    chains.append([n, q])
            elif q not in seen:
                chains.append(walk(n, q))
    for p, n in nb.items():  # 輪になっていて端も分岐もない部分
        if p not in seen and p not in nodes:
            seen.add(p)
            chains.append(walk(p, n[0]))

    return [np.array(ch) - 1 for ch in chains]  # パディング分を戻す


def chain_length(pts: np.ndarray, step: int) -> float:
    """点列を step 画素おきに間引いた折れ線の長さ。

    1画素ずつ数えると階段のギザギザ分だけ長くなる（中間の角度で最大約8%）。
    数画素おきに結ぶと、手でトレースした線に近い値になる。
    """
    if len(pts) < 2:
        return 0.0
    idx = list(range(0, len(pts), max(1, step)))
    if idx[-1] != len(pts) - 1:
        idx.append(len(pts) - 1)
    d = np.diff(pts[idx].astype(float), axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def remove_small(mask: np.ndarray, min_size: int) -> np.ndarray:
    """min_size 未満の塊を除去（scikit-image の新旧どちらの版でも動くように）。"""
    if min_size <= 1:
        return mask
    try:
        return morphology.remove_small_objects(mask, max_size=min_size - 1)
    except TypeError:
        return morphology.remove_small_objects(mask, min_size=min_size)


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = img[..., :3]
        return img_as_float(color.rgb2gray(img))
    return img_as_float(img)


def analyze(path: Path, args) -> tuple[dict, list[dict], np.ndarray, np.ndarray]:
    raw = io.imread(path)
    gray = to_gray(raw)
    if args.invert:
        gray = 1.0 - gray
    if args.blur > 0:
        gray = filters.gaussian(gray, sigma=args.blur)

    roi_mask = np.ones(gray.shape, bool)
    if args.roi:
        x, y, w, h = args.roi
        roi_mask[:] = False
        roi_mask[y:y + h, x:x + w] = True

    if args.threshold == "otsu":
        thr = float(filters.threshold_otsu(gray[roi_mask]))
    else:
        thr = float(args.threshold) / 255.0
    mask = (gray > thr) & roi_mask
    mask = remove_small(mask, args.min_size)
    if args.close > 0:
        mask = morphology.closing(mask, morphology.disk(args.close)).astype(bool)

    sk = morphology.skeletonize(mask)
    if args.prune > 0:
        sk = prune_spurs(sk, args.prune)

    labels = measure.label(sk, connectivity=2)
    per_label: dict[int, float] = {}
    for ch in trace_chains(sk):
        lab = int(labels[ch[0][0], ch[0][1]])
        per_label[lab] = per_label.get(lab, 0.0) + chain_length(ch, args.step)
    total_px = sum(per_label.values())
    scale = args.px_per_mm

    pieces = []
    for region in measure.regionprops(labels):
        r0, c0, _, _ = region.bbox
        L = per_label.get(region.label, 0.0)
        pieces.append({
            "file": path.name,
            "piece": region.label,
            "x": c0, "y": r0,
            "length_px": round(L, 2),
            "length_mm": round(L / scale, 3) if scale else "",
        })

    summary = {
        "file": path.name,
        "threshold_0_255": round(thr * 255, 1),
        "n_pieces": len(pieces),
        "length_px": round(total_px, 2),
        "length_mm": round(total_px / scale, 3) if scale else "",
        "px_per_mm": scale or "",
    }
    return summary, pieces, gray, sk


def prune_spurs(sk: np.ndarray, n: int) -> np.ndarray:
    """端点から n 回だけ削って戻す簡易的なヒゲ取り。

    分岐から伸びる n px 未満の短い枝は消える。主根の先端は削った分を
    元の画素から復元する。
    """
    from scipy import ndimage as ndi

    sk = sk.copy()
    k = np.ones((3, 3), int)
    k[1, 1] = 0
    orig = sk.copy()
    removed_ends = []
    for _ in range(n):
        nb = ndi.convolve(sk.astype(int), k, mode="constant")
        ends = sk & (nb == 1)
        removed_ends.append(ends)
        sk &= ~ends
    # 残った枝の先端から元の画素を伸ばし直す（本当の根の先端を復元）
    for _ in range(n):
        nb = ndi.convolve(sk.astype(int), k, mode="constant")
        ends = sk & (nb <= 1)
        grow = ndi.binary_dilation(ends, structure=np.ones((3, 3))) & orig & ~sk
        if not grow.any():
            break
        sk |= grow
    return sk


def save_overlay(gray: np.ndarray, sk: np.ndarray, out: Path) -> None:
    base = np.clip(gray, 0, 1) * 0.6
    rgb = np.dstack([base, base, base])
    thick = morphology.dilation(sk, morphology.disk(1)).astype(bool)
    rgb[thick] = [1.0, 0.2, 0.2]
    out.parent.mkdir(parents=True, exist_ok=True)
    io.imsave(out, img_as_ubyte(rgb), check_contrast=False)


def collect(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        elif p.exists():
            files.append(p)
        else:
            print(f"見つかりません: {p}", file=sys.stderr)
    return files


def parse_roi(s: str) -> tuple[int, int, int, int]:
    v = [int(x) for x in s.split(",")]
    if len(v) != 4:
        raise argparse.ArgumentTypeError("--roi は x,y,幅,高さ の4つの整数で指定")
    return tuple(v)  # type: ignore[return-value]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="根の長さを一括測定して CSV に出力")
    ap.add_argument("inputs", nargs="+", help="画像ファイルまたはフォルダ")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--px-per-mm", type=float, help="1 mm あたりのピクセル数（ブラウザ版の校正値をそのまま使える）")
    g.add_argument("--dpi", type=float, help="スキャナの解像度。px/mm = dpi / 25.4")
    ap.add_argument("--threshold", default="otsu", help="二値化しきい値 0-255、または otsu（既定）")
    ap.add_argument("--invert", action="store_true", help="明るい背景に暗い根の場合に指定")
    ap.add_argument("--blur", type=float, default=1.0, help="ガウスぼかしの sigma（ノイズ・水の反射対策。0で無効）")
    ap.add_argument("--min-size", type=int, default=100, help="これより小さい塊(px)はゴミとして除去")
    ap.add_argument("--close", type=int, default=0, help="途切れた根をつなぐクロージング半径(px)。0で無効")
    ap.add_argument("--prune", type=int, default=0, help="この長さ(px)未満のヒゲ状の枝を除去。0で無効")
    ap.add_argument("--step", type=int, default=5, help="長さを測るときに線を結ぶ間隔(px)。既定5")
    ap.add_argument("--roi", type=parse_roi, help="測定範囲 x,y,幅,高さ（定規やラベルを除外）")
    ap.add_argument("--out", default="root_lengths.csv", help="結果 CSV（画像ごとの合計）")
    ap.add_argument("--per-root", action="store_true", help="つながった根ごとの長さも *_pieces.csv に出力")
    ap.add_argument("--overlay-dir", help="確認用画像（赤＝測った線）の保存先フォルダ")
    args = ap.parse_args(argv)

    if args.dpi:
        args.px_per_mm = args.dpi / 25.4
    if not args.px_per_mm:
        print("注意: --px-per-mm も --dpi も指定がないため、長さは px のみ出力します", file=sys.stderr)

    files = collect(args.inputs)
    if not files:
        print("画像がありません", file=sys.stderr)
        return 1

    summaries, all_pieces = [], []
    for f in files:
        s, pieces, gray, sk = analyze(f, args)
        summaries.append(s)
        all_pieces += pieces
        mm = f"{s['length_mm']} mm" if s["length_mm"] != "" else ""
        print(f"{f.name}: {s['length_px']} px {mm}  (しきい値 {s['threshold_0_255']}, {s['n_pieces']} 本)")
        if args.overlay_dir:
            save_overlay(gray, sk, Path(args.overlay_dir) / f"{f.stem}_overlay.png")

    out = Path(args.out)
    with out.open("w", newline="", encoding="utf-8-sig") as fh:  # Excel で文字化けしないよう BOM 付き
        w = csv.DictWriter(fh, fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)
    print(f"→ {out}")

    if args.per_root and all_pieces:
        pout = out.with_name(out.stem + "_pieces.csv")
        with pout.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(all_pieces[0]))
            w.writeheader()
            w.writerows(all_pieces)
        print(f"→ {pout}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
