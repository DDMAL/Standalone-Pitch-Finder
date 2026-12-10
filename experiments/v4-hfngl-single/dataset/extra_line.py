"""Synthetic 5-line staves from 4-line pages, and 4-line staves from 5-line ones.

The square-notation models have only seen 4-line staves, and on Hufnagel's
5-line staves they read most notes one line low, counting the staff from its
second line. A 4-line stave becomes a 5-line one by repeating its outermost
line one line gap further out:

  below  the band around the bottom line (half a line gap above and below it)
         is copied one gap lower, and everything under the stave moves down a
         gap to make room. The copy is the new bottom line: a glyph above the
         band goes up 2 steps, one under it moves down with the new line and
         keeps its steps.
  above  the same with the top line, upwards: a glyph under the band keeps its
         steps, one above it moves up with the new line and goes up 2 steps.

A 5-line stave becomes a 4-line one the other way round: the band around its
bottom (top) line is cut out and what lies beyond it moves in a gap; a glyph on
the staff's side of the band goes down 2 steps (below) or keeps its steps
(above). Done both ways, every glyph can be seen on either staff, so the
number of lines cannot be told from the manuscript's look, only by counting.

The new line is a real line of the page, with its thickness, darkness and
breaks, and the text next to the stave moves out of its way instead of being
crossed. Where the band sits is chosen column by column (plan): it always holds
the whole line and never reaches the next one, and within that it takes the
least ink that is not the line's, so that as little as possible is copied or
cut out with the line; when a line is added, the row where the page splits also
avoids crossing strokes. From one column to the next the band moves by at most
a pixel. Where some ink besides the line is left in the band anyway (a note on
the line, a stem through it), the added copy takes that column from the nearest
clean one, so only the line is copied; a stroke that goes on through the split
row (a decorated initial) is stretched instead. A glyph whose box crosses the split row
(adding) or the cut-out band (cutting) gets no such variant. The page is warped
for one stave at a time; the neighbouring staves keep their lines.

The stave's lines come from its staff JSON (the 13 hand-labelled pages, with
the same grouping as build_hfngl.py) or its MEI staff zone (001v).

    from extra_line import warped_staves
    for stave, kind, image, move in warped_staves(page):
        new = move(row)   # (box_ulx, box_uly, box_lrx, box_lry, steps) on image, or None
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATASET, ROOT  # noqa: E402
from build_crops import staff_span  # noqa: E402  (v2)
from build_dataset import walk  # noqa: E402  (v2)
from build_hfngl import LABELLED, MANUAL_STAFF, MEI_PAGES, STEP_RANGE  # noqa: E402
from page_inputs import resolve_page_inputs  # noqa: E402  (scripts/)
from staff_io import load_staves_with_report  # noqa: E402

KINDS = ("below", "above")


def page_staves(page):
    """(gray image, {stave id: {step: y per column}, "x": columns}): every stave's lines, bottom line = step 0.
    Stave ids are glyphs.csv's `stave`."""
    if page in MEI_PAGES:
        _, mei, image = MEI_PAGES[page]
        gray = cv2.imread(str(DATASET / "images" / image), cv2.IMREAD_GRAYSCALE)
        recs, zones, _ = walk(DATASET / "mei" / mei)
        staves = {}
        for i, facs in enumerate(dict.fromkeys(r["sb_facs"] for r in recs if r.get("sb_facs"))):
            z = zones[facs]
            row = dict(staff_ulx=z[0], staff_uly=z[1], staff_lrx=z[2], staff_lry=z[3], staff_rotate=z[4])
            xs = np.arange(max(0, int(z[0])), min(gray.shape[1], int(z[2]) + 1))
            top, bottom = np.array([staff_span(row, x)[:2] for x in xs]).T
            gap = (bottom - top) / 3
            staves[str(i)] = {"x": xs, **{2 * k: bottom - k * gap for k in range(4)}}
        return gray, staves
    inp = resolve_page_inputs(ROOT / page, None, None, None)
    gray = cv2.imread(str(inp.image), cv2.IMREAD_GRAYSCALE)
    found, _ = load_staves_with_report(inp.staff_json, regroup=page not in MANUAL_STAFF)
    staves = {}
    for s in found:
        x0 = max(0, min(l.x_start for l in s.lines))
        x1 = min(gray.shape[1] - 1, max(l.x_end for l in s.lines))
        cols = {}
        for x in range(x0, x1 + 1):
            pairs = dict(s.step_at_x(x) or [])
            if len(pairs) >= 2:
                cols[x] = pairs
        if not cols:
            continue
        steps = sorted({k for p in cols.values() for k in p})
        xs = np.array([x for x in cols if all(k in cols[x] for k in steps)])  # every line covers x
        if len(xs) < 2:
            continue
        staves[str(s.stave_id)] = {"x": xs, **{k: np.array([cols[x][k] for x in xs]) for k in steps}}
    return gray, staves


DARK = 12        # gray levels under the paper before a pixel counts as ink
INK = 40         # ink, in gray levels under the paper, that makes a band column not clean
SEAM_WEIGHT = 3  # splitting a stroke costs this much more than copying or cutting the same ink


def outer_line(st, kind):
    """(columns, y of the outermost line on that side, the stave's median line gap in px)."""
    steps = sorted(k for k in st if k != "x")
    a, b = (steps[0], steps[1]) if kind == "below" else (steps[-1], steps[-2])
    return st["x"], st[a], float(np.median(np.abs(st[a] - st[b]) * 2 / abs(a - b)))


def sign_of(st):
    """+1: a 4-line stave, which gets a line; -1: a 5-line one, which loses one; 0: neither."""
    return {4: 1, 5: -1}.get(len(st) - 1, 0)


def ink_map(gray, gap):
    """Gray levels under the local paper, 0 for paper. The paper is the page with every stroke
    narrower than two line gaps closed over (a grey-level closing), smoothed."""
    k = 2 * int(round(gap)) + 1
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    paper = cv2.GaussianBlur(paper, (0, 0), k / 4)
    return np.clip(paper.astype(np.int16) - gray.astype(np.int16) - DARK, 0, None).astype(np.float32)


def line_half(ink, xs, y, gap):
    """Rows on either side of a line's centre that belong to it: half its median ink run, plus one."""
    reach, runs = max(2, int(gap / 3)), []
    for x, yc in zip(xs[::5], np.round(y[::5]).astype(int)):
        lo = max(0, yc - reach)
        col = ink[lo:yc + reach + 1, x] > INK / 2
        k = yc - lo
        if not 0 <= k < len(col) or not col[k]:
            continue
        a = b = k
        while a > 0 and col[a - 1]:
            a -= 1
        while b < len(col) - 1 and col[b + 1]:
            b += 1
        runs.append(b - a + 1)
    return int(np.ceil((np.median(runs) if runs else 3) / 2)) + 1


def smooth_argmin(cost):
    """Per row of cost (columns x offsets), the offset of the cheapest path that moves by at most
    one offset from one column to the next."""
    n, m = cost.shape
    acc, back = cost.copy(), np.zeros((n, m), int)
    for i in range(1, n):
        cand = np.stack([np.r_[np.inf, acc[i - 1, :-1]], acc[i - 1], np.r_[acc[i - 1, 1:], np.inf]])
        k = cand.argmin(0)
        acc[i] += cand[k, np.arange(m)]
        back[i] = np.arange(m) + k - 1
    path = np.zeros(n, int)
    path[-1] = acc[-1].argmin()
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def plan(ink, xs, y, gap, sign):
    """Where the band of one line gap around the outer line is repeated (sign +1) or cut out (-1),
    with the outer line at the bottom (the page is flipped for the top line): (page columns, line y,
    band top row, band height G, source column of the rows added) per column, or None."""
    H = ink.shape[0]
    G, h = int(round(gap)), line_half(ink, xs, y, gap)
    offs = np.arange(-G + h + 1, -h + 1)  # band [y + a, y + a + G): the whole line, not the next one
    if not len(offs):
        return None
    cs = np.vstack([np.zeros((1, ink.shape[1]), np.float32), np.cumsum(ink, 0)])
    yc = np.round(y).astype(int)
    start = np.clip(yc[:, None] + offs[None, :], 0, H)
    end = np.clip(start + G, 0, H)
    cost = cs[end, xs[:, None]] - cs[start, xs[:, None]]  # the band's ink (the line's is the same for all)
    if sign > 0:  # strokes crossing the row where the page splits
        s = np.clip(end, 1, H - 1)
        cost = cost + SEAM_WEIGHT * np.minimum(ink[s - 1, xs[:, None]], ink[s, xs[:, None]])
    top = yc + offs[smooth_argmin(cost)]
    full = np.arange(xs[0], xs[-1] + 1)
    topf = np.round(np.interp(full, xs, top)).astype(int)
    yf = np.interp(full, xs, y)
    src = full
    if sign > 0:  # a column with ink besides the line in its band is copied from the nearest clean one
        # within a line gap; a stroke going on through the split row (a decorated initial) is stretched
        rows = np.arange(H)[:, None]
        other = (rows >= topf) & (rows < topf + G) & (np.abs(rows - yf) > h)
        clean = full[np.where(other, ink[:, full], 0).max(0) <= INK]
        seam = np.clip(topf + G, 1, H - 1)
        through = (ink[seam - 1, full] > INK) & (ink[seam, full] > INK)
        if len(clean):
            near = clean[np.abs(clean[None, :] - full[:, None]).argmin(1)]
            src = np.where((np.abs(near - full) <= G) & ~through, near, full)
    return full, yf, topf, G, src


def apply_plan(img, p, sign):
    """img with the band repeated one gap further out (sign +1) or cut out (-1)."""
    full, yf, topf, G, src = p
    H, W = img.shape
    map_x = np.tile(np.arange(W, dtype=np.float32), (H, 1))
    map_y = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W))
    rows = np.arange(H, dtype=np.float32)[:, None]
    if sign > 0:
        seam = topf + G  # the first row that moves out
        added = (rows >= seam) & (rows < seam + G)
        my = np.where(rows >= seam + G, rows - G, rows)
        my = np.where(added, np.interp(src, full, yf) + (topf - yf) + (rows - seam), my)
        mx = np.where(added, src, full)
    else:
        my = np.where(rows >= topf, rows + G, rows)
        mx = np.broadcast_to(full, my.shape)
    map_x[:, full], map_y[:, full] = mx, my
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def mover(p, sign, kind, H):
    """row of glyphs.csv -> (box_ulx, box_uly, box_lrx, box_lry, steps) on the warped page, or None:
    a box crossing the split row or the cut-out band, outside the stave's columns, or a step pushed
    past STEP_RANGE."""
    full, _, topf, G, _ = p
    flip = kind == "above"

    def move(r):
        ulx, uly, lrx, lry = (float(r[k]) for k in ("box_ulx", "box_uly", "box_lrx", "box_lry"))
        if not full[0] <= (ulx + lrx) / 2 <= full[-1]:
            return None
        sel = (full >= ulx) & (full <= lrx)
        if not sel.any():
            return None
        a, b = (H - 1 - lry, H - 1 - uly) if flip else (uly, lry)  # in the plan's orientation
        inner_edge, outer_edge = (topf + G, topf + G) if sign > 0 else (topf, topf + G)
        if b < inner_edge[sel].min():
            side, dy = "inner", 0.0
        elif a >= outer_edge[sel].max():
            side, dy = "outer", float(sign * G)
        else:
            return None
        dy = -dy if flip else dy
        steps = [int(s) for s in r["steps"].split()]
        # the bottom line moves for a glyph on the staff's side of a bottom band, or beyond a top band
        new = [s + 2 * sign for s in steps] if (side == "inner") == (kind == "below") else steps
        if not all(STEP_RANGE[0] <= s <= STEP_RANGE[1] for s in new):
            return None
        return ulx, uly + dy, lrx, lry + dy, new

    return move


def stave_warps(gray, ink, st):
    """(kind, warped image, move) for both kinds on one 4- or 5-line stave; gray may be a strip of
    the page, with st's line y in its rows (move then takes and returns boxes in the strip's rows)."""
    H, sign = gray.shape[0], sign_of(st)
    if not sign:
        return
    for kind in KINDS:
        flip = kind == "above"
        xs, y, gap = outer_line(st, kind)
        img, ik = (gray[::-1], ink[::-1]) if flip else (gray, ink)
        p = plan(np.ascontiguousarray(ik), xs, H - 1 - y if flip else y, gap, sign)
        if p is None:
            continue
        out = apply_plan(np.ascontiguousarray(img), p, sign)
        yield kind, np.ascontiguousarray(out[::-1]) if flip else out, mover(p, sign, kind, H)


def warped_staves(page):
    """(stave id, kind, warped page, move) for every 4- and 5-line stave of a page and both kinds."""
    gray, staves = page_staves(page)
    used = {sid: st for sid, st in staves.items() if sign_of(st)}
    if not used:
        return
    ink = ink_map(gray, np.median([outer_line(st, "below")[2] for st in used.values()]))
    for sid, st in used.items():
        for kind, img, move in stave_warps(gray, ink, st):
            yield sid, kind, img, move


if __name__ == "__main__":
    for p in [p for p in LABELLED] + list(MEI_PAGES):
        g, st = page_staves(p)
        print(f"{p:40s} staves {len(st):2d}, lines per stave {sorted({len(s) - 1 for s in st.values()})}")
