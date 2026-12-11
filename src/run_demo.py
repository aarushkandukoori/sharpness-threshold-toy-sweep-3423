"""Toy illustration on synthetic data: sampling sharpness, vote frequency, and the keep threshold.

Inspired by Kotte, Sample Frequencies Are Not Probabilities: Label-Free Thresholds
for Set-Valued Self-Consistency (arXiv:2612.13423).

This is NOT a reproduction of that paper. Everything here is synthetic and every
design choice (score distributions, number of samples, temperatures) is the toy's own.
It says nothing about real models.

Setup:
  * Each synthetic input has some gold items and some wrong candidates.
  * Every candidate gets a fixed latent score. Gold scores are higher on average.
  * At temperature tau, a candidate appears in one sample with probability
    sigmoid(score / tau). We draw K samples, so its vote count is Binomial(K, p).
  * The candidate pool is identical at every temperature. Only sharpness changes.

For each temperature we measure:
  * a reliability curve (precision of candidates in a frequency bin versus their frequency),
  * an overconfidence gap: mean(frequency minus correctness) over candidates with f > 1/2,
  * corpus micro F1 at every threshold theta (keep a candidate if f > theta),
    the F1-optimal theta, and its F1 gain over theta = 1/2.

Dependencies: all computation uses only the Python standard library, so
results.json is identical regardless of what is installed. The figure is drawn
with matplotlib when it is importable; otherwise a built-in standard-library
PNG renderer draws the same two panels.
"""
import json
import math
import os
import random
import struct
import zlib

K = 20                      # samples drawn per input (toy choice)
N_INPUTS = 2000             # synthetic inputs (toy choice)
TAUS = [round(i / 10.0, 2) for i in range(3, 21)]   # temperatures 0.3 to 2.0
SHOW = (0.4, 1.0, 1.8)      # temperatures highlighted in the figure and JSON
OUT_DIR = "results"


# ---------------------------------------------------------------------------
# Simulation (standard library only)
# ---------------------------------------------------------------------------

def poisson(rng, lam):
    """Poisson draw via Knuth's multiplication method (fine for small lam)."""
    limit = math.exp(-lam)
    k, prod = 0, rng.random()
    while prod > limit:
        k += 1
        prod *= rng.random()
    return k


def make_candidates(rng):
    """Create the fixed synthetic candidate pool.

    Gold items per input are 1 + Poisson(2), wrong candidates per input are
    Poisson(6). Returns two lists of latent scores: gold and wrong.
    """
    gold, wrong = [], []
    for _ in range(N_INPUTS):
        n_gold = 1 + poisson(rng, 2.0)
        n_wrong = poisson(rng, 6.0)
        gold.extend(rng.normalvariate(1.0, 1.5) for _ in range(n_gold))
        wrong.extend(rng.normalvariate(-1.5, 1.5) for _ in range(n_wrong))
    return gold, wrong


def vote_hist(scores, tau, rng):
    """Histogram over vote counts 0..K for candidates at temperature tau."""
    hist = [0] * (K + 1)
    r = rng.random
    for s in scores:
        p = 1.0 / (1.0 + math.exp(-s / tau))
        c = 0
        for _ in range(K):
            if r() < p:
                c += 1
        hist[c] += 1
    return hist


def f1_curve(hg, hw, n_gold_total):
    """Micro F1 for theta = c / K, c = 0..K-1, keeping candidates with count > c.

    Gold items that never appear still count in the denominator.
    """
    thetas, f1 = [], []
    for c in range(K):
        tp = sum(hg[c + 1:])
        kept = tp + sum(hw[c + 1:])
        thetas.append(c / K)
        f1.append(2.0 * tp / (kept + n_gold_total))
    return thetas, f1


def argmax_first(values):
    best = 0
    for i in range(1, len(values)):
        if values[i] > values[best]:
            best = i
    return best


def reliability(hg, hw, n_bins=10, min_count=30):
    """Mean frequency and precision per frequency bin, for produced candidates."""
    n = [0] * n_bins
    fsum = [0.0] * n_bins
    gsum = [0] * n_bins
    for k in range(1, K + 1):
        b = min(k * n_bins // K, n_bins - 1)
        m = hg[k] + hw[k]
        n[b] += m
        fsum[b] += m * k / K
        gsum[b] += hg[k]
    xs, ys = [], []
    for j in range(n_bins):
        if n[j] >= min_count:
            xs.append(fsum[j] / n[j])
            ys.append(gsum[j] / n[j])
    return xs, ys


def overconfidence(hg, hw):
    """Mean of (frequency minus correctness) over candidates kept at theta = 1/2.

    Positive means frequencies overstate how often those candidates are correct.
    """
    ks = range(K // 2 + 1, K + 1)
    n = sum(hg[k] + hw[k] for k in ks)
    if n == 0:
        return float("nan")
    fsum = sum((hg[k] + hw[k]) * k / K for k in ks)
    gsum = sum(hg[k] for k in ks)
    return (fsum - gsum) / n


def _num(x, nd):
    return None if math.isnan(x) else round(x, nd)


# ---------------------------------------------------------------------------
# Figure with matplotlib (used when available)
# ---------------------------------------------------------------------------

def figure_matplotlib(plt, rows, shown, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.6))
    styles = [("-", "o", "black"), ("--", "s", "dimgray"), (":", "^", "black")]
    ax1.plot([0, 1], [0, 1], color="gray", lw=0.8, label="precision = frequency")
    for r, (ls, mk, col) in zip(shown, styles):
        xs, ys = reliability(r["hg"], r["hw"])
        ax1.plot(xs, ys, ls=ls, marker=mk, color=col, ms=4,
                 label="tau = %.1f" % r["tau"])
    ax1.set_xlabel("vote frequency f (bin mean)")
    ax1.set_ylabel("fraction correct in bin")
    ax1.set_title("(a) reliability", fontsize=10)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.legend(fontsize=7, loc="upper left")

    taus = [r["tau"] for r in rows]
    l1 = ax2.plot(taus, [r["theta"] for r in rows], "k-o", ms=4,
                  label="F1-optimal theta")
    l2 = ax2.axhline(0.5, color="gray", ls="--", lw=1, label="theta = 1/2")
    ax2.set_xlabel("sampling temperature tau (lower is sharper)")
    ax2.set_ylabel("threshold theta")
    ax2.set_ylim(0, 1)
    ax3 = ax2.twinx()
    l3 = ax3.plot(taus, [r["over"] for r in rows], "k:s", ms=4, mfc="white",
                  label="overconfidence (f > 1/2)")
    ax3.set_ylabel("mean(f minus correct), kept at 1/2")
    ax2.set_title("(b) sweep over temperature", fontsize=10)
    ax2.legend(handles=[l1[0], l2, l3[0]], fontsize=7, loc="upper right")

    fig.suptitle("Synthetic data toy: same candidates, only sampling sharpness varies",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fallback figure: tiny standard-library PNG renderer
# ---------------------------------------------------------------------------

_FONT_SRC = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 10001 11001 10101 10011 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 10101 01010",
    "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    " ": "00000 00000 00000 00000 00000 00000 00000",
    ".": "00000 00000 00000 00000 00000 01100 01100",
    ",": "00000 00000 00000 00000 01100 00100 01000",
    ":": "00000 01100 01100 00000 01100 01100 00000",
    "-": "00000 00000 00000 11111 00000 00000 00000",
    "+": "00000 00100 00100 11111 00100 00100 00000",
    "=": "00000 00000 11111 00000 11111 00000 00000",
    "(": "00010 00100 01000 01000 01000 00100 00010",
    ")": "01000 00100 00010 00010 00010 00100 01000",
    "/": "00000 00001 00010 00100 01000 10000 00000",
    ">": "01000 00100 00010 00001 00010 00100 01000",
}
FONT = {ch: src.split() for ch, src in _FONT_SRC.items()}


def _rnd(v):
    return int(math.floor(v + 0.5))


def text_width(s, scale=1):
    return max(len(s) * 6 * scale - scale, 0)


class Canvas:
    """8-bit grayscale raster, white background (255), black ink (0)."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray(b"\xff" * (w * h))

    def set(self, x, y, v):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def polyline(self, pts, v=0, pattern=None, width=1):
        """Draw connected segments; pattern=(on, off) in pixel steps gives dashes."""
        phase = 0
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            n = max(int(math.ceil(max(abs(x1 - x0), abs(y1 - y0)))), 1)
            for i in range(n + 1):
                on = pattern is None or phase % (pattern[0] + pattern[1]) < pattern[0]
                if on:
                    x = _rnd(x0 + (x1 - x0) * i / n)
                    y = _rnd(y0 + (y1 - y0) * i / n)
                    for dx in range(width):
                        for dy in range(width):
                            self.set(x + dx, y + dy, v)
                phase += 1

    def marker(self, x, y, kind, v=0, r=3, filled=True):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if kind == "square":
                    inside = True
                    edge = max(abs(dx), abs(dy)) == r
                elif kind == "circle":
                    d2 = dx * dx + dy * dy
                    inside = d2 <= r * r + r
                    edge = d2 > (r - 1) * (r - 1) + (r - 1)
                else:  # triangle pointing up
                    hw = (dy + r) // 2
                    inside = abs(dx) <= hw
                    edge = abs(dx) == hw or dy == r
                if not inside:
                    continue
                if filled or edge:
                    self.set(x + dx, y + dy, v)
                else:
                    self.set(x + dx, y + dy, 255)

    def text(self, x, y, s, v=0, scale=1):
        for i, ch in enumerate(s.upper()):
            glyph = FONT.get(ch, FONT[" "])
            gx = x + i * 6 * scale
            for r, row in enumerate(glyph):
                for c, bit in enumerate(row):
                    if bit == "1":
                        for sy in range(scale):
                            for sx in range(scale):
                                self.set(gx + c * scale + sx, y + r * scale + sy, v)

    def write_png(self, path):
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)
            raw.extend(self.px[y * self.w:(y + 1) * self.w])

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        with open(path, "wb") as fh:
            fh.write(b"\x89PNG\r\n\x1a\n")
            fh.write(chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)))
            fh.write(chunk(b"IDAT", zlib.compress(bytes(raw), 9)))
            fh.write(chunk(b"IEND", b""))


class Panel:
    """Maps data coordinates to a pixel rectangle on a Canvas."""

    def __init__(self, cv, left, top, right, bottom, xlim, ylim):
        self.cv = cv
        self.left, self.top, self.right, self.bottom = left, top, right, bottom
        self.xlim, self.ylim = xlim, ylim

    def px(self, x, y):
        fx = (x - self.xlim[0]) / (self.xlim[1] - self.xlim[0])
        fy = (y - self.ylim[0]) / (self.ylim[1] - self.ylim[0])
        return (self.left + fx * (self.right - self.left),
                self.bottom - fy * (self.bottom - self.top))

    def line(self, xs, ys, v=0, pattern=None, width=1):
        pts = [self.px(x, y) for x, y in zip(xs, ys) if not math.isnan(y)]
        if len(pts) >= 2:
            self.cv.polyline(pts, v, pattern, width)

    def markers(self, xs, ys, kind, v=0, filled=True):
        for x, y in zip(xs, ys):
            if math.isnan(y):
                continue
            px, py = self.px(x, y)
            self.cv.marker(_rnd(px), _rnd(py), kind, v, filled=filled)

    def frame(self):
        l, t, r, b = self.left, self.top, self.right, self.bottom
        self.cv.polyline([(l, t), (r, t), (r, b), (l, b), (l, t)], 0)

    def xticks(self, vals, fmt):
        for t in vals:
            x = _rnd(self.px(t, self.ylim[0])[0])
            self.cv.polyline([(x, self.bottom), (x, self.bottom - 5)], 0)
            s = fmt % t
            self.cv.text(x - text_width(s) // 2, self.bottom + 7, s)

    def yticks(self, vals, fmt, side="left"):
        for t in vals:
            y = _rnd(self.px(self.xlim[0], t)[1])
            s = fmt % t
            if side == "left":
                self.cv.polyline([(self.left, y), (self.left + 5, y)], 0)
                self.cv.text(self.left - 6 - text_width(s), y - 3, s)
            else:
                self.cv.polyline([(self.right, y), (self.right - 5, y)], 0)
                self.cv.text(self.right + 6, y - 3, s)


def _legend_entry(cv, x, y, label, v, pattern, kind, filled=True):
    cv.polyline([(x, y + 3), (x + 30, y + 3)], v, pattern, 2)
    if kind is not None:
        cv.marker(x + 15, y + 3, kind, v, filled=filled)
    cv.text(x + 38, y, label)


def figure_fallback(rows, shown, path):
    W, H = 1000, 560
    cv = Canvas(W, H)
    title = "Synthetic data toy: same candidates, only sampling sharpness varies"
    cv.text((W - text_width(title, 2)) // 2, 8, title, scale=2)
    ticks01 = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    # (a) reliability
    pa = Panel(cv, 70, 70, 450, 430, (0.0, 1.0), (0.0, 1.0))
    cv.text(70, 38, "(a) reliability")
    cv.text(70, 54, "y: fraction correct in bin")
    pa.line([0.0, 1.0], [0.0, 1.0], v=170, pattern=(6, 4))
    styles = [(None, "circle", 0), ((8, 4), "square", 100), ((2, 3), "triangle", 0)]
    for r, (pat, kind, v) in zip(shown, styles):
        xs, ys = reliability(r["hg"], r["hw"])
        pa.line(xs, ys, v=v, pattern=pat, width=2)
        pa.markers(xs, ys, kind, v=v)
    pa.frame()
    pa.xticks(ticks01, "%.1f")
    pa.yticks(ticks01, "%.1f")
    xl = "x: vote frequency f (bin mean)"
    cv.text((70 + 450 - text_width(xl)) // 2, 452, xl)
    _legend_entry(cv, 70, 478, "precision = frequency", 170, (6, 4), None)
    for i, (r, (pat, kind, v)) in enumerate(zip(shown, styles)):
        _legend_entry(cv, 70, 494 + 16 * i, "tau = %.1f" % r["tau"], v, pat, kind)

    # (b) sweep over temperature, twin y axes
    taus = [r["tau"] for r in rows]
    thetas = [r["theta"] for r in rows]
    overs = [r["over"] for r in rows]
    finite = [o for o in overs if not math.isnan(o)]
    lo, hi = (min(finite), max(finite)) if finite else (-1.0, 1.0)
    if hi - lo < 1e-9:
        lo, hi = lo - 0.05, hi + 0.05
    pad = 0.1 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    xlim = (0.2, 2.1)
    pb = Panel(cv, 560, 70, 920, 430, xlim, (0.0, 1.0))
    pr = Panel(cv, 560, 70, 920, 430, xlim, (lo, hi))
    cv.text(560, 38, "(b) sweep over temperature")
    cv.text(560, 54, "left: threshold theta")
    rl = "right: overconfidence"
    cv.text(920 - text_width(rl), 54, rl)
    pb.line([xlim[0], xlim[1]], [0.5, 0.5], v=150, pattern=(6, 4))
    pb.line(taus, thetas, v=0, width=2)
    pb.markers(taus, thetas, "circle", v=0)
    pr.line(taus, overs, v=0, pattern=(2, 3), width=2)
    pr.markers(taus, overs, "square", v=0, filled=False)
    pb.frame()
    pb.xticks([0.4, 0.8, 1.2, 1.6, 2.0], "%.1f")
    pb.yticks(ticks01, "%.1f")
    pr.yticks([lo + j * (hi - lo) / 4 for j in range(5)], "%+.2f", side="right")
    xl = "sampling temperature tau (lower is sharper)"
    cv.text((560 + 920 - text_width(xl)) // 2, 452, xl)
    _legend_entry(cv, 560, 478, "F1-optimal theta (left)", 0, None, "circle")
    _legend_entry(cv, 560, 494, "theta = 1/2 (left)", 150, (6, 4), None)
    _legend_entry(cv, 560, 510, "mean(f - correct), f > 1/2 (right)", 0, (2, 3),
                  "square", filled=False)

    cv.write_png(path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    gold, wrong = make_candidates(random.Random(0))
    g_total = len(gold)

    rows = []
    for i, tau in enumerate(TAUS):
        rng = random.Random(100 + i)
        hg = vote_hist(gold, tau, rng)
        hw = vote_hist(wrong, tau, rng)
        thetas, f1 = f1_curve(hg, hw, g_total)
        c_star = argmax_first(f1)
        rows.append({
            "tau": tau,
            "theta": thetas[c_star],
            "f1_star": f1[c_star],
            "f1_half": f1[K // 2],
            "over": overconfidence(hg, hw),
            "hg": hg,
            "hw": hw,
        })

    # Plain-text summary.
    print("Toy illustration on synthetic data (K=%d samples, %d inputs, %d gold items, "
          "%d wrong candidates)" % (K, N_INPUTS, g_total, len(wrong)))
    print("%6s %10s %9s %9s %9s %10s" % ("tau", "theta_opt", "F1_opt", "F1_half",
                                       "gain", "overconf"))
    for r in rows:
        print("%6.2f %10.2f %9.3f %9.3f %+9.3f %+10.3f" % (
            r["tau"], r["theta"], r["f1_star"], r["f1_half"],
            r["f1_star"] - r["f1_half"], r["over"]))
    below = int(sum(r["theta"] < 0.5 for r in rows))
    print("F1-optimal theta below 1/2 at %d of %d temperatures" % (below, len(rows)))

    # Flat JSON with 12 keys.
    results = {"k": K, "n_temps": len(rows), "below_half": below}
    shown = []
    for t in SHOW:
        j = min(range(len(TAUS)), key=lambda idx: abs(TAUS[idx] - t))
        r = rows[j]
        shown.append(r)
        tag = "t%02d" % int(round(t * 10))
        results["theta_" + tag] = round(r["theta"], 3)
        results["gain_" + tag] = round(r["f1_star"] - r["f1_half"], 4)
        results["over_" + tag] = _num(r["over"], 4)
    with open(os.path.join(OUT_DIR, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    # Figure: matplotlib if importable, else the built-in PNG renderer.
    fig_path = os.path.join(OUT_DIR, "figure.png")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        plt = None
    if plt is not None:
        figure_matplotlib(plt, rows, shown, fig_path)
        renderer = "matplotlib"
    else:
        figure_fallback(rows, shown, fig_path)
        renderer = "built-in PNG renderer (matplotlib not available)"
    print("Wrote %s/results.json and %s/figure.png via %s" % (OUT_DIR, OUT_DIR, renderer))


if __name__ == "__main__":
    main()
