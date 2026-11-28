"""Breathing signal from a marker ball on the chest, filmed from the side by an ordinary camera.

Intended as the breathing reference for the thermal recordings: a light-coloured ball (or
crumpled paper) rests on a dark shirt and rises and falls with the chest.

1. Find the ball in the first frame: the largest bright, low-saturation blob in the lower part
   of the image whose surrounding ring is dark (i.e. it sits on the shirt). Override with --init.
2. Track it: in a window around the last position, Otsu-threshold the brightness, take the blob
   nearest the last position and its brightness-weighted centroid (sub-pixel). A frame where no
   blob is found, or the blob area jumps by more than 50 %, is a tracking loss (NaN).
3. Signal: project the (x, y) track onto its first principal axis (chest motion is not purely
   vertical in a side view), sign chosen so that the ball going up (inhale) is positive.
   Timestamps come from the video container and the track is resampled onto an even grid
   (phone videos drop or repeat frames).
4. Artifacts: frames where the ball moves much faster than breathing explains (speed above
   median + `--k-mad` x MAD, after smoothing) are flagged, +-0.5 s around each, as body motion.
5. Rate: (a) spectral peak in 6-51 breaths/min over the longest clean stretch
   (breathing.spectral_rate) and (b) 60 / median interval between inhale peaks.

Outputs in --out: <stem>_signal.csv (t, x, y, signal, valid), <stem>_summary.png and, with
--video, <stem>_overlay.mp4.

    .venv312/Scripts/python.exe src/chest_ball.py respiratorySample.mp4 --video
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from scipy import signal

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from breathing import BAND, bandpass, spectral_rate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- detection
def find_ball(bgr: np.ndarray, top_frac: float = 0.5, v_min: int = 100, s_max: int = 90,
              ring_v_max: float = 70, min_area: int = 80):
    """(x, y) of the largest bright, unsaturated blob below `top_frac` with a dark surround."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] > v_min) & (hsv[..., 1] < s_max)).astype(np.uint8)
    m[: int(top_frac * m.shape[0])] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    best, best_area = None, 0
    for i in range(1, n):
        if st[i, 4] < min_area or st[i, 4] <= best_area:
            continue
        blob = (lab == i).astype(np.uint8)
        ring = cv2.dilate(blob, np.ones((15, 15), np.uint8)) - blob
        if hsv[..., 2][ring > 0].mean() < ring_v_max:
            best, best_area = cen[i], st[i, 4]
    if best is None:
        raise RuntimeError("no ball found in the first frame; pass --init X,Y")
    return np.asarray(best, float)


def locate(v: np.ndarray, p: np.ndarray, half: int):
    """Brightness-weighted centroid and area of the blob nearest p inside a (2*half)^2 window."""
    H, W = v.shape
    x0, y0 = max(int(p[0]) - half, 0), max(int(p[1]) - half, 0)
    win = v[y0:min(y0 + 2 * half, H), x0:min(x0 + 2 * half, W)]
    _, b = cv2.threshold(win, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, st, cen = cv2.connectedComponentsWithStats(b)
    if n < 2:
        return None, 0
    loc = p - (x0, y0)
    i = 1 + int(np.argmin([np.hypot(*(cen[k] - loc)) for k in range(1, n)]))
    yy, xx = np.nonzero(lab == i)
    w = win[yy, xx].astype(float)
    return np.array([(xx * w).sum() / w.sum() + x0, (yy * w).sum() / w.sum() + y0]), int(st[i, 4])


def track(path: Path, init=None, half: int = 45):
    """Per-frame timestamps (s), positions (n, 2) with NaN for losses, and the first frame."""
    cap = cv2.VideoCapture(str(path))
    ok, first = cap.read()
    if not ok:
        raise RuntimeError(f"cannot read {path}")
    p = np.asarray(init, float) if init is not None else find_ball(first)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ts, xy, area0 = [], [], None
    while True:
        ok, im = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        q, area = locate(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 2], p, half)
        area0 = area0 or area
        if q is None or not 0.5 < area / area0 < 1.5:
            xy.append((np.nan, np.nan))                   # lost: keep searching at last position
            continue
        p = q
        xy.append(q)
    cap.release()
    return np.array(ts), np.array(xy), first


# ----------------------------------------------------------------------------- signal
def to_signal(ts, xy, fs: float, k_mad: float = 8, pad_s: float = 0.5):
    """Resample onto an even grid, project on the main motion axis, flag losses and fast motion."""
    good = np.isfinite(xy[:, 0])
    t = np.arange(ts[0], ts[-1], 1 / fs)
    xr = np.interp(t, ts[good], xy[good, 0])
    yr = np.interp(t, ts[good], xy[good, 1])
    # samples nearer than one frame to a lost frame are invalid
    lost = np.interp(t, ts, (~good).astype(float)) > 0
    # main motion axis from the clean part; up (smaller y) = positive
    P = np.c_[xr, yr] - np.c_[xr, yr].mean(0)
    axis = np.linalg.svd(P[~lost], full_matrices=False)[2][0]
    if axis[1] > 0:
        axis = -axis
    s = P @ axis
    # fast-motion artifacts
    sm = signal.savgol_filter(np.c_[xr, yr], max(5, int(fs * 0.2) | 1), 2, axis=0)
    speed = np.hypot(*np.gradient(sm, 1 / fs, axis=0).T)
    med = np.median(speed)
    fast = speed > med + k_mad * 1.4826 * np.median(np.abs(speed - med))
    bad = np.convolve(fast | lost, np.ones(2 * int(pad_s * fs) + 1), "same") > 0
    return t, xr, yr, s, ~bad, axis


def longest_run(valid: np.ndarray):
    """(start, stop) of the longest run of True."""
    d = np.diff(np.r_[0, valid.astype(int), 0])
    starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if not len(starts):
        return 0, 0
    k = np.argmax(stops - starts)
    return starts[k], stops[k]


def rates(s, valid, fs):
    """Spectral and peak-interval rate over the longest valid stretch, plus inhale peak indices."""
    a, b = longest_run(valid)
    seg = s[a:b]
    out = {"seg_start_s": a / fs, "seg_len_s": (b - a) / fs}
    if b - a < 10 * fs:
        return out, np.array([], int)
    rr, sqi, _ = spectral_rate(seg, fs)
    f = bandpass(seg, fs)
    pk, _ = signal.find_peaks(f, distance=int(fs / BAND[1]), prominence=0.3 * np.std(f))
    out.update(rr_spectral=rr, sqi=sqi, n_peaks=len(pk))
    if len(pk) >= 2:
        ibi = np.diff(pk) / fs
        out.update(rr_peaks=60 / np.median(ibi), ibi_s=ibi)
    return out, pk + a


# ----------------------------------------------------------------------------- output
def plot_summary(path, t, xr, yr, s, valid, pk, res, axis, title):
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    t0 = t - t[0]
    ax[0].plot(t0, xr - xr.mean(), label="x")
    ax[0].plot(t0, -(yr - yr.mean()), label="-y (up)")
    ax[0].set_ylabel("ball position (px)")
    ax[0].legend(loc="upper right")
    ax[1].plot(t0, s, color="0.6", lw=1, label="raw")
    sv = np.where(valid, s, np.nan)
    ax[1].plot(t0, sv, color="C0", label="valid")
    ax[1].plot(t0[pk], s[pk], "v", color="C3", label="inhale peak")
    for a, b in zip(*np.nonzero(np.diff(np.r_[0, ~valid, 0]))[0].reshape(-1, 2).T):
        ax[1].axvspan(t0[a], t0[min(b, len(t0) - 1)], color="C3", alpha=0.15)
    ax[1].set_ylabel(f"along axis ({axis[0]:+.2f}, {-axis[1]:+.2f}) px")
    ax[1].legend(loc="upper right")
    if len(pk) >= 2:
        ax[2].step(t0[pk[1:]], 60 / np.diff(t[pk]), where="pre", marker="o")
    ax[2].set_ylabel("breath-by-breath (br/min)")
    ax[2].set_xlabel("time (s)")
    txt = "  ".join(f"{k}={v:.1f}" for k, v in res.items() if np.isscalar(v))
    fig.suptitle(f"{title}\n{txt}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_video(path, video, ts, xy, t, s, valid, fs):
    """Video with the tracked ball marked and the signal scrolling underneath."""
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(3)), int(cap.get(4))
    ph = 160
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fs, (W, H + ph))
    lo, hi = np.nanmin(s), np.nanmax(s)
    span = int(10 * fs)
    for k, tk in enumerate(ts):
        ok, im = cap.read()
        if not ok:
            break
        if np.isfinite(xy[k, 0]):
            cv2.circle(im, tuple(int(v) for v in xy[k]), 10, (0, 0, 255), 2)
        panel = np.full((ph, W, 3), 255, np.uint8)
        j = int(np.clip(np.searchsorted(t, tk), 1, len(t) - 1))
        a = max(0, j - span)
        xs = np.linspace(0, W - 1, span)[-(j - a):].astype(int)
        ys = (ph - 10 - (s[a:j] - lo) / (hi - lo + 1e-9) * (ph - 20)).astype(int)
        for i in range(1, len(xs)):
            col = (200, 90, 0) if valid[a + i] else (60, 60, 220)
            cv2.line(panel, (xs[i - 1], ys[i - 1]), (xs[i], ys[i]), col, 2)
        cv2.putText(panel, f"{tk:5.1f} s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        out.write(np.vstack([im, panel]))
    cap.release()
    out.release()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("--init", help="ball position in the first frame, X,Y (default: auto)")
    ap.add_argument("--half", type=int, default=45, help="half-size of the search window (px)")
    ap.add_argument("--fs", type=float, default=30.0, help="output sample rate (Hz)")
    ap.add_argument("--k-mad", type=float, default=8.0, help="fast-motion threshold in MADs")
    ap.add_argument("--video", dest="make_video", action="store_true", help="also write overlay video")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "chest_ball")
    a = ap.parse_args()

    init = tuple(float(v) for v in a.init.split(",")) if a.init else None
    ts, xy, _ = track(a.video, init, a.half)
    t, xr, yr, s, valid, axis = to_signal(ts, xy, a.fs, a.k_mad)
    res, pk = rates(s, valid, a.fs)

    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.video.stem
    np.savetxt(a.out / f"{stem}_signal.csv", np.c_[t, xr, yr, s, valid], delimiter=",",
               fmt=["%.4f", "%.3f", "%.3f", "%.3f", "%d"], header="t_s,x_px,y_px,signal_px,valid",
               comments="")
    plot_summary(a.out / f"{stem}_summary.png", t, xr, yr, s, valid, pk, res, axis, a.video.name)
    if a.make_video:
        write_video(a.out / f"{stem}_overlay.mp4", a.video, ts, xy, t, s, valid, a.fs)

    print(f"{len(ts)} frames, {np.isnan(xy[:, 0]).sum()} lost, "
          f"{(~valid).mean():.0%} of samples flagged")
    for k, v in res.items():
        print(f"  {k}: {np.round(v, 2)}")


if __name__ == "__main__":
    main()
