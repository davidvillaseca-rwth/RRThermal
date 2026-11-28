"""Pipeline figure for the chest-ball breathing reference (chest_ball.py), as SVG + PNG preview.

Eight panels, one per step, each drawn from the real data at that step:
    1 Load video          2 Find ball            3 Track ball            4 Main motion axis
    5 Raw signal          6 Clean breathing      7 Rate + quality (SQI)  8 Breath by breath

Separate from the thermal pipeline figure (pipeline_figure.py): it only borrows that figure's
layout helpers and writes to outputs/chest_ball/.

    .venv312/Scripts/python.exe src/chest_ball_figure.py respiratorySample.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

import breathing  # noqa: E402
import chest_ball as cb  # noqa: E402
from pipeline_figure import BLUE, GREY, RED, arrows, caption, img_axes, step_title  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GREEN = "#2ecc71"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("--init", help="ball position in the first frame, X,Y (default: auto)")
    ap.add_argument("--fs", type=float, default=30.0)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "chest_ball")
    args = ap.parse_args()

    # ---------------------------------------------------------------- run the pipeline
    init = tuple(float(v) for v in args.init.split(",")) if args.init else None
    ts, xy, first = cb.track(args.video, init)
    fs = args.fs
    t, xr, yr, s, valid, axis = cb.to_signal(ts, xy, fs)
    res, pk = cb.rates(s, valid, fs)
    a0, b0 = cb.longest_run(valid)
    seg = s[a0:b0]
    clean = breathing.bandpass(seg, fs)
    f, p = breathing.spectrum(seg, fs)
    t0 = t - t[0]
    H, W = first.shape[:2]
    p0 = cb.find_ball(first) if init is None else np.asarray(init)
    # frame at the highest inhale, for panels 1 and 3
    cap = cv2.VideoCapture(str(args.video))
    k_top = int(np.nanargmin(xy[:, 1]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, k_top)
    _, top = cap.read()
    cap.release()
    rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)  # noqa: E731

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 4, left=0.035, right=0.975, top=0.86, bottom=0.2, wspace=0.32, hspace=0.6)
    ax = [fig.add_subplot(gs[i // 4, i % 4]) for i in range(8)]
    fig.text(0.035, 0.955, "Breathing reference from chest motion: processing pipeline", fontsize=17,
             weight="bold")
    fig.text(0.035, 0.918, f"Side camera, marker ball resting on the chest. {args.video.name}: "
             f"{W}×{H} px, {len(ts)} frames, {ts[-1] - ts[0]:.1f} s. Real recording, no synthetic signal.",
             fontsize=11, color="#444")

    crop = slice(int(0.5 * H), H)                        # lower part: chest and ball (search area)
    y_off = crop.start

    # 1 load
    a = ax[0]
    a.imshow(rgb(first))
    img_axes(a, "1  Load video")
    caption(fig, a, "Ordinary phone video from the side;\nthe person lies down, camera is\nstatic (background moves < 1 px).")

    # 2 find ball
    a = ax[1]
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 2] > 100) & (hsv[..., 1] < 90)
    m[: int(0.5 * H)] = False
    a.imshow(cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)[crop], cmap="gray", vmin=0, vmax=600)   # dimmed
    a.imshow(np.ma.masked_where(~m[crop], m[crop]), cmap=ListedColormap(["#f1c40f"]), alpha=0.75)
    a.add_patch(plt.Circle((p0[0], p0[1] - y_off), 24, fill=False, ec=GREEN, lw=2.5))
    img_axes(a, "2  Find ball")
    caption(fig, a, "First frame, lower half: bright, unsaturated\nblobs (yellow). Keep the largest with a\n"
            "dark surround = ball on the shirt (green).")

    # 3 track
    a = ax[2]
    pad = 85
    cx, cy = ((np.nanmin(xy, 0) + np.nanmax(xy, 0)) / 2).astype(int)
    a.imshow(rgb(top)[cy - pad:cy + pad, cx - pad:cx + pad], extent=(cx - pad, cx + pad, cy + pad, cy - pad))
    a.plot(*xy.T, color=RED, lw=0.6, alpha=0.8)
    a.set(xlim=(cx - pad, cx + pad), ylim=(cy + pad, cy - pad))
    a.add_patch(plt.Rectangle((xy[k_top, 0] - 45, xy[k_top, 1] - 45), 90, 90, fill=False, ec=GREEN, lw=1.5,
                              ls="--"))
    a.plot(*xy[k_top], "+", color=GREEN, ms=12, mew=2)
    img_axes(a, "3  Track ball")
    caption(fig, a, f"Each frame: Otsu threshold in a 90 px\nwindow (dashed), brightness-weighted\n"
            f"centroid. Red: path over {len(ts)} frames.")

    # 4 main axis
    a = ax[3]
    pc = np.c_[xr, yr] - np.c_[xr, yr].mean(0)
    a.scatter(pc[~valid, 0], -pc[~valid, 1], color="0.8", s=3, label="flagged")
    a.scatter(pc[valid, 0], -pc[valid, 1], c=t0[valid], cmap="viridis", s=3)
    L = np.abs(pc[valid]).max() * 0.9
    a.annotate("", xy=(axis[0] * L, -axis[1] * L), xytext=(-axis[0] * L, axis[1] * L),
               arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.8))
    a.text(axis[0] * L + 3, -axis[1] * L, "inhale", color=RED, fontsize=9, va="center")
    a.set(xlabel="x (px)", ylabel="up (px)", aspect="equal")
    a.legend(loc="lower right", fontsize=7.5, frameon=False, markerscale=3)
    step_title(a, "4  Main motion axis")
    caption(fig, a, "Ball moves up and sideways (colour = time).\nProject onto the main axis (PCA).")

    # 5 raw signal
    a = ax[4]
    a.plot(t0, s, color=GREY, lw=1)
    for i0, i1 in np.flatnonzero(np.diff(np.r_[0, ~valid, 0])).reshape(-1, 2):
        a.axvspan(t0[i0], t0[min(i1, len(t0) - 1)], color=RED, alpha=0.15, lw=0)
        a.text(t0[i0], s.max(), "body\nmotion", fontsize=8, va="top", ha="right", color=RED)
    a.set(xlabel="time (s)", ylabel="px along axis")
    step_title(a, "5  Raw signal")
    caption(fig, a, f"Resampled to {fs:g} Hz on the video's own\ntimestamps. Fast jumps (> 8 MAD) are\n"
            "flagged ±0.5 s and left out.")

    # 6 clean breathing
    a = ax[5]
    tc = t0[a0:b0]
    a.plot(tc, clean, color=RED, lw=1.4)
    a.plot(t0[pk], clean[pk - a0], "v", color="k", ms=6, label="inhale peak")
    a.set(xlabel="time (s)", ylabel="px (band-passed)")
    a.legend(loc="upper right", fontsize=7.5, frameon=False)
    step_title(a, "6  Clean breathing")
    caption(fig, a, f"Longest clean stretch ({res['seg_len_s']:.0f} s), band-pass\n6–51 breaths/min. "
            f"{res['n_peaks']} inhale peaks\nfound by prominence.")

    # 7 rate + SQI
    a = ax[6]
    rr, sqi = res["rr_spectral"], res["sqi"]
    a.plot(60 * f, p / p.max(), color=RED, lw=1.4)
    a.axvspan(60 * breathing.BAND[0], 60 * breathing.BAND[1], color="0.93", lw=0, zorder=-2)
    lobe = 2 * fs / len(seg) * 60
    a.axvspan(rr - lobe, rr + lobe, color=RED, alpha=0.15, lw=0, zorder=-1)
    a.annotate(f"{rr:.1f} /min\nSQI {sqi:.2f}", (rr, 1.0), (rr + 8, 0.75), fontsize=9,
               arrowprops=dict(arrowstyle="-", color="k", lw=0.6))
    a.set(xlabel="breaths/min", ylabel="power", xlim=(0, 55), ylim=(0, 1.1), yticks=[])
    step_title(a, "7  Rate + quality (SQI)")
    caption(fig, a, "Spectrum peak = rate. SQI = share of\nbreathing-band power in the peak\n(same method as the thermal pipeline).")

    # 8 breath by breath
    a = ax[7]
    bb = 60 / np.diff(t[pk])
    a.plot(t0[pk[1:]], bb, "o-", color=BLUE, ms=5, label="per breath")
    a.axhline(rr, color=RED, lw=1, ls="--", label=f"spectral {rr:.1f}")
    a.axhline(res["rr_peaks"], color="k", lw=1, ls=":", label=f"median interval {res['rr_peaks']:.1f}")
    a.set(xlabel="time (s)", ylabel="breaths/min", xlim=(0, t0[-1]), ylim=(0, 20))
    a.legend(loc="lower right", fontsize=7.5, frameon=False)
    step_title(a, "8  Breath by breath")
    caption(fig, a, "60 / interval between inhale peaks.\nTwo independent rates agree; this\nbecomes the thermal reference.")

    arrows(fig, ax)
    fig.text(0.035, 0.035,
             "Signal units are pixels, not volume: amplitude depends on camera distance and angle, so only timing and "
             "rate are used. No independent reference exists for this clip (rates checked against the visible breaths).\n"
             "To serve as the reference for a thermal recording the two cameras still need a shared clock or a sync event. "
             "Thresholds are tuned for a light ball on a dark shirt.",
             fontsize=8, color="#444", va="bottom")

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / "pipeline_chest_ball"
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=110)
    print(f"rate {rr:.1f} (spectral, SQI {sqi:.2f}), {res['rr_peaks']:.1f} (peaks); saved {stem}.svg/.png")


if __name__ == "__main__":
    main()
