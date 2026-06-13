#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from argparse import ArgumentParser
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from os import path
from scipy.io import wavfile

from visualmic.sound_from_video import sound_from_video
from visualmic.sound_spectral_subtraction import get_soud_spec_sub


def parse_args():
    parser = ArgumentParser()
    parser.add_argument('input_video', help='The path of the input video')
    parser.add_argument('-o', '--output', default='recoveredsound.wav',
                        help='Base output wav path. If a directory is given, files will be created inside it.')
    parser.add_argument('-s', '--sampling-rate', type=int, default=None,
                        help='Sampling rate for output wav (default: round(video fps) or given -s)')
    parser.add_argument('--downsample-factor', type=float, default=0.1)
    parser.add_argument('--nscale', type=int, default=6, help='Initial nscale; will auto-decrease if needed')
    parser.add_argument('--norientation', type=int, default=2)
    parser.add_argument('--no-specsub', action='store_true', help='Disable spectral subtraction outputs')
    parser.add_argument('--no-plot', action='store_true', help='Disable spectrogram plots')
    return parser.parse_args()


def plot_specgram(sound, sampling_rate, title=None):
    plt.figure()
    plt.specgram(sound, Fs=sampling_rate, cmap=plt.get_cmap('jet'))
    plt.xlabel('Time (sec)')
    plt.ylabel('Frequency (Hz)')
    plt.colorbar().set_label('PSD (dB)')
    if title:
        plt.title(title)
    plt.show()


def select_roi_4points_once(frame, window_name):
    points = []

    def draw_overlay(img):
        vis = img.copy()
        for i, p in enumerate(points):
            cv.circle(vis, p, 5, (0, 255, 0), -1)
            cv.putText(vis, f"{i+1}", (p[0] + 6, p[1] - 6),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv.LINE_AA)

        if len(points) >= 2:
            for i in range(len(points) - 1):
                cv.line(vis, points[i], points[i + 1], (0, 255, 0), 2)

        if len(points) == 4:
            cv.line(vis, points[3], points[0], (0, 255, 0), 2)
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            cv.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)

        help_text = "LMB:add | ENTER:confirm | r:reset | z/backspace:undo | ESC:cancel"
        cv.putText(vis, help_text, (10, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv.LINE_AA)
        return vis

    def on_mouse(event, x, y, flags, userdata):
        nonlocal points
        if event == cv.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv.namedWindow(window_name, cv.WINDOW_NORMAL)
    cv.setMouseCallback(window_name, on_mouse)

    while True:
        cv.imshow(window_name, draw_overlay(frame))
        key = cv.waitKey(20) & 0xFF
        if key == 27:  # ESC
            cv.destroyWindow(window_name)
            return None
        elif key == ord('r'):
            points = []
        elif key in (8, ord('z')):
            if points:
                points.pop()
        elif key in (13, 10):
            if len(points) == 4:
                break

    cv.destroyWindow(window_name)
    return np.array(points, dtype=np.int32)


def points_to_bbox(points, frame_shape):
    h, w = frame_shape[:2]
    xs = points[:, 0].tolist()
    ys = points[:, 1].tolist()
    x1 = max(0, min(xs))
    x2 = min(w - 1, max(xs))
    y1 = max(0, min(ys))
    y2 = min(h - 1, max(ys))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid ROI bbox.")
    return int(x1), int(y1), int(x2), int(y2)


def ensure_even_bbox(bbox, min_size=16):
    """
    Make ROI width/height even by shrinking x2/y2 by 1 if needed.
    Ensures output ROI >= min_size.
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1

    if w % 2 == 1:
        x2 -= 1
        w -= 1
    if h % 2 == 1:
        y2 -= 1
        h -= 1

    if w < min_size or h < min_size:
        raise ValueError(f"ROI too small after even-fix: {w}x{h}. Please select larger ROI.")

    return (x1, y1, x2, y2), w, h


def crop_video_to_roi(input_path, output_path, bbox):
    """
    Crop full video to bbox and save as a temp ROI video (even-sized).
    Returns: fps, out_w, out_h
    """
    bbox, out_w, out_h = ensure_even_bbox(bbox, min_size=16)

    x1, y1, x2, y2 = bbox
    cap = cv.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(input_path)

    fps = cap.get(cv.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = 30.0
    fps = float(fps)

    fourcc = cv.VideoWriter_fourcc(*'MJPG')
    writer = cv.VideoWriter(output_path, fourcc, fps, (out_w, out_h), True)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        roi = frame[y1:y2, x1:x2]
        writer.write(roi)

    cap.release()
    writer.release()
    return fps, out_w, out_h


def sound_from_video_autoscale(video_path, nscale_init, norientation, downsample_factor):
    """
    Try sound_from_video with nscale decreasing until it succeeds.
    Returns: sound, used_nscale
    """
    last_err = None
    for nscale in range(int(nscale_init), 0, -1):
        vcap = cv.VideoCapture(video_path)
        try:
            snd = sound_from_video(vcap, nscale, norientation, downsample_factor=downsample_factor)
            vcap.release()
            return snd, nscale
        except ValueError as e:
            vcap.release()
            last_err = e
            if "Cannot build pyramid higher than" in str(e):
                continue
            raise
    raise last_err


def resolve_output_paths(output_arg):
    """
    If output_arg is a directory (endswith '/' or exists as dir), create files inside.
    Else treat as a base wav filename.
    Returns: out_dir, stem, ext
    """
    # if user passed a directory path
    if output_arg.endswith("/") or (path.exists(output_arg) and path.isdir(output_arg)):
        out_dir = output_arg.rstrip("/")
        stem = "recoveredsound"
        ext = ".wav"
        return out_dir, stem, ext

    out_dir, file = path.split(output_arg)
    stem, ext = path.splitext(file)
    if out_dir == "":
        out_dir = "."
    if ext == "":
        ext = ".wav"
    return out_dir, stem, ext

def save_spectrogram(sound, sampling_rate, out_path, title):
    plt.figure(figsize=(10, 6))
    Pxx, freqs, bins, im = plt.specgram(
        sound,
        Fs=sampling_rate,
        cmap='jet',
        scale='dB'
    )
    plt.xlabel('Time (sec)')
    plt.ylabel('Frequency (Hz)')
    cbar = plt.colorbar()
    cbar.set_label('PSD (dB)')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_psd(sound, sampling_rate, out_path, title):
    from scipy.signal import welch

    f, Pxx = welch(sound, fs=sampling_rate, nperseg=2048)

    plt.figure(figsize=(8, 5))
    plt.semilogy(f, Pxx)
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('PSD [V**2/Hz]')
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    
def save_all_plots(sound_raw, sound_specsub, sampling_rate, base_name):
    """
    base_name example:
    /path/result_roi1
    will generate:
    result_roi1_spec.png
    result_roi1_specsub_spec.png
    result_roi1_psd.png
    """

    save_spectrogram(
        sound_raw,
        sampling_rate,
        base_name + "_spectrogram.png",
        "Spectrogram - Phase-based audio"
    )

    save_spectrogram(
        sound_specsub,
        sampling_rate,
        base_name + "_spectrogram_specsub.png",
        "Spectrogram - Phase-based SpecSub audio"
    )

    save_psd(
        sound_specsub,
        sampling_rate,
        base_name + "_psd.png",
        "PSD - Phase-based SpecSub audio"
    )
        

if __name__ == '__main__':
    args = parse_args()

    # Open first frame for ROI selection
    cap0 = cv.VideoCapture(args.input_video)
    if not cap0.isOpened():
        raise FileNotFoundError(args.input_video)
    ret, first = cap0.read()
    fps0 = cap0.get(cv.CAP_PROP_FPS)
    cap0.release()
    if not ret or first is None:
        raise RuntimeError("Failed to read first frame.")

    sr = round(fps0) if args.sampling_rate is None else args.sampling_rate

    # Select two ROIs (each 4 points)
    pts1 = select_roi_4points_once(first, "ROI #1: click 4 points")
    if pts1 is None:
        raise RuntimeError("ROI #1 cancelled.")
    pts2 = select_roi_4points_once(first, "ROI #2: click 4 points")
    if pts2 is None:
        raise RuntimeError("ROI #2 cancelled.")

    bbox1 = points_to_bbox(pts1, first.shape)
    bbox2 = points_to_bbox(pts2, first.shape)

    out_dir, stem, ext = resolve_output_paths(args.output)

    # Temp ROI videos
    roi_video1 = path.join(out_dir, f"{stem}_roi1_tmp.avi")
    roi_video2 = path.join(out_dir, f"{stem}_roi2_tmp.avi")

    fps1, w1, h1 = crop_video_to_roi(args.input_video, roi_video1, bbox1)
    fps2, w2, h2 = crop_video_to_roi(args.input_video, roi_video2, bbox2)

    print(f"[INFO] ROI1 temp video: {roi_video1} ({w1}x{h1} @ {fps1:.2f} fps)")
    print(f"[INFO] ROI2 temp video: {roi_video2} ({w2}x{h2} @ {fps2:.2f} fps)")
    print(f"[INFO] Output wav sampling rate: {sr}")

    # ROI1 sound (auto nscale)
    sound1, used1 = sound_from_video_autoscale(
        roi_video1, args.nscale, args.norientation, args.downsample_factor
    )
    print(f"[ROI1] sound_from_video succeeded with nscale={used1}")

    wav1 = path.join(out_dir, f"{stem}_roi1{ext}")
    wavfile.write(wav1, sr, sound1)
    if not args.no_plot:
        plot_specgram(sound1, sr, title=f"ROI #1 raw (nscale={used1})")

    if not args.no_specsub:
        sound1_specsub = get_soud_spec_sub(sound1)
        wav1s = path.join(out_dir, f"{stem}_roi1_specsub{ext}")
        wavfile.write(wav1s, sr, sound1_specsub)
        if not args.no_plot:
            plot_specgram(sound1_specsub, sr, title="ROI #1 specsub")

    # ROI2 sound (auto nscale)
    sound2, used2 = sound_from_video_autoscale(
        roi_video2, args.nscale, args.norientation, args.downsample_factor
    )
    print(f"[ROI2] sound_from_video succeeded with nscale={used2}")

    wav2 = path.join(out_dir, f"{stem}_roi2{ext}")
    wavfile.write(wav2, sr, sound2)
    if not args.no_plot:
        plot_specgram(sound2, sr, title=f"ROI #2 raw (nscale={used2})")

    if not args.no_specsub:
        sound2_specsub = get_soud_spec_sub(sound2)
        wav2s = path.join(out_dir, f"{stem}_roi2_specsub{ext}")
        wavfile.write(wav2s, sr, sound2_specsub)
        if not args.no_plot:
            plot_specgram(sound2_specsub, sr, title="ROI #2 specsub")

    print("[OK] Saved:")
    print(" ", wav1)
    if not args.no_specsub:
        print(" ", wav1s)
    print(" ", wav2)
    if not args.no_specsub:
        print(" ", wav2s)
    print("[INFO] Temp ROI videos kept (you can delete if you want):")
    print(" ", roi_video1)
    print(" ", roi_video2)
    # ROI1 plots
    save_all_plots(sound1, sound1_specsub, sr,
               path.join(out_dir, f"{stem}_roi1"))

    # ROI2 plots
    save_all_plots(sound2, sound2_specsub, sr,
               path.join(out_dir, f"{stem}_roi2"))
