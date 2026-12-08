import argparse
import json
import mmap
import re
import statistics
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter, find_peaks

CHANNELS = ["500k_R", "500k_X", "500k_Y", "5M_R", "5M_X", "5M_Y"]
OUTPUT_CHANNELS = ["500k_R", "5M_R"]


def parse(line):
    (a, b) = line.strip().split(b";")
    return (float(a), float(b))


def lower_byte(m, start, end, target):
    (lo, hi) = (start, end)
    while hi - lo > 512:
        mid = (lo + hi) // 2
        p = m.find(b"\n", mid, end) + 1
        if p <= 0 or p >= end:
            hi = mid
            continue
        q = m.find(b"\n", p, end)
        if q < 0:
            q = end
        (t, _) = parse(m[p:q])
        if t < target:
            lo = p
        else:
            hi = mid
    p = start if lo == start else m.find(b"\n", lo, end) + 1
    while p < end:
        q = m.find(b"\n", p, end)
        if q < 0:
            q = end
        if parse(m[p:q])[0] >= target:
            return p
        p = q + 1
    return end


def readwindow(m, a, b, t0, t1):
    p = lower_byte(m, a, b, t0)
    q = lower_byte(m, a, b, t1)
    raw = m[p:q].replace(b";", b" ")
    arr = np.fromstring(raw.decode("ascii"), sep=" ")
    return arr.reshape(-1, 2)


def inspect_raw(path):
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        p = 3 if mm[:3] == b"\xef\xbb\xbf" else 0
        while mm[p : p + 1] == b"%":
            q = mm.find(b"\n", p)
            if q < 0:
                raise RuntimeError("Header without data")
            p = q + 1
        first = mm[p : mm.find(b"\n", p)]
        if b";" not in first:
            raise RuntimeError("Expected time; amplitude TXT format")
        token = b"\n" + first.split(b";")[0] + b";"
        starts = [p]
        cursor = p
        while True:
            at = mm.find(token, cursor)
            if at < 0:
                break
            starts.append(at + 1)
            cursor = at + len(token)
        declared = re.findall(b"/demods/(\\d+)/sample\\.([RXY])", mm[:p])
        dual = [(b"0", b"R"), (b"1", b"R")]
        six = [(d, c) for d in (b"0", b"1") for c in (b"R", b"X", b"Y")]
        if declared not in (dual, six):
            raise ValueError(
                f"{path.name}: expected dual R or six-channel instrument header, found {declared}"
            )
        names = OUTPUT_CHANNELS if declared == dual else CHANNELS
        if len(starts) != len(names):
            raise RuntimeError(
                f"{path.name}: header declares {len(names)} blocks, found {len(starts)}. Channel blocks must share the same initial timestamp text."
            )
        ends = starts[1:] + [len(mm)]
        channels = []
        dt = []
        for (a, b) in zip(starts, ends):
            first_t = float(mm[a : mm.find(b"\n", a, b)].split(b";")[0])
            end = b
            while mm[end - 1 : end] in (b"\r", b"\n"):
                end -= 1
            last_t = float(mm[mm.rfind(b"\n", a, end) + 1 : end].split(b";")[0])
            sample = []
            at = a
            for _ in range(128):
                q = mm.find(b"\n", at, b)
                if q < 0:
                    break
                sample.append(float(mm[at:q].split(b";")[0]))
                at = q + 1
            differences = [y - x for (x, y) in zip(sample, sample[1:])]
            if not differences or min(differences) <= 0:
                raise RuntimeError("Non-increasing source timestamps")
            dt.append(statistics.median(differences))
            if mm[b - 1 : b] != b"\n":
                raise RuntimeError("Expected newline at each channel end")
            channels.append(dict(start=a, end=b, first=first_t, last=last_t))
    return dict(channels=channels, channel_names=list(names))


P = {
    "smooth_ms": 0.3,
    "baseline_block_s": 0.2,
    "noise_block_s": 1.0,
    "peak_snr": 6.0,
    "prominence_snr": 5.0,
    "minimum_peak_width_ms": 0.12,
    "lobe_gap_ms": [0.25, 35.0],
    "minimum_lobe_ratio": 0.15,
    "boundary_search_ms": 30.0,
    "return_stable_ms": 0.35,
    "event_duration_ms": [0.6, 100.0],
    "pair_delay_ms": [3.0, 250.0],
    "wide_to_narrow_lobe_gap_min_ratio": 1.35,
    "points": 256,
}


def mad(a):
    return max(float(np.median(abs(a - np.median(a))) * 1.4826022185), 1e-12)


def fullchannel(mm, c):
    parts = []
    p = c["byte_start"]
    end = c["byte_end"]
    while p < end:
        q = min(p + 8 * 1024 * 1024, end)
        if q < end:
            q = mm.find(b"\n", q, end) + 1
            if q <= 0:
                q = end
        raw = mm[p:q].replace(b";", b" ")
        parts.append(np.fromstring(raw, sep=" ").reshape(-1, 2))
        p = q
    a = np.concatenate(parts)
    del parts
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite input channel")
    if np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError("Nonmonotonic input timestamps")
    return a


def blocks(v, t, fs, seconds, fun):
    size = int(fs * seconds)
    starts = np.arange(0, len(v), size)
    centers = np.array([t[min(s + size // 2, len(v) - 1)] for s in starts])
    vals = np.array([fun(v[s : min(s + size, len(v))]) for s in starts])
    return np.interp(t, centers, vals).astype(np.float32)


def detect_bipolar(t, signal, fs):
    smooth = savgol_filter(
        signal, max(5, int(fs * P["smooth_ms"] / 1000) | 1), 2
    ).astype(np.float32)
    base = blocks(smooth, t, fs, P["baseline_block_s"], np.median)
    residual = smooth - base
    noise = blocks(residual, t, fs, P["noise_block_s"], mad)
    peaks = []
    for sign in (1, -1):
        (idx, _) = find_peaks(
            sign * residual,
            height=P["peak_snr"] * noise,
            prominence=P["prominence_snr"] * noise,
            distance=max(1, int(fs * 0.00025)),
            width=max(1, fs * P["minimum_peak_width_ms"] / 1000),
        )
        peaks.extend(((int(i), sign) for i in idx))
    peaks.sort()
    candidates = []
    stable = max(3, int(fs * P["return_stable_ms"] / 1000))
    search = int(fs * 0.03)
    for ((a, sa), (b, sb)) in zip(peaks[:-1], peaks[1:]):
        if sa == sb:
            continue
        gap = (t[b] - t[a]) * 1000
        if not P["lobe_gap_ms"][0] <= gap <= P["lobe_gap_ms"][1]:
            continue
        ns = max(float(noise[a]), float(noise[b]))
        amp = max(abs(residual[a]), abs(residual[b]))
        p2p = abs(residual[a] - residual[b])
        if (
            min(abs(residual[a]), abs(residual[b])) / max(amp, 1e-12)
            < P["minimum_lobe_ratio"]
        ):
            continue
        th = max(2.5 * ns, 0.06 * amp)
        left0 = max(0, a - search)
        right1 = min(len(t), b + search)
        left = (
            np.convolve(
                (abs(residual[left0:a]) <= th).astype(np.int16),
                np.ones(stable, dtype=np.int16),
                mode="valid",
            )
            if a - left0 >= stable
            else np.array([])
        )
        right = (
            np.convolve(
                (abs(residual[b:right1]) <= th).astype(np.int16),
                np.ones(stable, dtype=np.int16),
                mode="valid",
            )
            if right1 - b >= stable
            else np.array([])
        )
        li = np.flatnonzero(left == stable)
        ri = np.flatnonzero(right == stable)
        if not len(li) or not len(ri):
            continue
        lo = left0 + li[-1]
        hi = b + ri[0] + stable
        pad = int(fs * 0.0005)
        lo = max(0, lo - pad)
        hi = min(len(t) - 1, hi + pad)
        duration = (t[hi] - t[lo]) * 1000
        if not P["event_duration_ms"][0] <= duration <= P["event_duration_ms"][1]:
            continue
        guard = max(stable, int(fs * 0.001))
        pre0 = max(0, lo - guard)
        post1 = min(len(t), hi + guard)
        if pre0 == lo or post1 == hi:
            continue
        before = smooth[pre0:lo]
        after = smooth[hi:post1]
        if abs(np.median(after) - np.median(before)) > max(6 * ns, 0.15 * p2p):
            continue
        if max(mad(before), mad(after)) > max(5 * ns, 0.15 * p2p):
            continue
        if np.max(np.diff(t[lo : hi + 1])) > 1.5 / fs:
            continue
        window = residual[lo : hi + 1]
        if np.max(abs(window)) > 1.3 * amp:
            continue
        candidates.append(
            {
                "start_s": float(t[lo]),
                "end_s": float(t[hi]),
                "peak1_s": float(t[a]),
                "peak2_s": float(t[b]),
                "center_s": float((t[a] + t[b]) / 2),
                "lobe_gap_ms": float(gap),
                "duration_ms": float(duration),
                "polarity": int(sa),
                "p2p_500R_uV": float(p2p * 1000000.0),
                "noise_500R_uV": float(ns * 1000000.0),
                "snr_500R": float(p2p / ns),
            }
        )
    kept = []
    for c in sorted(candidates, key=lambda r: -r["snr_500R"]):
        if any((c["start_s"] < e["end_s"] and c["end_s"] > e["start_s"] for e in kept)):
            continue
        else:
            kept.append(c)
    kept.sort(key=lambda r: r["start_s"])
    for (i, c) in enumerate(kept):
        c["event_id"] = i
    return kept


def pair_bipolar(events):
    proposals = []
    for (i, (a, b)) in enumerate(zip(events[:-1], events[1:])):
        delay = (b["center_s"] - a["center_s"]) * 1000
        ratio = b["lobe_gap_ms"] / a["lobe_gap_ms"]
        if (
            P["pair_delay_ms"][0] <= delay <= P["pair_delay_ms"][1]
            and ratio >= P["wide_to_narrow_lobe_gap_min_ratio"]
        ):
            proposals.append((i, i + 1, delay, ratio))
    usage = Counter((i for p in proposals for i in p[:2]))
    return [
        dict(narrow_event=i, wide_event=j, delay_ms=float(d), width_ratio=float(r))
        for (i, j, d, r) in proposals
        if usage[i] == usage[j] == 1
    ]


def refine(e, t, sm, fs):
    (lo, hi) = np.searchsorted(t, [e["start_s"], e["end_s"]])
    hi += 1
    g = max(8, int(fs * 0.003))
    pre = lo - g
    post = hi + g
    if pre < 0 or post >= len(t):
        return (None, ["record_edge"])
    bt = np.array([np.median(t[pre:lo]), np.median(t[hi:post])])
    bv = np.array([np.median(sm[pre:lo]), np.median(sm[hi:post])])
    baseline = np.interp(t[pre:post], bt, bv)
    rr = sm[pre:post] - baseline
    y = rr[g : g + hi - lo]
    amp = float(np.ptp(y))
    noise = e["noise_500R_uV"] * 1e-06
    flags = []
    if amp <= 0:
        return (None, ["zero_amplitude"])
    if abs(bv[1] - bv[0]) > max(6 * noise, 0.15 * amp):
        flags.append("baseline_step")
    flanks = np.r_[rr[:g], rr[-g:]]
    if max(mad(rr[:g]), mad(rr[-g:])) > max(4 * noise, 0.06 * amp):
        flags.append("unstable_external_baseline")
    if np.percentile(abs(flanks), 95) > max(6 * noise, 0.12 * amp):
        flags.append("external_response_overlap")
    counts = []
    for sign in (1, -1):
        (pk, _) = find_peaks(
            sign * y,
            height=max(5 * noise, 0.12 * amp),
            prominence=max(5 * noise, 0.25 * amp),
            distance=max(1, int(fs * 0.00025)),
        )
        counts.append(len(pk))
    if counts != [1, 1]:
        flags.append("not_one_positive_one_negative_lobe")
    k = max(3, int(fs * 0.00025))
    if max(abs(np.median(y[:k])), abs(np.median(y[-k:]))) > max(4 * noise, 0.12 * amp):
        flags.append("incomplete_boundary")
    active = np.flatnonzero(abs(y) > max(3 * noise, 0.06 * max(abs(y))))
    if not len(active):
        return (None, flags + ["no_signal_support"])
    a = lo + int(active[0])
    b = lo + int(active[-1])
    pad = max(3, int(0.1 * (b - a + 1)))
    start = a - pad
    end = b + pad
    if start < pre or end >= post:
        flags.append("insufficient_context")
    if 0 <= start < end < len(t) and (not bt[0] < t[start] < t[end] < bt[1]):
        flags.append("baseline_anchor_inside_window")
    if start >= pre and end < post:
        outside = np.r_[rr[: start - pre], rr[end - pre + 1 :]]
        if len(outside) and np.percentile(abs(outside), 98) > max(
            6 * noise, 0.12 * amp
        ):
            flags.append("nearby_response")
    if flags:
        return (None, flags)
    return (
        dict(
            start_s=float(t[start]),
            end_s=float(t[end]),
            baseline_times_s=bt.tolist(),
            baseline_values_R_V=bv.tolist(),
            guard_intervals_s=[
                [float(t[pre]), float(t[lo])],
                [float(t[hi]), float(t[post - 1])],
            ],
            p2p_R_V=amp,
            noise_R_V=noise,
            old_event_id=e["event_id"],
            polarity=e["polarity"],
        ),
        [],
    )


def legacy_single_bipolar(e, t, v):
    (lo, hi) = np.searchsorted(t, [e["start_s"], e["end_s"]])
    hi += 1
    vals = v[lo:hi].astype(np.float32)
    nb = max(3, int(len(vals) * 0.08))
    baseline = np.linspace(
        float(np.median(vals[:nb])),
        float(np.median(vals[-nb:])),
        len(vals),
        dtype=np.float32,
    )
    fixed = np.interp(
        np.linspace(0, 1, 256), np.linspace(0, 1, len(vals)), vals - baseline
    ).astype(np.float32)
    smooth = savgol_filter(fixed, 7, 2)
    scale = np.ptp(smooth)
    return all(
        (
            len(
                find_peaks(
                    sign * smooth,
                    height=0.15 * scale,
                    prominence=0.25 * scale,
                    distance=8,
                )[0]
            )
            == 1
            for sign in (1, -1)
        )
    )


def inventory(path):
    info = inspect_raw(path)
    channels = []
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for (name, c) in zip(info["channel_names"], info["channels"]):
            a = readwindow(mm, c["start"], c["end"], c["first"], c["first"] + 0.15)
            fs = 1 / float(np.median(np.diff(a[:, 0])))
            channels.append(
                dict(
                    channel=name,
                    byte_start=c["start"],
                    byte_end=c["end"],
                    start_s=c["first"],
                    end_s=c["last"],
                    estimated_fs_hz=fs,
                )
            )
    return dict(channels=channels)


def export_window(mm, meta, e):
    fs = meta["channels"][0]["estimated_fs_hz"]
    grid = np.linspace(e["start_s"], e["end_s"], 256)
    fixed = []
    for (ci, c) in enumerate(meta["channels"]):
        guards = e["guard_intervals_s"]
        a = readwindow(
            mm,
            c["byte_start"],
            c["byte_end"],
            guards[0][0] - 2 / fs,
            guards[1][1] + 2 / fs,
        )
        if (
            len(a) < 8
            or grid[0] < a[0, 0]
            or grid[-1] > a[-1, 0]
            or (np.max(np.diff(a[:, 0])) > 1.5 / fs)
        ):
            raise ValueError("channel_missing_samples")
        masks = [(a[:, 0] >= p) & (a[:, 0] <= q) for (p, q) in guards]
        if min((m.sum() for m in masks)) < 3:
            raise ValueError("channel_short_baseline")
        bt = np.array([np.median(a[m, 0]) for m in masks])
        bv = np.array([np.median(a[m, 1]) for m in masks])
        if c["channel"] not in OUTPUT_CHANNELS:
            continue
        fixed.append(np.interp(grid, a[:, 0], a[:, 1]) - np.interp(grid, bt, bv))
    return np.array(fixed, dtype=np.float32)


def old_channel_gaps(mm, meta, event, t):
    fs = meta["channels"][0]["estimated_fs_hz"]
    (lo, hi) = np.searchsorted(t, [event["start_s"], event["end_s"]])
    hi += 1
    target = t[lo:hi]
    for c in meta["channels"]:
        a = readwindow(
            mm, c["byte_start"], c["byte_end"], target[0] - 2 / fs, target[-1] + 3 / fs
        )
        if len(a) < 2:
            return True
        at = np.searchsorted(a[:, 0], [target[0], target[-1]])
        local = a[max(0, at[0] - 1) : min(len(a), at[1] + 2), 0]
        if (
            len(local) < 2
            or np.max(np.diff(local)) > 1.5 / fs
            or target[0] < a[0, 0]
            or (target[-1] > a[-1, 0])
        ):
            return True
    return False


def extract(path):
    meta = inventory(path)
    fs = meta["channels"][0]["estimated_fs_hz"]
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        a = fullchannel(mm, meta["channels"][0])
    (t, v) = (a[:, 0].copy(), a[:, 1].copy())
    del a
    events = detect_bipolar(t, v.astype(np.float32), fs)
    pairs = pair_bipolar(events)
    sm = savgol_filter(v, max(5, int(fs * 0.0003) | 1), 2)
    res = sm - blocks(sm, t, fs, 0.2, np.median)
    candidates = []
    for pair in pairs:
        ev = [events[pair[k]] for k in ("narrow_event", "wide_event")]
        regions = []
        valid = True
        for e in ev:
            (region, flags) = refine(e, t, sm, fs)
            if not legacy_single_bipolar(e, t, v) or flags:
                valid = False
            regions.append(region)
        if ev[0]["polarity"] != ev[1]["polarity"]:
            valid = False
        (lo, hi) = np.searchsorted(
            t, [ev[0]["end_s"] + 0.0005, ev[1]["start_s"] - 0.0005]
        )
        threshold = (
            max(
                6 * max((e["noise_500R_uV"] for e in ev)),
                0.12 * min((e["p2p_500R_uV"] for e in ev)),
            )
            * 1e-06
        )
        if hi - lo > 4 and any(
            (
                len(
                    find_peaks(
                        sign * res[lo:hi],
                        height=threshold,
                        prominence=threshold,
                        width=max(1, fs * 0.00012),
                    )[0]
                )
                for sign in (1, -1)
            )
        ):
            valid = False
        if valid:
            candidates.append((ev, regions))
    del v, sm, res
    waves = []
    times = []
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for (ev, regions) in candidates:
            if any((old_channel_gaps(mm, meta, e, t) for e in ev)):
                continue
            try:
                export_window(mm, meta, regions[0])
                wave = export_window(mm, meta, regions[1])
            except ValueError:
                continue
            waves.append(wave)
            times.append((regions[1]["start_s"], regions[1]["end_s"]))
    return (
        np.asarray(waves, dtype=np.float32).reshape(-1, 2, 256),
        np.asarray(times, dtype=float).reshape(-1, 2),
    )


def study_labels(path):
    name = path.stem.lower().replace("skvo3", "skov3")
    match = re.fullmatch(r"skov3_(?:(\d+)_ddp_(\d+)|ddp_(100)|(100))_([123])", name)
    if not match:
        raise ValueError(
            f"Unrecognized recording name: {path.name}. Supply --batch and, for a known composition, --fraction."
        )
    if match[1] and int(match[1]) + int(match[2]) != 100:
        raise ValueError(f"Invalid composition in {path.name}")
    return int(match[5]), int(match[2] or match[3] or 0) / 100


def main():
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--fraction", type=float)
    args = parser.parse_args()
    if args.fraction is not None and (
        args.batch is None or not 0 <= args.fraction <= 1
    ):
        parser.error("--fraction requires --batch and must lie between 0 and 1")
    if args.source.is_dir() and args.batch is not None:
        parser.error("Explicit sample labels require a single TXT file")
    paths = sorted(args.source.glob("*.txt")) if args.source.is_dir() else [args.source]
    if not paths:
        parser.error("No TXT recordings found")
    args.output.mkdir(parents=True, exist_ok=True)
    for path in paths:
        batch, fraction = (
            study_labels(path) if args.batch is None else (args.batch, args.fraction)
        )
        target = args.output / path.stem
        if target.exists():
            raise FileExistsError(f"Sample already exists: {target}")
        waves, times = extract(path)
        with TemporaryDirectory(dir=args.output) as temp:
            folder = Path(temp) / path.stem
            folder.mkdir()
            np.savez_compressed(
                folder / "recovery_waveforms256.npz",
                waveforms_V=waves,
                channel_names=np.array(OUTPUT_CHANNELS),
                start_s=times[:, 0],
                end_s=times[:, 1],
            )
            meta = dict(
                file=path.name, group=batch, ddp_fraction=fraction, events=len(waves)
            )
            (folder / "complete.json").write_text(json.dumps(meta), encoding="utf-8")
            folder.rename(target)
        print(f"{path.name}: {len(waves)} events", flush=True)


if __name__ == "__main__":
    main()
