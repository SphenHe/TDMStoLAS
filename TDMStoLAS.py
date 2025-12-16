#!/usr/bin/env python3
"""
tdms_to_las_das.py
Convert DAS-style TDMS files -> LAS (one LAS per TDMS).
For each channel (spatial sample) compute band-limited RMS and write as a curve vs depth.

Usage:
    python TDMStoLAS.py --input_folder ./tdms --output_folder ./las --window_size ./inp.csv
"""
import os
import argparse
import math
from nptdms import TdmsFile
import numpy as np
from scipy.signal import butter, sosfilt
import lasio
import pandas as pd
from tqdm import tqdm
from lasio.las_items import HeaderItem, CurveItem
import re
import scipy.integrate

def pick_prop(props, candidates, default=None):
    """Pick first existing property key from candidates (case-insensitive)"""
    if not props:
        return default
    lower = {k.lower(): k for k in props.keys()}
    for c in candidates:
        key = c.lower()
        if key in lower:
            return props[lower[key]]
    return default

def get_sampling_rate(tdms):
    # try common keys
    props = tdms.properties
    # pick either precise or SamplingFrequency[Hz]
    val = pick_prop(props, ["SamplingFrequency[Hz]", "SamplingFrequency[Hz]:", "Sampling Frequency (Hz)", "Fs", "SamplingRate", "Sampling Rate"])
    if val is not None:
        try:
            return float(val)
        except:
            pass
    # fallback: try group properties
    try:
        grp = tdms["Measurement"]
        gval = pick_prop(grp.properties, ["DAFS.HZ", "DAFS.Hz", "DAFS", "SamplingFrequency[Hz]", "Sampling Frequency (Hz)", "SamplingRate"])
        if gval is not None:
            return float(gval)
    except Exception:
        pass
    # final fallback: default 5000
    return 5000.0

def get_depth_info(tdms):
    # try file-level first
    props = tdms.properties
    start = pick_prop(props, ["Start Distance (m)", "StartDistance", "Start Distance", "StartDepth", "Start Depth", "Zero Offset", "ZeroOffset", "Zero Offset (m)"])
    stop = pick_prop(props, ["Stop Distance (m)", "StopDistance", "Stop Distance", "StopDepth", "Stop Depth"])
    spacing = pick_prop(props, ["Fibre Length Multiplier", "SpatialResolution", "DSPS.M", "DSPS.M", "ChannelSpacing", "Channel Spacing", "DSPD.M", "DSPS.M", "STEP.M"])
    # attempt to parse
    try:
        start = float(start) if start is not None else None
    except:
        start = None
    try:
        stop = float(stop) if stop is not None else None
    except:
        stop = None
    try:
        spacing = float(spacing) if spacing is not None else None
    except:
        spacing = None
    # print(start, stop, spacing)
    # if group has better info
    try:
        grp = tdms["Measurement"]
        if start is None:
            start = pick_prop(grp.properties, ["Start Distance (m)", "StartDistance", "DAZR.M", "DAZO.M", "StartPosition[m]", "Zero Offset (m)", "ZeroOffset"])
            try:
                start = float(start) if start is not None else None
            except:
                start = None
        if stop is None:
            stop = pick_prop(grp.properties, ["Stop Distance (m)", "StopDistance", "DSPD.M", "DSPD.M"])
            try:
                stop = float(stop) if stop is not None else None
            except:
                stop = None
        if spacing is None:
            spacing = pick_prop(grp.properties, ["SpatialResolution[m]", "DSPS.M", "DSPS.M", "DSPSpacing", "ChannelSpacing", "DSPS.M", "GaugeSpacing", "Step"])
            try:
                spacing = float(spacing) if spacing is not None else None
            except:
                spacing = None
    except Exception:
        pass

    return start, stop, spacing

def bandpass_rms(sig, fs, low, high, order=4, normalize=False):
    nyq = fs / 2
    low_ = low / nyq
    high_ = high / nyq
    if low <= 0 and high >= fs/2:
        # no filtering
        filtered = sig
    elif low <= 0:
        # lowpass
        sos = butter(order, high_, btype="low", output="sos")
        filtered = sosfilt(sos, sig)
    elif high >= fs/2:
        sos = butter(order, low_, btype="high", output="sos")
        filtered = sosfilt(sos, sig)
    else:
        sos = butter(order, [low_, high_], btype="band", output="sos")
        filtered = sosfilt(sos, sig)
    # RMS
    rms = math.sqrt(np.mean(np.asarray(filtered, dtype=float)**2))
    if normalize:
        rms /= math.sqrt(15)

    return rms

def integrate(sig):
    integrated = scipy.integrate.cumulative_trapezoid(sig, dx=0.0014)
    return integrated[-1] if len(integrated) > 0 else 0.0

def process_tdms_file(tdms_path, out_folder, window_size, verbose=True):
    tdms = TdmsFile.read(tdms_path)
    basename = os.path.splitext(os.path.basename(tdms_path))[0]
    fs = get_sampling_rate(tdms)
    start, stop, spacing = get_depth_info(tdms)
    group = tdms["Measurement"]
    channels = group.channels()
    nchan = len(channels)

    spacing = (stop - start) / (nchan - 1)

    depths = np.array([start + i * spacing for i in range(nchan)], dtype=float)
    first_len = len(channels[0].data)

    if verbose:
        print(f"Processing {tdms_path} -> {basename}.las")
        print(f"  channels = {nchan}, samples_per_channel = {first_len}, fs = {fs}, spacing = {spacing}, start = {start}")

    # 从CSV读取多个(low,high)
    window_sizes = []
    with open(window_size, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) == 2:
                try:
                    low = float(parts[0])
                    high = float(parts[1])
                    window_sizes.append((low, high))
                except:
                    continue
    if verbose:
        print(f"Loaded {len(window_sizes)} bandpass windows: {window_sizes}")

    # 分段数（例如15）
    num_segments = 15
    # 每个(low, high) 对应 RMS
    rms_results = { (low, high): np.zeros((num_segments, nchan), dtype=float)
                    for (low, high) in window_sizes }
    
    # sstr_results = { (low, high): np.zeros((num_segments, nchan), dtype=float)
    #                  for (low, high) in window_sizes }
    # sstr计算指定为low=0, high=1，其余的不管了
    sstr_results = { (0, 1): np.zeros((num_segments, nchan), dtype=float) }
    # 遍历每个通道
    for i, ch in enumerate(tqdm(channels, desc="channels")):
        sig = ch.data.astype(float)
        if len(sig) != first_len:
            if len(sig) > first_len:
                sig = sig[:first_len]
            else:
                sig = np.pad(sig, (0, first_len - len(sig)), constant_values=0.0)

        segment_length = len(sig) // num_segments
        for j in range(num_segments):
            start_idx = j * segment_length
            end_idx = len(sig) if j == num_segments - 1 else (j + 1) * segment_length
            seg = sig[start_idx:end_idx]
            if len(seg) == 0:
                continue

            # 对每个(low,high)频段计算RMS
            for (low, high) in window_sizes:
                nyq = fs / 2
                low_ = low / nyq
                high_ = high / nyq
                # 带通滤波
                if low <= 0 and high >= fs/2:
                    filtered = seg
                elif low <= 0:
                    sos = butter(4, high_, btype="low", output="sos")
                    filtered = sosfilt(sos, seg)
                elif high >= fs/2:
                    sos = butter(4, low_, btype="high", output="sos")
                    filtered = sosfilt(sos, seg)
                else:
                    sos = butter(4, [low_, high_], btype="band", output="sos")
                    filtered = sosfilt(sos, seg)

                # RMS
                rms = math.sqrt(np.mean(np.asarray(filtered, dtype=float) ** 2))
                rms_results[(low, high)][j][i] = rms

            # 计算slow strain rate，只计算(0,1)Hz
            for k in range (1):
                low = 0
                high = 1
                nyq = fs / 2
                low_ = low / nyq
                high_ = high / nyq
                # 带通滤波
                if low <= 0 and high >= fs/2:
                    filtered = seg
                elif low <= 0:
                    sos = butter(4, high_, btype="low", output="sos")
                    filtered = sosfilt(sos, seg)
                elif high >= fs/2:
                    sos = butter(4, low_, btype="high", output="sos")
                    filtered = sosfilt(sos, seg)
                else:
                    sos = butter(4, [low_, high_], btype="band", output="sos")
                    filtered = sosfilt(sos, seg)

                # 积分（slow strain rate）
                sstr_val = integrate(filtered)
                sstr_results[(low, high)][j][i] = sstr_val

    # 写入LAS
    company = pick_prop(tdms.properties, ["Company", "COMPANY", "COMPANY NAME", "COMP"], default="Company").replace(" ", "")
    time_str = re.search(r"_(\d{8}_\d{6})\.", tdms_path)
    if time_str:
        timestamp_base = pd.to_datetime(time_str.group(1), format="%Y%m%d_%H%M%S")
    else:
        timestamp_base = pd.Timestamp.now()

    os.makedirs(out_folder, exist_ok=True)

    for j in range(num_segments):
        las = lasio.LASFile()
        las.well["STRT"] = (float(depths[0]), "START DEPTH")
        las.well["STOP"] = (float(depths[-1]), "STOP DEPTH")
        las.well["STEP"] = (float(spacing), "STEP")
        las.well["NULL"] = (-9999.0, "NULL VALUE")
        las.well["COMP"] = ("", "COMPANY")
        las.well["WELL"] = (basename, "WELL")
        las.well["SRVC"] = ("Silixa Ltd", "SERVICE COMPANY")
        las.well["DATE"] = (pd.Timestamp.now().strftime("%Y%m%d"), "LOG DATE")

        las.params.append(HeaderItem("DASF", "", 1.0, "DAS Stretch Factor"))
        las.params.append(HeaderItem("DAZR", "M", float(start), "DAS Zero Reference"))
        las.params.append(HeaderItem("DAFS", "HZ", float(fs), "DAS Sampling Frequency"))
        las.params.append(HeaderItem("DSPS", "M", float(spacing), "DAS Spatial Sampling"))
        gauge_length = pick_prop(tdms.properties,
                                 ["GaugeLength", "GaugeLength[m]", "GaugeLength (m)"],
                                 default=10.0)
        las.params.append(HeaderItem("DAGL", "M", float(gauge_length), "DAS Gauge Length"))

        # 深度曲线
        depth_curve = CurveItem("DEPT", unit="M", descr="Depth")
        depth_curve.data = depths
        las.curves.append(depth_curve)

        # 对每个(low,high)添加RMS与SSTR两条曲线
        for (low, high) in window_sizes:
            # RMS
            rms_curve_name = f"DAS_{int(low)}_{int(high)}Hz_RMS"
            rms_curve = CurveItem(rms_curve_name, unit="", descr=f"Bandpass RMS {low}-{high}Hz")
            rms_curve.data = rms_results[(low, high)][j]
            las.curves.append(rms_curve)

        for k in range (1):
            low = 0
            high = 1
            # SSTR
            sstr_curve_name = f"DAS_{int(low)}_{int(high)}Hz_SSTR"
            sstr_curve = CurveItem(sstr_curve_name, unit="NM/M/S", descr=f"Slow Strain Rate {low}-{high}Hz")
            sstr_curve.data = sstr_results[(low, high)][j]
            las.curves.append(sstr_curve)

        # 输出文件名
        timestamp = (timestamp_base - pd.Timedelta(seconds=j)).strftime("%y%m%d%H%M%S")
        out_path = os.path.join(out_folder, f"{company}_RMS_{timestamp}.las")
        las.write(out_path, version=2.0)
        if verbose:
            print(f"Saved LAS -> {out_path}")

def main():
    parser = argparse.ArgumentParser(description="Convert DAS TDMS -> LAS by computing band RMS per channel.")
    parser.add_argument("--input_folder", "-i", required=True, help="Folder with .tdms files")
    parser.add_argument("--output_folder", "-o", required=True, help="Folder to save .las files")
    parser.add_argument("--window_size", type=str, default="inp.csv", help="Window size for RMS calculation (default 15s)")
    args = parser.parse_args()

    tdms_files = [os.path.join(args.input_folder, f) for f in os.listdir(args.input_folder) if f.lower().endswith(".tdms")]

    if not tdms_files:
        print("No TDMS files found in", args.input_folder)
        return

    for f in tdms_files:
        process_tdms_file(f, args.output_folder, args.window_size, args.window_size)

if __name__ == "__main__":
    main()
