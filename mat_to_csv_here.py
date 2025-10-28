#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Double-click friendly: put this file inside your "5. Battery Data Set" folder and run it.
It will:
  - Search THIS folder (and subfolders) for .mat files
  - Create CSVs next to this script in a "CSV_Out" folder (mirrors input subfolders)
Dependencies: numpy, pandas, scipy, h5py
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR
OUT_ROOT = SCRIPT_DIR / "CSV_Out"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

def load_mat_any(path):
    """Try scipy.io.loadmat first; if it fails (v7.3), fallback to h5py."""
    try:
        from scipy.io import loadmat
        return loadmat(path, squeeze_me=True, struct_as_record=False)
    except Exception:
        import h5py
        return h5py.File(path, "r")

def is_mat_struct(x):
    try:
        from scipy.io.matlab.mio5_params import mat_struct
        return isinstance(x, mat_struct)
    except Exception:
        return False

def struct_to_dict(ms):
    return {name: getattr(ms, name) for name in ms._fieldnames}

def to_1d(arr):
    if isinstance(arr, np.ndarray):
        return arr.reshape(-1)
    return np.array([arr])

def process_battery_file(mat_path: Path, out_root: Path):
    """Process one Bxxxx.mat file into CSVs. Returns output directory path."""
    mat_path = Path(mat_path)
    out_dir = out_root / mat_path.parent.relative_to(BASE_DIR)
    out_dir = out_dir / mat_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_mat_any(str(mat_path))

    # Determine top-level key (often matches filename like 'B0005')
    if hasattr(data, "keys"):
        keys = [k for k in data.keys() if not str(k).startswith("__")]
    else:
        raise RuntimeError(f"Unsupported data container for {mat_path}")

    top_key = None
    for k in keys:
        ks = k.decode() if isinstance(k, (bytes, bytearray)) else str(k)
        if ks.lower() == mat_path.stem.lower():
            top_key = k
            break
    if top_key is None:
        top_key = keys[0]

    top_obj = data[top_key]

    processed_rows = 0
    written_files = []

    # NASA ARC layout
    if is_mat_struct(top_obj) and hasattr(top_obj, "cycle"):
        cycles = top_obj.cycle
        if not isinstance(cycles, np.ndarray):
            cycles = np.array(cycles).reshape(-1)

        all_rows = []
        for i, cy in enumerate(cycles, start=1):
            if cy is None or not is_mat_struct(cy):
                continue

            ctype = getattr(cy, "type", None)
            amb = getattr(cy, "ambient_temperature", None)
            tvec = getattr(cy, "time", None)
            ds = getattr(cy, "data", None)

            cols = {}
            if is_mat_struct(ds):
                for fname in ds._fieldnames:
                    arr = getattr(ds, fname)
                    arr = to_1d(arr)
                    cols[fname] = arr

                maxlen = max(len(v) for v in cols.values()) if cols else 0
                for k, v in list(cols.items()):
                    v = v.reshape(-1)
                    if len(v) < maxlen:
                        v = np.pad(v, (0, maxlen - len(v)), constant_values=np.nan)
                    cols[k] = v

            df = pd.DataFrame(cols) if cols else pd.DataFrame({"row": []})
            df.insert(0, "cycle_index", i)
            df.insert(1, "cycle_type", ctype if ctype is not None else "")
            df.insert(2, "ambient_temperature_C", amb if amb is not None else np.nan)

            # MATLAB timestamp [Y M D h m s]
            try:
                tv = np.array(tvec).reshape(-1)
                if tv.size == 6:
                    y, m, d, h, mi, s = [int(x) for x in tv.tolist()]
                    df.insert(3, "timestamp_Y", y)
                    df.insert(4, "timestamp_M", m)
                    df.insert(5, "timestamp_D", d)
                    df.insert(6, "timestamp_h", h)
                    df.insert(7, "timestamp_m", mi)
                    df.insert(8, "timestamp_s", s)
                elif tv.size > 0:
                    df.insert(3, "time_vector", ",".join(map(str, tv[:10])))
            except Exception:
                pass

            ctype_str = str(ctype) if ctype is not None else "unknown"
            per_path = out_dir / f"{mat_path.stem}_cycle_{i:03d}_{ctype_str}.csv"
            df.to_csv(per_path, index=False)
            written_files.append(per_path)

            df["source_file"] = per_path.name
            all_rows.append(df)
            processed_rows += len(df)

        if all_rows:
            master = pd.concat(all_rows, ignore_index=True, sort=False)
            master_path = out_dir / f"{mat_path.stem}_all_cycles_combined.csv"
            master.to_csv(master_path, index=False)
            written_files.append(master_path)

    else:
        # Fallback: dump top-level arrays
        if isinstance(data, dict):
            for k in keys:
                if str(k).startswith("__"):
                    continue
                val = data[k]
                try:
                    arr = np.array(val)
                    df = pd.DataFrame(arr.reshape(arr.shape[0], -1))
                    out_file = out_dir / f"{mat_path.stem}_{k}.csv"
                    df.to_csv(out_file, index=False)
                    written_files.append(out_file)
                    processed_rows += len(df)
                except Exception:
                    pass

    return written_files, processed_rows

def main():
    print(f"\n🔎 Scanning for .mat files under: {BASE_DIR}")
    mat_files = list(BASE_DIR.rglob("*.mat"))
    if not mat_files:
        print("No .mat files found. Place this script inside the folder that contains your .mat files.")
        pause_and_exit(1)

    total_files = len(mat_files)
    print(f"Found {total_files} .mat file(s). Processing...\n")

    total_rows = 0
    total_written = 0
    for idx, p in enumerate(mat_files, start=1):
        rel = p.relative_to(BASE_DIR)
        print(f"[{idx}/{total_files}] Converting: {rel}")
        try:
            written, rows = process_battery_file(p, OUT_ROOT)
            total_rows += rows
            total_written += len(written)
            print(f"  ✓ Wrote {len(written)} file(s), {rows} rows")
        except Exception as e:
            print(f"  ✗ Failed: {rel} ({e})")

    print("\n✅ Done.")
    print(f"Output folder: {OUT_ROOT}")
    print(f"CSV files written: {total_written}")
    print(f"Total rows (combined across files): {total_rows}\n")
    pause_and_exit(0)

def pause_and_exit(code=0):
    # Pause so the console window doesn't close when double-clicked.
    try:
        if sys.stdin and sys.stdin.isatty():
            # running from terminal; do not pause
            sys.exit(code)
        else:
            # likely double-clicked
            input("Press Enter to close...")
            sys.exit(code)
    except Exception:
        sys.exit(code)

if __name__ == "__main__":
    main()
