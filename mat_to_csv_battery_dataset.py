#!/usr/bin/env python3
"""
Convert NASA Battery Aging .mat files (e.g., B0005.mat) into CSVs.

Usage:
    python mat_to_csv_battery_dataset.py "C:\Users\shash\OneDrive\Desktop\pj1\5. Battery Data Set"

What it does:
- Recursively finds all .mat files
- For each file (e.g., B0005.mat), flattens each cycle into a table
- Saves:
    <OUT>/<MATNAME>/<MATNAME>_cycle_###_<type>.csv
    <OUT>/<MATNAME>/<MATNAME>_all_cycles_combined.csv

Requires: numpy, pandas, scipy, h5py

Tested with the ARC FY08Q4 set where the top-level var equals the filename (B0005) and has "cycle".
"""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd

def load_mat_any(path):
    """
    Try scipy.io.loadmat first; if it fails because it's v7.3 HDF5, fallback to h5py.
    Returns a dict-like object.
    """
    try:
        from scipy.io import loadmat
        return loadmat(path, squeeze_me=True, struct_as_record=False)
    except Exception as e:
        # try h5py (v7.3)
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
    out_dir = out_root / mat_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_mat_any(str(mat_path))

    # Get top-level key that matches filename (e.g., "B0005")
    if hasattr(data, "keys"):
        keys = [k for k in data.keys() if not str(k).startswith("__")]
        # scipy returns dict, h5py returns h5 file w/ keys as bytes sometimes
    else:
        raise RuntimeError(f"Unsupported data container for {mat_path}")

    top_key = None
    for k in keys:
        ks = k.decode() if isinstance(k, (bytes, bytearray)) else str(k)
        if ks.lower() == mat_path.stem.lower():
            top_key = k
            break
    if top_key is None:
        # fallback: choose first non-meta key
        top_key = keys[0]

    top_obj = data[top_key]

    # Handle scipy mat_struct layout (ARC dataset typical)
    if is_mat_struct(top_obj) and hasattr(top_obj, "cycle"):
        cycles = top_obj.cycle
        if isinstance(cycles, np.ndarray):
            total = cycles.shape[0]
        else:
            cycles = np.array(cycles).reshape(-1)
            total = len(cycles)

        all_rows = []
        for i, cy in enumerate(cycles, start=1):
            # safety for empty entries
            if cy is None:
                continue
            if not is_mat_struct(cy):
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
            else:
                cols = {}

            df = pd.DataFrame(cols) if cols else pd.DataFrame({"row": []})
            df.insert(0, "cycle_index", i)
            df.insert(1, "cycle_type", ctype if ctype is not None else "")
            df.insert(2, "ambient_temperature_C", amb if amb is not None else np.nan)

            # time stamp vector (usually [Y M D h m s])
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

            df["source_file"] = per_path.name
            all_rows.append(df)

        if all_rows:
            master = pd.concat(all_rows, ignore_index=True, sort=False)
            master_path = out_dir / f"{mat_path.stem}_all_cycles_combined.csv"
            master.to_csv(master_path, index=False)

    else:
        # Generic fallback: try to dump arrays at top-level
        # This is rudimentary; adjust as needed for other .mat structures.
        from scipy.io import loadmat  # type: ignore
        if isinstance(data, dict):
            for k in keys:
                if k.startswith("__"): continue
                val = data[k]
                try:
                    arr = np.array(val)
                    df = pd.DataFrame(arr.reshape(arr.shape[0], -1))
                    df.to_csv(out_dir / f"{mat_path.stem}_{k}.csv", index=False)
                except Exception:
                    pass

    return out_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_dir", help="Root folder that contains the Battery Data Set (will be searched recursively)")
    ap.add_argument("-o", "--out", default="csv_out", help="Output root folder (will mirror input structure)")
    args = ap.parse_args()

    base_dir = Path(args.base_dir).expanduser()
    out_root = Path(args.out).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)

    mat_files = list(base_dir.rglob("*.mat"))
    if not mat_files:
        print(f"No .mat files found under: {base_dir}")
        return

    print(f"Found {len(mat_files)} .mat file(s). Processing...")
    for p in mat_files:
        rel = p.relative_to(base_dir)
        out_dir = out_root / rel.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            out_sub = process_battery_file(p, out_dir)
            print(f"✓ {p} -> {out_sub}")
        except Exception as e:
            print(f"✗ Failed: {p} ({e})")

    print("Done.")

if __name__ == "__main__":
    main()
