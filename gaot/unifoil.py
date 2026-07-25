"""Selectively fetch extra UniFoil cases from HuggingFace without downloading 1.69 TB.

The challenge subset uses 2000 of UniFoil's ~34,800 airfoils, and the measured
generalisation gap (0.0077 mean rel L2 on seen geometries against 0.0212 on unseen) says
shape coverage is what limits the score.  The full release is 1.69 TB in 62-93 GB zip
archives, which neither fits the disk nor needs to be downloaded.

Three properties of the hosting make a surgical fetch possible, all verified:

* HuggingFace serves these files with ``Accept-Ranges: bytes`` and answers range requests
  with HTTP 206, at ~23 MB/s.
* The archives are ZIP64 with a compact central directory: 33,992 members of a 92.5 GB
  archive are indexed by ~4.8 MB / 5 requests, so :class:`HttpZip` can list an archive
  without fetching it.
* Members are deflate-compressed - 2.76 MB on the wire for a 7.93 MB CGNS file - so one
  case costs ~2.8 MB, not 7.9 MB.

And the ``*_data_*.zip`` archives hold one tiny ``*_analysis.csv`` per case carrying its
Mach, AoA and Reynolds, so the transonic cases can be identified *before* fetching any
flow field.

Only the four target fields survive extraction, so ~2.8 MB downloaded becomes ~0.2 MB
cached and the CGNS is never written to disk.

Usage::

    python -m gaot.unifoil index                      # ~6 GB, builds the case index
    python -m gaot.unifoil plan  --min-mach 0.75      # report what is available
    python -m gaot.unifoil fetch --geometries 4000 --cases-per-geometry 2
"""

from __future__ import annotations

import concurrent.futures as futures
import io
import json
import os
import pickle
import re
import tempfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

REPO = "https://huggingface.co/datasets/rkanchi/UniFoil/resolve/main"

#: CGNS archives, and the metadata archive whose cases they hold
CGNS_ARCHIVES = {
    "FT": [
        *(f"ft_turb_cutout_1/turb_cgns_files_1{s}.zip" for s in "abcd"),
        *(f"ft_turb_cutout_2/turb_cgns_files_2{s}.zip" for s in "abcde"),
        *(f"ft_turb_cutout_3/ turb_cgns_files_3{s}.zip" for s in "abcde"),
        *(f"ft_turb_cutout_4/ turb_cgns_files_4{s}.zip" for s in "abcde"),
    ],
    "NLF": [f"nlf_turb_cutout/nlf_turb_cgns_files_{s}.zip" for s in "abc"],
}
DATA_ARCHIVES = {
    "FT": [f"ft_turb_cutout_{i}/turb_data_{i}.zip" for i in (1, 2, 3, 4)],
    "NLF": ["nlf_turb_cutout/nlf_turb_data.zip"],
}

TARGETS = ("Mach", "CoefPressure", "Pressure", "Temperature")
N_RADIAL = 84
_CASE_RE = re.compile(r"airfoil_(\d+)_G2_A_L0_case_(\d+)")


def _url(path: str) -> str:
    from urllib.parse import quote

    return f"{REPO}/{quote(path)}"


# ---------------------------------------------------------------------------------
# range-backed zip access
# ---------------------------------------------------------------------------------
class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests.

    ``readinto`` rather than ``read`` is the method that matters: wrapping this in a
    ``BufferedReader`` (which is what makes the central-directory scan cheap) dispatches
    to ``readinto``, and overriding only ``read`` silently leaves the default in place.
    """

    def __init__(self, url: str, retries: int = 4):
        self.url, self.retries, self.pos = url, retries, 0
        self.requests = 0
        self.bytes_read = 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, buf):
        n = len(buf)
        if n == 0 or self.pos >= self.size:
            return 0
        hi = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{hi}"})
        last = None
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    data = r.read()
                break
            except Exception as e:  # transient CDN hiccups are common at this volume
                last, data = e, None
                time.sleep(1.5 * (attempt + 1))
        if data is None:
            raise OSError(f"range read failed for {self.url}: {last}")
        buf[: len(data)] = data
        self.pos += len(data)
        self.requests += 1
        self.bytes_read += len(data)
        return len(data)


def open_zip(path: str, buffer_size: int = 1 << 22) -> zipfile.ZipFile:
    """Open a remote archive for member listing and extraction, fetching nothing eagerly."""
    return zipfile.ZipFile(io.BufferedReader(HttpFile(_url(path)), buffer_size=buffer_size))


def member_directory(path: str, cache_dir: Path) -> dict[tuple[int, int], str]:
    """``(airfoil_id, case) -> member name`` for one archive, cached on disk.

    Listing costs a few MB, but re-listing 22 archives on every restart would not be free,
    and the fetch is meant to be interruptible.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / (path.replace("/", "__").replace(" ", "") + ".dir.pkl")
    if cache.exists():
        with cache.open("rb") as f:
            return pickle.load(f)
    out: dict[tuple[int, int], str] = {}
    with open_zip(path) as z:
        for name in z.namelist():
            if not name.endswith(".cgns"):
                continue
            m = _CASE_RE.search(name)
            if m:
                out[(int(m.group(1)), int(m.group(2)))] = name
    with cache.open("wb") as f:
        pickle.dump(out, f)
    return out


# ---------------------------------------------------------------------------------
# stage 1: the case index
# ---------------------------------------------------------------------------------
def build_index(cache_dir: str | Path = "unifoil_cache", verbose: bool = True) -> Path:
    """Parse every ``*_analysis.csv`` into one index of (regime, airfoil, case, M, AoA, Re).

    The metadata archives are ~6 GB total and hold the CSVs interleaved with much larger
    convergence pickles, so they are streamed through rather than range-picked - reading
    131k tiny members individually would cost 131k requests.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / "index.npz"
    if out.exists():
        if verbose:
            print(f"{out} exists; delete it to rebuild")
        return out

    rows = []
    for regime, archives in DATA_ARCHIVES.items():
        for arch in archives:
            t0 = time.time()
            with open_zip(arch) as z:
                names = [n for n in z.namelist() if n.endswith("analysis.csv")]
                if verbose:
                    print(f"[{arch}] {len(names)} cases, parsing...", flush=True)
                for i, name in enumerate(names):
                    m = _CASE_RE.search(name)
                    if not m:
                        continue
                    try:
                        txt = z.read(name).decode("utf-8", "replace")
                    except Exception:
                        continue
                    vals = {}
                    for line in txt.splitlines():
                        parts = line.split(",")
                        if len(parts) >= 2 and parts[0] in ("Mach", "AoA", "Reynolds"):
                            try:
                                vals[parts[0]] = float(parts[1])
                            except ValueError:
                                pass
                    if len(vals) == 3:
                        rows.append((regime, int(m.group(1)), int(m.group(2)),
                                     vals["Mach"], vals["AoA"], vals["Reynolds"]))
                    if verbose and (i + 1) % 20000 == 0:
                        print(f"   {i + 1}/{len(names)}  ({time.time() - t0:.0f}s)", flush=True)
            if verbose:
                print(f"[{arch}] done in {time.time() - t0:.0f}s, {len(rows)} cases so far",
                      flush=True)

    np.savez_compressed(
        out,
        regime=np.array([r[0] for r in rows]),
        airfoil_id=np.array([r[1] for r in rows], np.int32),
        case=np.array([r[2] for r in rows], np.int32),
        mach=np.array([r[3] for r in rows], np.float32),
        aoa=np.array([r[4] for r in rows], np.float32),
        reynolds=np.array([r[5] for r in rows], np.float32),
    )
    if verbose:
        print(f"wrote {out}: {len(rows)} cases")
    return out


def load_index(cache_dir: str | Path = "unifoil_cache") -> dict[str, np.ndarray]:
    with np.load(Path(cache_dir) / "index.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def excluded_airfoils(data_root: str | Path = "airfoil_challenge_dataset") -> set[tuple[str, int]]:
    """Airfoils already in the challenge subset - no point paying for them twice."""
    from dataset_helpers.core import read_manifest

    return {(r["regime"], int(r["airfoil_id"])) for r in read_manifest(data_root)}


def select_cases(index, min_mach=0.75, geometries=4000, cases_per_geometry=2,
                 exclude=frozenset(), seed=0):
    """Pick transonic cases, maximising *distinct geometries* per byte downloaded.

    Shape coverage is the binding constraint, not conditions per shape, so the budget goes
    to breadth: many geometries with few cases each rather than the reverse.  Regimes are
    balanced because the test set contains both.
    """
    rng = np.random.default_rng(seed)
    keep = index["mach"] >= min_mach
    chosen = []
    for regime in ("FT", "NLF"):
        sel = np.flatnonzero(keep & (index["regime"] == regime))
        by_geom: dict[int, list[int]] = {}
        for i in sel:
            aid = int(index["airfoil_id"][i])
            if (regime, aid) in exclude:
                continue
            by_geom.setdefault(aid, []).append(int(i))
        geoms = np.array(sorted(by_geom))
        rng.shuffle(geoms)
        for aid in geoms[: geometries // 2]:
            idx = by_geom[aid]
            rng.shuffle(idx)
            chosen.extend(idx[:cases_per_geometry])
    return np.array(sorted(chosen), dtype=np.int64)


# ---------------------------------------------------------------------------------
# stage 2: fetch + extract
# ---------------------------------------------------------------------------------
def _extract_fields(raw: bytes, tmpdir: str):
    """CGNS bytes -> (coords, fields).  VTK needs a real path, so this round-trips a file."""
    import pyvista as pv

    from dataset_helpers.core import first_dataset

    fd, path = tempfile.mkstemp(suffix=".cgns", dir=tmpdir)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        grid = first_dataset(pv.read(path))
        fields = np.stack([np.asarray(grid.cell_data[k]) for k in TARGETS], axis=1)
        return grid.cell_centers().points[:, :2].astype(np.float32), fields.astype(np.float16)
    finally:
        os.unlink(path)


def fetch_cases(selection, index, cache_dir="unifoil_cache", out_dir="cache_extra",
                workers=8, verbose=True, progress_every=200):
    """Download the selected members and write the same cache layout as ``gaot.preprocess``.

    Downloads run in a thread pool (the work is network-bound); parsing stays on the main
    thread because VTK's reader is not worth trusting across threads.  Resumable: a state
    file records finished cases, so an interrupted run picks up where it stopped.
    """
    from gaot.bodyfit import bodyfit, surface_descriptor

    cache_dir, out_dir = Path(cache_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "fetch_state.json"
    done = set()
    if state_path.exists():
        done = {tuple(x) for x in json.loads(state_path.read_text())["done"]}

    # which archive holds each member
    if verbose:
        print("listing archive directories (cached after the first run)...", flush=True)
    directories = {
        regime: [(a, member_directory(a, cache_dir)) for a in archives]
        for regime, archives in CGNS_ARCHIVES.items()
    }

    wanted = []
    for i in selection:
        regime = str(index["regime"][i])
        key = (int(index["airfoil_id"][i]), int(index["case"][i]))
        if (regime, *key) in done:
            continue
        for arch, table in directories[regime]:
            if key in table:
                wanted.append((regime, key, arch, table[key]))
                break
    if verbose:
        print(f"{len(wanted)} cases to fetch ({len(done)} already done)", flush=True)
    if not wanted:
        return out_dir

    zips: dict[str, zipfile.ZipFile] = {}
    lock = threading.Lock()

    def get(job):
        regime, key, arch, member = job
        with lock:
            if arch not in zips:
                zips[arch] = open_zip(arch)
            z = zips[arch]
        # ZipFile.open on a shared handle is not thread-safe; serialise the seek+read and
        # let the pool's parallelism come from the many concurrent range requests instead
        with lock:
            return job, z.read(member)

    records: list[dict] = []
    geometry: dict[tuple[str, int], dict] = {}
    t0 = time.time()
    nbytes = 0
    with tempfile.TemporaryDirectory() as tmpdir:
        with futures.ThreadPoolExecutor(workers) as pool:
            for n, (job, raw) in enumerate(pool.map(get, wanted), 1):
                regime, key, arch, member = job
                nbytes += len(raw)
                try:
                    coords, fields = _extract_fields(raw, tmpdir)
                except Exception as e:
                    if verbose:
                        print(f"   skip {member}: {type(e).__name__}: {e}", flush=True)
                    continue
                if len(fields) % N_RADIAL:
                    continue  # unexpected topology; bodyfit's fast path would not validate
                gkey = (regime, key[0])
                if gkey not in geometry:
                    bf = bodyfit(coords.astype(np.float64))
                    geometry[gkey] = {
                        "coords": coords,
                        "bodyfit": np.stack(
                            [bf["eta"], bf["s"], bf["s_arc"], np.log1p(bf["curvature"])], 1
                        ).astype(np.float16),
                        "surfdesc": surface_descriptor(bf["surface"], 256).astype(np.float32),
                    }
                idx = np.flatnonzero(
                    (index["airfoil_id"] == key[0]) & (index["case"] == key[1])
                    & (index["regime"] == regime)
                )[0]
                records.append({
                    "regime": regime, "airfoil_id": key[0], "case": key[1],
                    "mach": float(index["mach"][idx]), "aoa": float(index["aoa"][idx]),
                    "reynolds": float(index["reynolds"][idx]), "fields": fields,
                })
                done.add((regime, *key))
                if verbose and n % progress_every == 0:
                    dt = time.time() - t0
                    print(f"   {n}/{len(wanted)}  {nbytes / 1e9:.1f} GB  "
                          f"{nbytes / dt / 1e6:.1f} MB/s  {n / dt:.1f} case/s  "
                          f"eta {(len(wanted) - n) / (n / dt) / 60:.0f} min", flush=True)

    for z in zips.values():
        z.close()
    _write_cache(out_dir, records, geometry, verbose)
    state_path.write_text(json.dumps({"done": sorted(done)}))
    if verbose:
        print(f"downloaded {nbytes / 1e9:.1f} GB in {(time.time() - t0) / 60:.1f} min", flush=True)
    return out_dir


def _write_cache(out_dir: Path, records, geometry, verbose=True) -> None:
    """Write the layout ``gaot.data.AirfoilData`` already understands, one set per regime."""
    if not records:
        return
    index_arrays: dict[str, np.ndarray] = {}
    for regime in ("FT", "NLF"):
        recs = [r for r in records if r["regime"] == regime]
        if not recs:
            continue
        # The wider release is not guaranteed to use the challenge subset's mesh
        # resolution, and the cache is a dense array, so keep only the dominant topology
        # and say how much was dropped rather than crashing in np.stack.
        counts: dict[int, int] = {}
        for r in recs:
            counts[len(r["fields"])] = counts.get(len(r["fields"]), 0) + 1
        n_cell = max(counts, key=counts.get)
        if len(counts) > 1:
            dropped = sum(v for k, v in counts.items() if k != n_cell)
            print(f"[{regime}] {dropped}/{len(recs)} cases dropped for off-topology meshes "
                  f"(kept {n_cell} cells; saw {sorted(counts)})", flush=True)
            recs = [r for r in recs if len(r["fields"]) == n_cell]
        gkeys = sorted({(regime, r["airfoil_id"]) for r in recs
                        if (regime, r["airfoil_id"]) in geometry})
        recs = [r for r in recs if (regime, r["airfoil_id"]) in set(gkeys)]
        if not recs:
            continue
        slot = {k: i for i, k in enumerate(gkeys)}

        fields = np.stack([r["fields"] for r in recs])
        coords = np.stack([geometry[k]["coords"] for k in gkeys])
        bfeat = np.stack([geometry[k]["bodyfit"] for k in gkeys])
        sdesc = np.stack([geometry[k]["surfdesc"] for k in gkeys])
        for name, arr in (("fields", fields), ("coords", coords),
                          ("bodyfit", bfeat), ("surfdesc", sdesc)):
            np.save(out_dir / f"{name}_{regime}.npy", arr)

        index_arrays[f"case_geom_{regime}"] = np.array(
            [slot[(regime, r["airfoil_id"])] for r in recs], np.int32)
        index_arrays[f"case_cond_{regime}"] = np.array(
            [[r["mach"], r["aoa"], r["reynolds"]] for r in recs], np.float64)
        index_arrays[f"case_id_{regime}"] = np.array([r["case"] for r in recs], np.int32)
        index_arrays[f"geom_aid_{regime}"] = np.array([k[1] for k in gkeys], np.int32)
        # no modal codes are published for these airfoils; the model is trained with the
        # code dropped at random precisely so it never depends on them
        index_arrays[f"geom_code_{regime}"] = np.zeros((len(gkeys), 30), np.float32)
        index_arrays[f"geom_has_code_{regime}"] = np.zeros(len(gkeys), bool)
        index_arrays[f"fast_path_{regime}"] = np.ones(len(gkeys), bool)
        if verbose:
            print(f"[{regime}] wrote {len(recs)} cases / {len(gkeys)} geometries, "
                  f"{n_cell} cells", flush=True)
    np.savez(out_dir / "index.npz", **index_arrays)


# ---------------------------------------------------------------------------------
def _cli() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    for name in ("plan", "fetch"):
        p = sub.add_parser(name)
        p.add_argument("--min-mach", type=float, default=0.75)
        p.add_argument("--geometries", type=int, default=4000)
        p.add_argument("--cases-per-geometry", type=int, default=2)
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--out-dir", default="cache_extra")
    args = ap.parse_args()

    if args.cmd == "index":
        build_index()
        return

    index = load_index()
    exclude = excluded_airfoils()
    keep = index["mach"] >= args.min_mach
    print(f"index: {len(index['mach'])} cases total")
    for regime in ("FT", "NLF"):
        m = keep & (index["regime"] == regime)
        geoms = set(zip([regime] * int(m.sum()), index["airfoil_id"][m].tolist()))
        print(f"  {regime}: {int(m.sum())} cases at Mach>={args.min_mach} "
              f"on {len(geoms)} geometries ({len(geoms & exclude)} already in the subset)")

    sel = select_cases(index, args.min_mach, args.geometries,
                       args.cases_per_geometry, exclude)
    print(f"\nselection: {len(sel)} cases, ~{len(sel) * 2.8 / 1000:.1f} GB to download, "
          f"~{len(sel) * 0.2 / 1000:.1f} GB cached")
    if args.cmd == "fetch":
        fetch_cases(sel, index, out_dir=args.out_dir, workers=args.workers)


if __name__ == "__main__":
    _cli()
