"""V4: terrain features from the 1 m DEM, aggregated to the 100 m grid (ADR 0004 deferred this).

The USGS 1 m tiles listed in `tnm_items.json` are Cloud-Optimized GeoTIFFs with overviews, so
each tile is read remotely at a coarser resolution (4 m by default) without downloading it.
At that resolution a fault scarp, a step a few metres high and tens of metres wide, still
shows as a band of steep slope with a convex crest and a concave toe.

Per tile, in the tile's own CRS:

- `slope`: slope in degrees after Gaussian smoothing over about one pixel.
- `curvature`: the Laplacian (1/m) after smoothing over two pixels: < 0 on crests, > 0 at toes.
- `relief`: elevation minus its Gaussian mean over about 50 m (local relief).
- the structure tensor products gx², gy², gx·gy, whose 100 m averages give the coherence and
  orientation of the slopes in each 100 m pixel (a fine-scale lineament detector).

Each layer is resampled onto the submission grid (average, max or min over the 4 m pixels in
each 100 m pixel), which also handles tiles in UTM zone 10 and the grid's 50 m offset. Tiles
are cached one file each, so an interrupted run resumes; overlapping tiles are averaged
(or max / min). `assemble` turns the cache into one GeoTIFF of named float32 bands, NaN where
no tile reaches.
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window

from gems.features import smooth
from gems.raster import Grid

STEEP_DEGREES = 15.0
RELIEF_SCALE_M = 50.0  # Gaussian sigma of the local-relief background
DEM_NODATA_BELOW = -10_000.0  # USGS tiles use -999999

# Per-tile layers: name -> how 4 m pixels are combined into a 100 m pixel.
TILE_LAYERS: dict[str, str] = {
    "valid": "average",  # share of the 100 m pixel with DEM data
    "elev": "average",
    "slope": "average",
    "slope_max": "max",
    "slope_sq": "average",
    "steep": "average",
    "curv_min": "min",
    "curv_max": "max",
    "curv_sq": "average",
    "relief_sq": "average",
    "jxx": "average",
    "jyy": "average",
    "jxy": "average",
}
# Bands of the assembled raster, in order.
BANDS = (
    "dem_valid",
    "dem_elev",
    "dem_slope",
    "dem_slope_max",
    "dem_slope_std",
    "dem_steep",
    "dem_curv_min",
    "dem_curv_max",
    "dem_curv_rms",
    "dem_relief_rms",
    "dem_coherence",
    "dem_orient_cos",
    "dem_orient_sin",
)
_RESAMPLING = {"average": Resampling.average, "max": Resampling.max, "min": Resampling.min}


def tile_layers(dem: np.ndarray, res: float) -> dict[str, np.ndarray]:
    """The per-pixel layers of one DEM tile (NaN = no data), at the tile's resolution `res` (m)."""
    valid = np.isfinite(dem)
    x = dem.astype(np.float64)
    s1 = smooth(x, 1.0)
    gy, gx = np.gradient(s1, res)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    s2 = smooth(x, 2.0)
    gyy = np.gradient(np.gradient(s2, res, axis=0), res, axis=0)
    gxx = np.gradient(np.gradient(s2, res, axis=1), res, axis=1)
    curv = gxx + gyy
    relief = x - smooth(x, RELIEF_SCALE_M / res)
    layers = {
        "valid": valid.astype(np.float64),
        "elev": x,
        "slope": slope,
        "slope_max": slope,
        "slope_sq": slope**2,
        "steep": (slope > STEEP_DEGREES).astype(np.float64),
        "curv_min": curv,
        "curv_max": curv,
        "curv_sq": curv**2,
        "relief_sq": relief**2,
        "jxx": gx * gx,
        "jyy": gy * gy,
        "jxy": gx * gy,
    }
    for name, layer in layers.items():
        if name != "valid":
            layer[~valid] = np.nan
    return {k: v.astype(np.float32) for k, v in layers.items()}


def process_tile(source: str, grid: Grid, resolution: float, cache: Path) -> Path | None:
    """Read one tile at `resolution` metres, compute its layers and resample them onto `grid`.

    Writes `cache/<tile>.npz` (the target-grid window and one array per layer) and returns its
    path, or None if the tile does not touch the grid. Skips tiles already cached.
    """
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f"{Path(source).stem}_{resolution:g}m.npz"
    if out.exists():
        return out
    path = "/vsicurl/" + source if source.startswith("http") else source
    env = rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2")
    with env, rasterio.open(path) as src:
        factor = max(1, round(resolution / src.res[0]))
        shape = (src.height // factor, src.width // factor)
        dem = src.read(1, out_shape=shape, resampling=Resampling.average, masked=True)
        transform = src.transform @ Affine.scale(src.width / shape[1], src.height / shape[0])
        crs, bounds = src.crs, src.bounds
    dem = dem.filled(np.nan).astype(np.float32)
    dem[dem < DEM_NODATA_BELOW] = np.nan

    window = _grid_window(grid, crs, bounds)
    if window is None or not np.isfinite(dem).any():
        np.savez_compressed(out, empty=True)
        return None
    layers = tile_layers(dem, res=abs(transform.a))
    dst_transform = rasterio.windows.transform(window, grid.transform)
    result = {"row": window.row_off, "col": window.col_off}
    for name, layer in layers.items():
        dst = np.full((window.height, window.width), np.nan, dtype=np.float32)
        reproject(
            layer,
            dst,
            src_transform=transform,
            src_crs=crs,
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs=grid.crs,
            dst_nodata=np.nan,
            resampling=_RESAMPLING[TILE_LAYERS[name]],
        )
        result[name] = dst
    np.savez_compressed(out, **result)
    return out


def _grid_window(grid: Grid, crs, bounds) -> Window | None:
    """The window of `grid` covering a tile's bounds (padded by a pixel), or None if disjoint."""
    left, bottom, right, top = transform_bounds(crs, grid.crs, *bounds)
    inv = ~grid.transform
    c0, r0 = inv @ (left, top)
    c1, r1 = inv @ (right, bottom)
    r0, c0 = max(0, int(np.floor(min(r0, r1))) - 1), max(0, int(np.floor(min(c0, c1))) - 1)
    r1, c1 = min(grid.height, int(np.ceil(max(r0, r1))) + 1), min(grid.width, int(np.ceil(max(c0, c1))) + 1)
    if r1 <= r0 or c1 <= c0:
        return None
    return Window(c0, r0, c1 - c0, r1 - r0)


def assemble(tiles: list[Path], grid: Grid) -> dict[str, np.ndarray]:
    """Combine cached tiles into full-grid bands (BANDS), averaging or max/min-ing overlaps."""
    shape = grid.shape
    sums = {k: np.zeros(shape) for k, how in TILE_LAYERS.items() if how == "average"}
    counts = {k: np.zeros(shape, dtype=np.int32) for k in sums}
    extremes = {k: np.full(shape, np.nan) for k, how in TILE_LAYERS.items() if how != "average"}
    for path in tiles:
        with np.load(path) as t:
            if "empty" in t:
                continue
            r, c = int(t["row"]), int(t["col"])
            for name, how in TILE_LAYERS.items():
                a = t[name].astype(np.float64)
                h, w = a.shape
                win = (slice(r, r + h), slice(c, c + w))
                if how == "average":
                    ok = np.isfinite(a)
                    sums[name][win][ok] += a[ok]
                    counts[name][win] += ok
                else:
                    op = np.fmax if how == "max" else np.fmin
                    extremes[name][win] = op(extremes[name][win], a)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = {k: np.where(counts[k] > 0, sums[k] / counts[k], np.nan) for k in sums}
        trace = m["jxx"] + m["jyy"]
        gap = np.sqrt((m["jxx"] - m["jyy"]) ** 2 + 4 * m["jxy"] ** 2)
        two_theta = np.arctan2(2 * m["jxy"], m["jxx"] - m["jyy"])
        bands = {
            "dem_valid": m["valid"],
            "dem_elev": m["elev"],
            "dem_slope": m["slope"],
            "dem_slope_max": extremes["slope_max"],
            "dem_slope_std": np.sqrt(np.clip(m["slope_sq"] - m["slope"] ** 2, 0, None)),
            "dem_steep": m["steep"],
            "dem_curv_min": extremes["curv_min"],
            "dem_curv_max": extremes["curv_max"],
            "dem_curv_rms": np.sqrt(m["curv_sq"]),
            "dem_relief_rms": np.sqrt(m["relief_sq"]),
            "dem_coherence": np.where(trace > 0, gap / trace, np.nan),
            "dem_orient_cos": np.cos(two_theta),
            "dem_orient_sin": np.sin(two_theta),
        }
    bands["dem_valid"] = np.where(np.isnan(m["elev"]), 0.0, bands["dem_valid"])  # 0 where no tile reaches
    return {k: v.astype(np.float32) for k, v in bands.items()}


def write_bands(path: Path, bands: dict[str, np.ndarray], grid: Grid) -> Path:
    """Write named float32 bands on `grid`, NaN as no data, with `band_name` tags."""
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "width": grid.width,
        "height": grid.height,
        "count": len(bands),
        "dtype": "float32",
        "crs": grid.crs,
        "transform": grid.transform,
        "nodata": np.nan,
        "compress": "deflate",
        "tiled": True,
    }
    with rasterio.open(path, "w", **profile) as dst:
        for i, (name, band) in enumerate(bands.items(), start=1):
            dst.write(band, i)
            dst.update_tags(i, band_name=name, data_category="terrain (1 m DEM)")
    return path


def build_dem_features(
    sources: list[str], grid: Grid, out: Path, *, resolution: float = 4.0, cache: Path, workers: int = 6
) -> Path:
    """Process every tile (in parallel, resuming from `cache`) and write the assembled raster."""
    cache.mkdir(parents=True, exist_ok=True)
    t0, done, failed, cached = time.perf_counter(), 0, [], []
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(process_tile, s, grid, resolution, cache): s for s in sources}
        for future in as_completed(futures):
            done += 1
            try:
                path = future.result()
                if path is not None:
                    cached.append(path)
            except Exception as e:  # noqa: BLE001 - report and continue; a rerun retries
                failed.append(futures[future])
                print(f"[gems] DEM tile failed: {futures[future]}: {type(e).__name__}: {e}", flush=True)
            if done % 25 == 0 or done == len(sources):
                rate = done / (time.perf_counter() - t0)
                print(f"[gems] DEM tiles {done}/{len(sources)} ({len(failed)} failed), "
                      f"{(len(sources) - done) / rate / 60:.0f} min left", flush=True)
    if failed:
        print(f"[gems] {len(failed)} tiles failed; rerun to retry them (cached tiles are skipped).", flush=True)
    if not cached:
        raise RuntimeError(f"No DEM tile reached the grid ({len(failed)} of {len(sources)} failed)")
    bands = assemble(sorted(cached), grid)
    write_bands(out, bands, grid)
    covered = np.isfinite(bands["dem_elev"]).mean()
    print(f"[gems] Wrote {out}: {len(bands)} bands, DEM data in {covered:.0%} of the grid", flush=True)
    return out


def read_sources(items: Path) -> list[str]:
    """The tile URLs (or paths) in a TNM item listing: a JSON array of strings."""
    return [str(s) for s in json.loads(Path(items).read_text(encoding="utf-8"))]
