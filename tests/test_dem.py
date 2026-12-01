import json
import tomllib

import numpy as np
import pytest
import rasterio
from conftest import ORIGIN_X, ORIGIN_Y, PIXEL
from rasterio.transform import from_origin

from gems.dem import (
    BANDS,
    assemble,
    build_dem_features,
    process_tile,
    read_sources,
    tile_layers,
    write_bands,
)
from gems.raster import read_feature_bands, read_grid
from gems.runner import run_experiment

TILE_M = 2000  # a 2 km x 2 km tile of 1 m pixels
TILE_X, TILE_Y = ORIGIN_X + 1000.0, ORIGIN_Y - 1000.0  # its top-left corner, 10 x 10 grid pixels in
SCARP_X = 1050  # metres from the tile's left edge: the middle of a 100 m grid column


def _write_tile(path, dem: np.ndarray, nodata: float = -999999.0):
    with rasterio.open(
        path, "w", driver="GTiff", width=dem.shape[1], height=dem.shape[0], count=1, dtype="float32",
        crs="EPSG:26911", transform=from_origin(TILE_X, TILE_Y, 1.0, 1.0), nodata=nodata,
    ) as dst:
        dst.write(dem.astype(np.float32), 1)
    return path


def _scarp_tile() -> np.ndarray:
    """Gently tilted ground with a 5 m north-south fault scarp, about 20 m wide, at SCARP_X."""
    x = np.arange(TILE_M)[None, :] * np.ones((TILE_M, 1))
    return 1500.0 + 0.01 * x + 5.0 / (1 + np.exp(-(x - SCARP_X) / 4.0))


def test_a_tilted_plane_has_its_slope_and_no_curvature():
    _, x = np.mgrid[0:200, 0:200].astype(np.float32)
    dem = 100 + 0.1 * x * 4.0  # rises 0.1 m per metre eastward, at 4 m pixels
    layers = tile_layers(dem, res=4.0)
    inner = (slice(10, -10), slice(10, -10))

    assert np.allclose(layers["slope"][inner], np.degrees(np.arctan(0.1)), atol=1e-3)
    assert np.abs(layers["curv_min"][inner]).max() < 1e-6
    assert np.allclose(layers["jyy"][inner], 0, atol=1e-9)  # all slope is east-west


def test_tile_layers_keep_nodata_as_nan_except_validity():
    dem = np.full((50, 50), 10.0, dtype=np.float32)
    dem[:, :10] = np.nan
    layers = tile_layers(dem, res=4.0)

    assert np.isnan(layers["slope"][:, :10]).all() and np.isfinite(layers["slope"][:, 10:]).all()
    assert (layers["valid"][:, :10] == 0).all() and (layers["valid"][:, 10:] == 1).all()


def test_a_fault_scarp_lights_up_its_grid_column(tmp_path, synthetic):
    grid = read_grid(synthetic.features)
    tile = _write_tile(tmp_path / "tile.tif", _scarp_tile())

    cached = process_tile(str(tile), grid, resolution=4.0, cache=tmp_path / "cache")
    bands = assemble([cached], grid)

    col = int((TILE_X + SCARP_X - ORIGIN_X) // PIXEL)
    rows = slice(int((ORIGIN_Y - TILE_Y) // PIXEL) + 2, int((ORIGIN_Y - TILE_Y + TILE_M) // PIXEL) - 2)
    slope_max = bands["dem_slope_max"][rows]
    assert np.all(slope_max[:, col] > 5 * slope_max[:, col - 3])  # the scarp's column vs plain ground
    assert np.all(bands["dem_coherence"][rows, col] > 0.9)  # every slope there faces one way
    assert np.isnan(bands["dem_elev"][0, 0])  # the tile does not reach the corner
    assert bands["dem_valid"][0, 0] == 0


def test_build_writes_named_bands_on_the_grid_and_resumes_from_the_cache(tmp_path, synthetic):
    grid = read_grid(synthetic.features)
    tile = _write_tile(tmp_path / "tile.tif", _scarp_tile())
    items = tmp_path / "items.json"
    items.write_text(json.dumps([str(tile)]), encoding="utf-8")
    out = tmp_path / "dem.tif"

    build_dem_features(read_sources(items), grid, out, cache=tmp_path / "cache", workers=1)
    tile.unlink()  # a rerun must not need the tile again
    build_dem_features(read_sources(items), grid, out, cache=tmp_path / "cache", workers=1)

    assert read_grid(out) == grid
    values, names = read_feature_bands(out)
    assert names == list(BANDS)
    assert np.isfinite(values[names.index("dem_slope")]).any()


def test_a_build_with_no_usable_tile_fails(tmp_path, synthetic):
    with pytest.raises(RuntimeError, match="No DEM tile"):
        build_dem_features(
            [str(tmp_path / "missing.tif")], read_grid(synthetic.features), tmp_path / "dem.tif",
            cache=tmp_path / "cache", workers=1,
        )


def test_a_run_reads_extra_feature_bands_from_a_second_raster(tmp_path, synthetic):
    grid = read_grid(synthetic.features)
    rng = np.random.default_rng(0)
    extra = write_bands(
        tmp_path / "extra.tif",
        {"dem_slope": rng.random(grid.shape, dtype=np.float32), "dem_steep": rng.random(grid.shape, dtype=np.float32)},
        grid,
    )
    with open(synthetic.config, "rb") as f:
        config = tomllib.load(f)
    config["data"]["extra_features"] = str(extra)
    config["data"]["extra_bands"] = ["dem_steep"]

    result = run_experiment(config)

    meta = json.loads((result.run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["feature_names"][-1] == "dem_steep" and "dem_slope" not in meta["feature_names"]


def test_an_extra_raster_on_another_grid_is_rejected(tmp_path, synthetic):
    with rasterio.open(synthetic.features) as src:
        crs = src.crs
    other = tmp_path / "other.tif"
    with rasterio.open(
        other, "w", driver="GTiff", width=5, height=5, count=1, dtype="float32",
        crs=crs, transform=from_origin(ORIGIN_X, ORIGIN_Y, PIXEL, PIXEL),
    ) as dst:
        dst.write(np.zeros((1, 5, 5), dtype=np.float32))
    with open(synthetic.config, "rb") as f:
        config = tomllib.load(f)
    config["data"]["extra_features"] = str(other)

    with pytest.raises(ValueError, match="not on the grid"):
        run_experiment(config)
