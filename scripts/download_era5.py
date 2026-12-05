from pathlib import Path
import base64
import netrc
import time
import dask
import numpy as np
import pandas as pd
import xarray as xr
from zarr.storage import FsspecStore

HOST = "data.earthdatahub.destine.eu"
VARIABLES = "t2m d2m u10 v10 sp tp tcc ssrd ssr strd str fdir".split()
OUTPUT = Path(__file__).resolve().parents[1] / "data/raw/era5"

def verify(data, hours):
    assert set(data.data_vars) == set(VARIABLES)
    np.testing.assert_array_equal(data.valid_time.values, hours.values)
    np.testing.assert_array_equal(data.latitude.values, np.arange(27.5, 20.99, -0.25))
    np.testing.assert_array_equal(data.longitude.values, np.arange(85.5, 90.26, 0.25))
    for name in VARIABLES:
        assert np.isfinite(data[name].values).all(), name

def download():
    account = netrc.netrc(str(Path.home() / ".netrc.txt")).authenticators(HOST)
    auth = base64.b64encode((account[0] + ":" + account[2]).encode()).decode()
    store = FsspecStore.from_url("https://" + HOST + "/era5/era5-single-levels-atmosphere-v0.zarr",
        storage_options={"headers": {"Authorization": "Basic " + auth}}, read_only=True)
    data = xr.open_zarr(store, consolidated=True, chunks={})[VARIABLES].sel(
        latitude=slice(27.5, 21), longitude=slice(85.5, 90.25))
    end = min(pd.Timestamp(data.valid_time.values[-1]), pd.Timestamp("2026-12-31 23:00"))
    months = pd.date_range("2005-01-01", end, freq="MS")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for start in months:
        target = OUTPUT / start.strftime("era5_wb_%Y_%m.nc")
        stop = min(start + pd.offsets.MonthBegin() - pd.Timedelta(hours=1), end)
        hours = pd.date_range(start, stop, freq="h")
        if target.exists():
            with xr.open_dataset(target) as saved:
                verify(saved, hours)
            continue
        for attempt in range(8):
            try:
                block = data.sel(valid_time=slice(start, stop)).load()
                break
            except (TimeoutError, OSError) as error:
                if attempt == 7:
                    raise
                print(start, type(error).__name__, "retry", attempt+1, flush=True)
                time.sleep(min(60, 2 ** attempt))
        verify(block, hours)
        partial = target.with_suffix(".partial.nc")
        block.to_netcdf(partial, engine="h5netcdf", encoding={
            name: {"zlib": True, "complevel": 1} for name in VARIABLES})
        with xr.open_dataset(partial) as saved:
            verify(saved, hours)
        partial.replace(target)
        print(target.name, flush=True)
    print("Verified", len(months), "monthly files through", end, flush=True)

if __name__ == "__main__":
    with dask.config.set(scheduler="threads", num_workers=8):
        download()

