"""Tests for seabird_ctd_processing.

The quick tests need no data. Set SBE_TEST_FOLDER to an instrument folder laid out as SBE Data
Processing leaves it (hex/, 5_bin/ and the .xmlcon files) to reprocess real casts and compare them
with SBE's own binned output.
"""
import os
from pathlib import Path

import numpy as np
import pytest

import seabird_ctd_processing as sbe


@pytest.mark.parametrize("text, expected", [
    ("48 53.353 N", 48 + 53.353 / 60),
    ("125 06.364 W", -(125 + 6.364 / 60)),
    ("48 50 12.2N", 48 + 50 / 60 + 12.2 / 3600),      # 2001-2002 degrees, minutes, seconds
])
def test_degrees(text, expected):
    assert sbe._degrees(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", [None, "", "no position", "125 06.49.6 W"])
def test_degrees_bad_input_is_nan(text):
    assert np.isnan(sbe._degrees(text))


@pytest.mark.parametrize("value, hemispheres", [(48.8411, "NS"), (-125.1393, "EW")])
def test_format_position_round_trip(value, hemispheres):
    assert sbe._degrees(sbe.format_position(value, hemispheres)) == pytest.approx(value, abs=1e-5)


def test_version():
    assert sbe.__version__


FOLDER = os.environ.get("SBE_TEST_FOLDER")
needs_data = pytest.mark.skipif(not FOLDER, reason="set SBE_TEST_FOLDER to run against real casts")


@needs_data
def test_reprocess_matches_sbe():
    """Pooled over the first five binned casts, bins agree with SBE's processing.

    Pooled because a single short cast can have few bins, and one mismatched top bin or bin-edge
    scan would then fail it on its own.
    """
    import pandas as pd
    binned = sorted((Path(FOLDER) / "5_bin").glob("*.cnv"))[:5]
    assert binned, f"no binned .cnv files in {FOLDER}/5_bin"
    bins = pd.concat([sbe.check_cast(cnv, FOLDER) for cnv in binned], ignore_index=True)
    matched = bins["nbin_sbe"].notna() & bins["nbin_py"].notna()
    assert matched.mean() > 0.95
    for name, tol in sbe.COMPARE.items():
        if name in bins:
            d = bins.loc[matched, name].abs().dropna()
            if len(d):
                assert (d <= tol).mean() >= 0.95, f"{name}: {(d <= tol).mean():.1%} within {tol}"
