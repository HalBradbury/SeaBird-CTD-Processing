"""Process Sea-Bird CTD casts from raw .hex to binned profiles, as SBE Data Processing does.

    DatCnv -> Filter -> AlignCTD -> Derive -> BinAvg  (plus TEOS-10 when the header has a position)

Instruments: SBE19plus (V1, V2) through Sea-Bird's ``seabirdscientific``; the SBE25 and the
original SBE19 (SEACAT profiler) through decoders written here, since ``seabirdscientific`` reads
neither. SBE19 calibrations come from old positional .con files (SBE Data Processing manual,
Appendix II) or .xmlcon. Defaults are each instrument's most recent field-school settings;
``Settings.from_cnv`` reads them from any SBE-processed .cnv instead, which is how ``check``
reproduces past years.

Checked against SBE Data Processing 7.26.7: conversion exact to the .cnv print precision, and
98-100% of bins within 0.001 degC, 0.002 in salinity and 0.01 ml/L oxygen for 2024-2026 casts. The
rest are the top bin, scans on a bin edge, and casts that paused or reversed (no LoopEdit, here or
in the original processing). Firmware V1.6 SBE19 (#0105) conductivity is within 0.001-0.005 mS/cm.

Traps that fail silently (both handled here; check after any change):

* SBE19plus temperature needs ``use_mv_r=True``; without it temperature is ~83 degC out.
* SBE's BinAvg output is interpolated to bin centres (not recorded in the .cnv header), so
  ``bin_average`` is called with ``interpolate=True``.

Usage
-----
    sbe-process run FOLDER CONFIG.xmlcon [--positions FILE.csv] [--out OUTFOLDER] [--overwrite]
    sbe-process process CAST.hex CONFIG.xmlcon [--lat 48.8411 --lon -125.1393] [--out binned.csv]
    sbe-process check FOLDER [--csv results.csv]

``run`` writes one SBE-format .cnv per cast into ``1_cnv/ 2_filter/ 3_align/ 4_derive/
4b_teos10derive/ 5_bin/``, with the .hex header and SBE's processing-history keys, so SBE's tools
read them as they read the originals. Existing files are kept unless ``--overwrite`` is given.
Positions are typed into the .hex header by hand, so they can be missing or mistyped:
``--positions`` takes a CSV of ``cast,latitude,longitude`` (decimal degrees or ``48 53.353 N``);
listed casts use it for TEOS-10 and in their headers, with the original kept as a comment.

``check`` takes an instrument folder as SBE Data Processing leaves it (``hex/``, ``1_cnv/``,
``5_bin/`` and the calibration files), reprocesses every binned cast from its raw .hex with the
settings in its header, and reports the differences. Run it on one cast each field season before
trusting the output.
"""
from __future__ import annotations

import argparse
import re
import sys
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import gsw
import numpy as np
import pandas as pd
import xarray as xr

import seabirdscientific.cal_coefficients as cc
import seabirdscientific.conversion as cv
import seabirdscientific.instrument_data as idt
import seabirdscientific.processing as pr

with warnings.catch_warnings():
    warnings.simplefilter("ignore")    # seawater warns that it is deprecated on import
    import seawater                    # EOS-80 sigma-theta, to match SBE's sigma-t00 column

__version__ = "0.1.0"
TESTED_VERSION = "3.1.2"

# Output columns use SBE's short names, so the results line up with the archive's .cnv files.
TEMPERATURE, PRESSURE, CONDUCTIVITY = "tv290C", "prdM", "c0mS/cm"
OXYGEN_V, OXYGEN, FLUORESCENCE = "sbeox0V", "sbeox0ML/L", "flECO-AFL"
SALINITY, SIGMA_THETA = "sal00", "sigma-t00"
POTEMP, OXYGEN_SAT, SR, CT = "potemp090C", "sbeox0PS", "gsw_srA0", "gsw_ctA0"
SCAN, NBIN, TURBIDITY = "scan", "nbin", "seaTurbMtr"
WETSTAR, CSTAR, PAR = "wetStar", "CStarTr0", "par"          # SBE25 auxiliary sensors
OX_CURRENT, OX_TEMP, XMISS = "oxC", "oxTC", "xmiss"          # original SBE19 auxiliary sensors
OX_BECKMAN = "oxML/L"                                        # Beckman/YSI oxygen (2004-2008)
DEPTH = "depSM"                                              # 2014-2016 binned on depth
SEAPOINT_GAINS = (1, 5, 20, 100)        # .xmlcon GainSetting is an index into these

# Used for TEOS-10 when the .hex header has no position (SBE Data Processing's 2026 setting).
FALLBACK_POSITION = (48.0, -125.0)

STAGES = ("1_cnv", "2_filter", "3_align", "4_derive", "4b_teos10derive", "5_bin")

# Column order, .cnv description and print format, as SBE Data Processing writes them.
CNV_COLUMNS = {
    SCAN: ("Scan Count", "{:11.0f}"),
    PRESSURE: ("Pressure, Strain Gauge [db]", "{:11.3f}"),
    TEMPERATURE: ("Temperature [ITS-90, deg C]", "{:11.4f}"),
    CONDUCTIVITY: ("Conductivity [mS/cm]", "{:11.6f}"),
    OXYGEN_V: ("Oxygen raw, SBE 43 [V]", "{:11.4f}"),
    FLUORESCENCE: ("Fluorescence, WET Labs ECO-AFL/FL [mg/m^3]", "{:11.4f}"),
    TURBIDITY: ("Turbidity, Seapoint [FTU]", "{:11.3f}"),
    WETSTAR: ("Fluorescence, WET Labs WETstar [mg/m^3]", "{:11.4f}"),
    CSTAR: ("Beam Transmission, WET Labs C-Star [%]", "{:11.4f}"),
    PAR: ("PAR/Irradiance, Biospherical/Licor", "{:11.4e}"),
    OX_CURRENT: ("Oxygen Current, Beckman/YSI [uA]", "{:11.4f}"),
    OX_TEMP: ("Oxygen Temperature, Beckman/YSI [deg C]", "{:11.4f}"),
    XMISS: ("Beam Transmission, Sea Tech [%]", "{:11.4f}"),
    OXYGEN: ("Oxygen, SBE 43 [ml/l], WS = 2", "{:11.4f}"),
    SALINITY: ("Salinity, Practical [PSU]", "{:11.4f}"),
    SIGMA_THETA: ("Density [sigma-theta, kg/m^3]", "{:11.4f}"),
    POTEMP: ("Potential Temperature [ITS-90, deg C]", "{:11.4f}"),
    OXYGEN_SAT: ("Oxygen, SBE 43 [% saturation], WS = 2", "{:11.3f}"),
    OX_BECKMAN: ("Oxygen, Beckman/YSI [ml/l]", "{:11.4f}"),
    SR: ("Reference Salinity [g/kg]", "{:11.4f}"),
    DEPTH: ("Depth [salt water, m]", "{:11.3f}"),
    CT: ("Conservative Temperature [ITS-90, deg C]", "{:11.4f}"),
    NBIN: ("number of scans per bin", "{:11.0f}"),
}
# The SBE25 names temperature and pressure differently from the 19plus. Internally the module
# uses the 19plus names; files read are mapped in, files written are mapped back out.
ALIASES = {"t090C": TEMPERATURE, "prSM": PRESSURE}
INSTRUMENT_NAMES = {"SBE25": {TEMPERATURE: "t090C", PRESSURE: "prSM"},
                    "SBE19": {TEMPERATURE: "t090C", PRESSURE: "prSM"}}
INSTRUMENT_ORDER = {"SBE25": [SCAN, TEMPERATURE, PRESSURE]}      # SBE25 files list T first
# The SBE19 years (2001-2016) had no TEOS-10 step; None means the stage is not written.
STAGE_FOLDERS = {"SBE25": {"4b_teos10derive": "4a_deriveTEOS10"},
                 "SBE19": {"4b_teos10derive": None}}
CNV_SIGMA_NAME = "sigma-\u00e900"      # SBE's own spelling, written in Latin-1
BAD_FLAG = -9.990e-29


# ---- settings --------------------------------------------------------------------------------

@dataclass
class Settings:
    """Processing settings, named after the SBE Data Processing modules they replace."""

    sample_interval: float = 0.25                  # s; SBE19plus profiling mode is 4 Hz
    # Filter: low-pass time constant (s) per variable.
    filter_s: dict = field(default_factory=lambda: {TEMPERATURE: 0.5, CONDUCTIVITY: 0.5,
                                                    PRESSURE: 1.0})
    # AlignCTD: advance (s) per variable, relative to pressure.
    align_s: dict = field(default_factory=lambda: {OXYGEN_V: 3.0, FLUORESCENCE: 2.0})
    turbidity: bool = False                        # DatCnv, convert the Seapoint channel
    oxygen_hysteresis: bool = True                 # DatCnv, SBE43 hysteresis correction
    oxygen_tau: bool = True                        # Derive, SBE43 tau correction
    tau_window_s: float = 2.0                      # Derive, window for dV/dt
    skip_scans: int = 475                          # BinAvg skipover: the timed surface soak
    bin_dbar: float = 0.5                          # BinAvg bin size (dbar, or m for depth bins)
    bin_type: str = "decibars"                     # BinAvg: "decibars", or "meters" (2014-16)
    depth_latitude: float = 49.0                   # latitude SBE used for depSM in those years
    both_casts: bool = False                       # BinAvg: upcast too (2014; not in the header)

    @classmethod
    def from_cnv(cls, path: Path | str) -> "Settings":
        """The settings recorded in an SBE-processed .cnv header."""
        data, header = read_cnv(path)
        get = lambda key: _header_value(header, key)
        s = cls()
        interval = get("interval")
        if interval and interval.startswith("seconds"):
            s.sample_interval = float(interval.split(":")[1])
        s.filter_s = {}
        for ab in "AB":
            tc = get(f"filter_low_pass_tc_{ab}")
            for name in (get(f"filter_low_pass_{ab}_vars") or "").split():
                s.filter_s[ALIASES.get(name, name)] = float(tc)
        s.align_s = {ALIASES.get(n, n): float(v)
                     for n, v in re.findall(r"(\S+) ([-\d.]+)", get("alignctd_adv") or "")}
        s.turbidity = f"= {TURBIDITY}:" in header
        s.oxygen_hysteresis = (get("datcnv_ox_hysteresis_correction") or "no").startswith("yes")
        s.oxygen_tau = (get("derive_ox_tau_correction") or "no").startswith("yes")
        window = re.search(r"([\d.]+)", get("derive_time_window_docdt") or "")
        s.tau_window_s = float(window.group(1)) if window else s.tau_window_s
        s.skip_scans = int(get("binavg_skipover") or 0)
        s.bin_dbar = float(get("binavg_binsize") or s.bin_dbar)
        s.bin_type = (get("binavg_bintype") or "decibars").strip()
        lat = re.search(r"= depSM:.*lat = ([-\d.]+)", header)
        s.depth_latitude = float(lat.group(1)) if lat else s.depth_latitude
        # SBE Data Processing 7.23 does not record whether the upcast was binned too; the data
        # show it, as an axis that comes back up after the deepest bin.
        if get("binavg_bintype") and len(data) > 2 and PRESSURE in data:
            pr_ = data[PRESSURE].to_numpy()
            s.both_casts = bool(pr_[pr_.argmax():].min() < pr_.max() - 2 * s.bin_dbar)
        return s

    @classmethod
    def for_instrument(cls, instrument: str) -> "Settings":
        """Defaults: the most recent field school's settings for that instrument.

        SBE19plus: 2026 #7274 (the class defaults). SBE25: 2025 #0363. SBE19: 2012 #2924.
        """
        if instrument == "SBE19":                  # 2012 #2924, the last full SBE19 year
            return cls(sample_interval=0.5,
                       filter_s={TEMPERATURE: 0.5, CONDUCTIVITY: 0.5, PRESSURE: 1.0},
                       align_s={TEMPERATURE: 0.5, FLUORESCENCE: 2.0, OXYGEN_V: 7.0},
                       skip_scans=220, bin_dbar=1.0)
        if instrument == "SBE25":
            return cls(filter_s={TEMPERATURE: 0.5, CONDUCTIVITY: 0.5, PRESSURE: 1.0,
                                 WETSTAR: 1.0},
                       align_s={TEMPERATURE: 0.5, OXYGEN_V: 5.0, WETSTAR: 5.0},
                       skip_scans=440)
        return cls()


# ---- reading files ---------------------------------------------------------------------------

def read_cnv(path: Path | str) -> tuple[pd.DataFrame, str]:
    """Data and header of a .cnv file, columns named by SBE's short names."""
    text = Path(path).read_text(encoding="latin-1")
    header, body = text.split("*END*", 1)
    names = [n.strip() for n in re.findall(r"^# name \d+ = ([^:]+):", header, re.M)]
    names = [SIGMA_THETA if n.startswith("sigma") else ALIASES.get(n, n) for n in names]
    rows = body.strip().splitlines()
    data = (pd.DataFrame(np.loadtxt(rows, ndmin=2), columns=names) if rows
            else pd.DataFrame(columns=names, dtype=float))
    # A variable computed in DatCnv and again in Derive appears twice (sal00 in 2025's
    # bam250032); keep the later column, the one the later processing step wrote.
    data = data.loc[:, ~data.columns.duplicated(keep="last")]
    # 2001 wrote IPTS-68 temperature and S/m; bring them to ITS-90 and mS/cm.
    if "t068C" in data and TEMPERATURE not in data:
        data = data.rename(columns={"t068C": TEMPERATURE})
        data[TEMPERATURE] = data[TEMPERATURE] / 1.00024
    if "c0S/m" in data and CONDUCTIVITY not in data:
        data = data.rename(columns={"c0S/m": CONDUCTIVITY})
        data[CONDUCTIVITY] = data[CONDUCTIVITY] * 10
    return data, header


def _header_value(header: str, key: str) -> str | None:
    m = re.search(rf"^# {re.escape(key)} = (.*?)\s*$", header, re.M)
    return m.group(1) if m else None


def _degrees(text: str | None) -> float:
    """'48 53.353 N', '125 06.364 W' or, in 2001-2002, '48 50 12.2N' to decimal degrees."""
    if not text:
        return np.nan
    m = re.match(r"\s*(\d+)[\s:]+([\d.]+)(?:[\s:]+([\d.]+))?\s*([NSEW])", text.upper())
    if not m:
        return np.nan
    try:
        value = float(m.group(1)) + float(m.group(2)) / 60
        if m.group(3):                         # degrees, minutes and seconds
            value += float(m.group(3)) / 3600
    except ValueError:                         # mistyped at upload, e.g. '125 06.49.6 W'
        return np.nan
    return -value if m.group(4) in "SW" else value


def read_hex_header(path: Path | str) -> dict:
    """The hand-typed '**' lines of a .hex header: station, position, time, cruise, comments.

    Only the first block is read: some 2016 headers repeat the block, with a stale template
    (2013, Sakinaw, 'XX YY.YYY' positions) after the real one.
    """
    out = {}
    for line in Path(path).read_text(encoding="latin-1", errors="replace").splitlines():
        if line.startswith("*END*"):
            break
        m = re.match(r"\*\*\s*([^:=]+?)\s*[:=]\s*(.*?)\s*$", line)
        if m:
            if m.group(1).strip().lower() in out:      # a second block begins
                break
            out[m.group(1).strip().lower()] = m.group(2)
    lat = next((v for k, v in out.items() if k.startswith("lat")), None)
    lon = next((v for k, v in out.items() if k.startswith("lon")), None)
    return {"station": out.get("station", ""), "cruise": out.get("cruise", ""),
            "time": next((v for k, v in out.items() if "time" in k), ""),
            "latitude": _degrees(lat), "longitude": _degrees(lon),
            "comments": out.get("comments", "")}


@dataclass
class Calibration:
    temperature: cc.TemperatureCoefficients
    pressure: cc.PressureCoefficients
    conductivity: cc.ConductivityCoefficients
    oxygen: cc.Oxygen43Coefficients | None
    fluorescence: cc.ECOCoefficients | None
    turbidity: tuple | None    # Seapoint (gain, scale factor)
    volt_channels: dict        # SBE short name -> 'volt k' in the raw data


@dataclass
class Sbe25Calibration:
    """SBE25 coefficients: frequency T and C sensors (SBE3, SBE4), strain-gauge pressure in psia."""
    temperature: dict          # F0, G, H, I, J, Slope, Offset
    conductivity: dict         # G, H, I, J, CTcor, CPcor, Slope, Offset
    pressure: dict             # A0, A1, A2, Offset
    oxygen: cc.Oxygen43Coefficients | None
    wetstar: dict | None       # ScaleFactor, Vblank
    cstar: dict | None         # M, B
    par: dict | None           # M, B, CalibrationConstant, Multiplier, Offset
    volt_channels: dict        # SBE short name -> stored voltage index


def _oxygen43(root) -> cc.Oxygen43Coefficients | None:
    o = root.find(".//OxygenSensor/CalibrationCoefficients[@equation='1']")
    if o is None:
        return None
    num = lambda tag: float(o.find(tag).text)
    return cc.Oxygen43Coefficients(
        soc=num("Soc"), v_offset=num("offset"), tau_20=num("Tau20"), a=num("A"), b=num("B"),
        c=num("C"), e=num("E"), d0=num("D0"), d1=num("D1"), d2=num("D2"), h1=num("H1"),
        h2=num("H2"), h3=num("H3"))


def _coefficients(node, tags) -> dict | None:
    if node is None:
        return None
    return {t: float(node.find(t).text) for t in tags if node.find(t) is not None}


def _frequency_sensor_coefficients(root) -> dict:
    """Temperature, conductivity and pressure coefficients of an SBE25 or SBE19 .xmlcon."""
    return dict(
        temperature=_coefficients(root.find(".//TemperatureSensor"),
                                  ("F0", "G", "H", "I", "J", "Slope", "Offset")),
        conductivity=_coefficients(root.find(".//ConductivitySensor/Coefficients[@equation='1']"),
                                   ("G", "H", "I", "J", "CTcor", "CPcor"))
        | _coefficients(root.find(".//ConductivitySensor"), ("Slope", "Offset")),
        pressure=_coefficients(root.find(".//PressureSensor"), ("A0", "A1", "A2", "Offset")))


def _read_xmlcon_sbe25(root) -> Sbe25Calibration:
    sensors = {"OxygenSensor": OXYGEN_V, "FluoroWetlabWetstarSensor": WETSTAR,
               "WET_LabsCStar": CSTAR, "PAR_BiosphericalLicorChelseaSensor": PAR}
    volts = {}
    for sensor in root.iter("Sensor"):
        i = int(sensor.get("index"))
        if i >= 3 and len(sensor) and sensor[0].tag in sensors:
            volts[sensors[sensor[0].tag]] = i - 3
    return Sbe25Calibration(
        **_frequency_sensor_coefficients(root),
        oxygen=_oxygen43(root),
        wetstar=_coefficients(root.find(".//FluoroWetlabWetstarSensor"), ("ScaleFactor", "Vblank")),
        cstar=_coefficients(root.find(".//WET_LabsCStar"), ("M", "B")),
        par=_coefficients(root.find(".//PAR_BiosphericalLicorChelseaSensor"),
                          ("M", "B", "CalibrationConstant", "Multiplier", "Offset")),
        volt_channels=volts)


@dataclass
class Sbe19Calibration:
    """Original SBE19 (SEACAT profiler): frequency T and C, strain-gauge pressure in psia."""
    temperature: dict          # F0, G, H, I, J, Slope, Offset
    conductivity: dict         # G, H, I, J, CTcor, CPcor, Slope, Offset
    pressure: dict             # A0, A1, A2, Offset
    volt_channels: dict        # SBE short name -> voltage index
    aux: dict                  # SBE short name -> coefficients for its conversion
    oxygen: dict | None = None  # pre-2007 equations: see derive_old_oxygen


# .con line 40 sensor codes for the voltage channels, as found in the archive's .con files.
CON_SENSOR_CODES = {(3, 0): OX_CURRENT, (3, 1): OX_TEMP, (5, 0): XMISS, (77, 2): WETSTAR,
                    (86, 0): OXYGEN_V, (96, 0): FLUORESCENCE}


def read_con(path: Path | str) -> Sbe19Calibration:
    """Calibration from an old-style .con file (SBE19 years).

    The .con format is positional: each line holds fixed fields, as listed in Appendix II of the
    SBE Data Processing manual (Oct 2000). Lines used here (1-based): 3 conductivity slope and
    offset; 5 temperature slope and offset; 13 pressure A1, A0, -, A2; 14 pressure slope and
    offset; 16 Beckman oxygen M, B, K, C; 22-23 transmissometer M, B; 39 number of voltages; 40
    sensor code per channel; 110 conductivity G, H, I, J, CTcor, CPcor; 111 temperature F0, G, H,
    I, J; 117-119 WETstar Vblank, scale. The ECO-AFL fluorometer (lines 199-201: serial, date,
    Vblank and scale) is past the manual's list; its position was confirmed by reproducing
    SBE's 1_cnv files.
    """
    lines = Path(path).read_text(encoding="latin-1").replace("\r", "").split("\n")
    nums = lambda n: [float(v) for v in lines[n - 1].split()] if len(lines) >= n else []
    l3, l5, l13, l14 = nums(3), nums(5), nums(13), nums(14)
    c, t = nums(110), nums(111)
    n_volts = int(nums(39)[2])
    codes = [int(v) for v in lines[39].split()]
    pairs = list(zip(codes[0::2], codes[1::2]))[2:2 + n_volts]     # after T and C
    volts = {CON_SENSOR_CODES[pr]: k for k, pr in enumerate(pairs) if pr in CON_SENSOR_CODES}
    aux = {}
    if OX_CURRENT in volts or OX_TEMP in volts:
        m, b, k_, c_ = nums(16)[:4]
        aux[OX_CURRENT], aux[OX_TEMP] = (m, b), (k_, c_)
    if XMISS in volts:
        aux[XMISS] = tuple(nums(23)[:2])
    if WETSTAR in volts:
        aux[WETSTAR] = tuple(nums(119)[:2])                       # Vblank, scale
    if FLUORESCENCE in volts:
        aux[FLUORESCENCE] = tuple(nums(201)[:2])                  # Vblank, scale
    oxygen = None
    if OXYGEN_V in volts and len(nums(166)) >= 3 and nums(165)[0] != 0:
        # SBE43, Owens-Millard: line 165 Soc, Tcor, Voffset; line 166 Pcor, Tau, Boc
        (soc, tcor, voff), (pcor, tau, boc) = nums(165)[:3], nums(166)[:3]
        oxygen = {"equation": "owens-millard", "Soc": soc, "Tcor": tcor, "offset": voff,
                  "Pcor": pcor, "Tau": tau, "Boc": boc}
    elif OX_CURRENT in volts and nums(16)[4] != 0:
        # Beckman/YSI: line 16 M, B, K, C, SOC, TCOR; line 17 WT, PCOR, TAU, BOC
        soc, tcor = nums(16)[4:6]
        wt, pcor, tau, boc = nums(17)[:4]
        oxygen = {"equation": "beckman", "Soc": soc, "Tcor": tcor, "WT": wt, "Pcor": pcor,
                  "Tau": tau, "Boc": boc}
    return Sbe19Calibration(
        temperature={"F0": t[0], "G": t[1], "H": t[2], "I": t[3], "J": t[4],
                     "Slope": l5[5], "Offset": l5[6]},
        conductivity={"G": c[0], "H": c[1], "I": c[2], "J": c[3], "CTcor": c[4], "CPcor": c[5],
                      "Slope": l3[2], "Offset": l3[3]},
        pressure={"A1": l13[0], "A0": l13[1], "A2": l13[3], "Offset": l14[3]},
        volt_channels=volts, aux=aux, oxygen=oxygen)


def _read_xmlcon_sbe19(root) -> Sbe19Calibration:
    """An SBE19 .xmlcon (2013 onwards): the same coefficients as a .con, in XML.

    Voltage sensors are listed from index 2, after temperature and conductivity, and pressure
    last.
    """
    tags = {"OxygenSensor": OXYGEN_V, "FluoroWetlabECO_AFL_FL_Sensor": FLUORESCENCE,
            "FluoroWetlabWetstarSensor": WETSTAR}
    volts, aux = {}, {}
    for sensor in root.iter("Sensor"):
        i = int(sensor.get("index"))
        if 2 <= i and len(sensor) and sensor[0].tag in tags:
            name = tags[sensor[0].tag]
            volts[name] = i - 2
            if name in (FLUORESCENCE, WETSTAR):
                q = _coefficients(sensor[0], ("Vblank", "ScaleFactor"))
                aux[name] = (q["Vblank"], q["ScaleFactor"])
    return Sbe19Calibration(**_frequency_sensor_coefficients(root), volt_channels=volts, aux=aux,
                            oxygen=_oxygen_owens_millard(root))


def _oxygen_owens_millard(root) -> dict | None:
    """SBE43 coefficients for the pre-2007 Owens-Millard equation, when the .xmlcon selects it."""
    if root.findtext(".//OxygenSensor/Use2007Equation", "1").strip() != "0":
        return None
    q = _coefficients(root.find(".//OxygenSensor/CalibrationCoefficients[@equation='0']"),
                      ("Soc", "Tcor", "offset", "Pcor", "Tau", "Boc"))
    return None if q is None else {"equation": "owens-millard", **q}


def read_calibration(path: Path | str) -> AnyCalibration:
    """Calibration from a .con (SBE19 years) or an .xmlcon (any instrument)."""
    return read_con(path) if Path(path).suffix.lower() == ".con" else read_xmlcon(path)


def read_xmlcon(path: Path | str) -> AnyCalibration:
    """Calibration coefficients and voltage-channel assignments from an SBE .xmlcon file.

    seabirdscientific does not read .xmlcon files, so this does. External voltage channel k
    carries the sensor listed at index 3 + k (after temperature, conductivity and pressure).
    """
    root = ET.parse(path).getroot()
    name = root.findtext(".//Instrument/Name") or ""
    if "25" in name:
        return _read_xmlcon_sbe25(root)
    if "19" in name and "plus" not in name.lower():
        return _read_xmlcon_sbe19(root)
    num = lambda node, tag: float(node.find(tag).text)
    t = root.find(".//TemperatureSensor")
    c = root.find(".//ConductivitySensor/Coefficients[@equation='1']")
    p = root.find(".//PressureSensor")
    f = root.find(".//FluoroWetlabECO_AFL_FL_Sensor")
    tb = root.find(".//OBS_SeapointTurbiditySensor")
    volts = {}
    for sensor in root.iter("Sensor"):
        i = int(sensor.get("index"))
        if i >= 3 and len(sensor):
            tag = sensor[0].tag
            name = (OXYGEN_V if tag == "OxygenSensor"
                    else FLUORESCENCE if tag.startswith("FluoroWetlab")
                    else TURBIDITY if tag == "OBS_SeapointTurbiditySensor" else tag)
            volts[name] = f"volt {i - 3}"
    return Calibration(
        temperature=cc.TemperatureCoefficients(*(num(t, k) for k in ("A0", "A1", "A2", "A3"))),
        pressure=cc.PressureCoefficients(**{k.lower(): num(p, k) for k in (
            "PA0", "PA1", "PA2", "PTCA0", "PTCA1", "PTCA2", "PTCB0", "PTCB1", "PTCB2",
            "PTEMPA0", "PTEMPA1", "PTEMPA2")}),
        conductivity=cc.ConductivityCoefficients(
            g=num(c, "G"), h=num(c, "H"), i=num(c, "I"), j=num(c, "J"),
            cpcor=num(c, "CPcor"), ctcor=num(c, "CTcor"), wbotc=0.0),
        oxygen=_oxygen43(root),
        fluorescence=None if f is None else cc.ECOCoefficients(
            slope=num(f, "ScaleFactor"), offset=num(f, "Vblank")),
        turbidity=None if tb is None else (SEAPOINT_GAINS[int(num(tb, "GainSetting"))],
                                           num(tb, "ScaleFactor")),
        volt_channels=volts,
    )


AnyCalibration = Calibration | Sbe25Calibration | Sbe19Calibration


# ---- the processing chain --------------------------------------------------------------------

def instrument_of(lines: list[str]) -> str:
    """'SBE19plus', 'SBE25' or 'SBE19' from the first line of a .hex file; '' if none of them."""
    first = lines[0] if lines else ""
    if re.search(r"SBE ?19plus", first, re.I):
        return "SBE19plus"
    if re.search(r"SBE ?25\b", first, re.I):
        return "SBE25"
    if re.search(r"SBE ?19\b", first, re.I):
        return "SBE19"
    return ""


def check_instrument(hexfile: Path | str) -> list[str]:
    """The .hex file's lines, after checking that this module can read its instrument.

    Decoding one instrument's hex as another's gives plausible-looking nonsense, not an error.
    """
    lines = Path(hexfile).read_text(errors="replace").splitlines()
    if not instrument_of(lines):
        raise ValueError(f"{Path(hexfile).name} is not an SBE19plus, SBE25 or SBE19 file "
                         f"({lines[0].strip() if lines else 'empty'!r})")
    return lines


def default_settings(hexfile: Path | str) -> Settings:
    """The most recent field-school settings for whichever instrument recorded this .hex."""
    return Settings.for_instrument(instrument_of(check_instrument(hexfile)))


def _sbe43_voltage(ox, t, p, cal: AnyCalibration, settings: Settings) -> np.ndarray:
    """SBE43 voltage, with DatCnv's hysteresis correction when the settings ask for it."""
    if not settings.oxygen_hysteresis:
        return ox
    return cv.convert_sbe43_oxygen(ox, t, p, np.zeros_like(t), cal.oxygen,
                                   apply_hysteresis_correction=True,
                                   sample_interval=settings.sample_interval, units="raw_voltage")


def _signed14(word: np.ndarray) -> np.ndarray:
    """Pressure count in bits 0-13 with bit 14 as the sign (SBE25 and SBE19 firmware V3)."""
    return np.where(word & 0x4000, -(word & 0x3FFF), word & 0x3FFF)


def _frequency_tcp(cal, f_t, f_c, n_p):
    """Temperature (SBE3), pressure (strain gauge, psia -> dbar) and conductivity (SBE4, mS/cm).

    The SBE25 and the original SBE19 use the same equations; f_t and f_c are in Hz.
    """
    pc = cal.pressure
    psia = pc["A0"] + pc["A1"] * n_p + pc["A2"] * n_p**2
    p = (psia - 14.7) * 0.689476 + pc.get("Offset", 0.0)
    tc = cal.temperature
    ln = np.log(tc["F0"] / f_t)
    t = 1 / (tc["G"] + tc["H"] * ln + tc["I"] * ln**2 + tc["J"] * ln**3) - 273.15
    t = t * tc.get("Slope", 1.0) + tc.get("Offset", 0.0)
    cc_, k = cal.conductivity, f_c / 1000
    c = ((cc_["G"] + cc_["H"] * k**2 + cc_["I"] * k**3 + cc_["J"] * k**4)
         / (1 + cc_["CTcor"] * t + cc_["CPcor"] * p))          # SBE4 S/m equation x 10 = mS/cm
    c = c * cc_.get("Slope", 1.0) + cc_.get("Offset", 0.0)
    return t, p, c


def datcnv(hexfile: Path | str, cal: AnyCalibration, settings: Settings) -> pd.DataFrame:
    """Raw counts to engineering units, one row per scan (SBE DatCnv)."""
    lines = check_instrument(hexfile)
    kind = instrument_of(lines)
    expected = {"SBE25": Sbe25Calibration, "SBE19": Sbe19Calibration}.get(kind, Calibration)
    if not isinstance(cal, expected):
        raise ValueError(f"{Path(hexfile).name} is from an {kind}, but the calibration file "
                         "is for another instrument")
    if kind == "SBE25":
        return _datcnv_sbe25(lines, cal, settings)
    if kind == "SBE19":
        return _datcnv_sbe19(lines, cal, settings)
    first = next(line for line in lines if line.strip() and line[0] not in "*#")
    n_volts = (len(first.strip()) - 22) // 4       # 6+6+6 hex T, C, P, 4 pressure temp, 4 per volt
    sensors = ([idt.Sensors.Temperature, idt.Sensors.Conductivity, idt.Sensors.Pressure]
               + [getattr(idt.Sensors, f"ExtVolt{k}") for k in range(n_volts)])
    raw = idt.read_hex_file(hexfile, idt.InstrumentType.SBE19Plus, sensors)
    t = cv.convert_temperature(raw["temperature"].values, cal.temperature, use_mv_r=True)
    p = cv.convert_pressure(raw["pressure"].values, raw["temperature compensation"].values,
                            cal.pressure, units="dbar")
    c = cv.convert_conductivity(raw["conductivity"].values, t, p, cal.conductivity,
                                idt.InstrumentType.SBE19Plus, units="mS/cm")
    scans = pd.DataFrame({SCAN: np.arange(1, len(t) + 1), PRESSURE: p, TEMPERATURE: t,
                          CONDUCTIVITY: c})
    if cal.oxygen is not None and OXYGEN_V in cal.volt_channels:
        scans[OXYGEN_V] = _sbe43_voltage(raw[cal.volt_channels[OXYGEN_V]].values, t, p, cal,
                                         settings)
    if cal.fluorescence is not None and FLUORESCENCE in cal.volt_channels:
        scans[FLUORESCENCE] = cv.convert_eco(raw[cal.volt_channels[FLUORESCENCE]].values,
                                             cal.fluorescence)
    if settings.turbidity and cal.turbidity is not None and TURBIDITY in cal.volt_channels:
        # Seapoint: 2 mV per FTU at gain 1, proportional to gain (seabirdscientific has no
        # converter for it).
        gain, scale = cal.turbidity
        scans[TURBIDITY] = raw[cal.volt_channels[TURBIDITY]].values * 500.0 / gain * scale
    return scans


def _datcnv_sbe25(lines: list[str], cal: Sbe25Calibration, settings: Settings) -> pd.DataFrame:
    """SBE25 DatCnv. seabirdscientific cannot read SBE25 hex, so the scan is decoded here.

    Each scan is TTTTTT CCCCCC PPPP then one 3-character count per stored voltage:
    temperature and conductivity frequency = count / 256 (SBE3 and SBE4 equations); pressure
    N = bits 0-13 of PPPP with bit 14 as the sign (it goes negative below ~210 dbar on #0363),
    psia = A0 + A1 N + A2 N^2, dbar = (psia - 14.7) * 0.689476; voltage = count * 5 / 4095.
    Checked against SBE Data Processing's 1_cnv files for every SBE25 cast in 2023-2025.
    """
    end = next(i for i, line in enumerate(lines) if line.startswith("*END*"))
    data = [line.strip() for line in lines[end + 1:]
            if re.fullmatch(r"[0-9A-Fa-f]{16,}", line.strip())]
    hexes = lambda a, b: np.array([int(line[a:b], 16) for line in data], dtype=float)
    f_t, f_c, word = hexes(0, 6) / 256, hexes(6, 12) / 256, hexes(12, 16).astype(int)
    t, p, c = _frequency_tcp(cal, f_t, f_c, _signed14(word))
    scans = pd.DataFrame({SCAN: np.arange(1, len(t) + 1), PRESSURE: p, TEMPERATURE: t,
                          CONDUCTIVITY: c})
    volt = lambda name: hexes(16 + 3 * cal.volt_channels[name],
                              19 + 3 * cal.volt_channels[name]) * 5 / 4095
    if cal.oxygen is not None and OXYGEN_V in cal.volt_channels:
        scans[OXYGEN_V] = _sbe43_voltage(volt(OXYGEN_V), t, p, cal, settings)
    if cal.wetstar and WETSTAR in cal.volt_channels:
        scans[WETSTAR] = cal.wetstar["ScaleFactor"] * (volt(WETSTAR) - cal.wetstar["Vblank"])
    if cal.cstar and CSTAR in cal.volt_channels:
        scans[CSTAR] = cal.cstar["M"] * volt(CSTAR) + cal.cstar["B"]
    if cal.par and PAR in cal.volt_channels:
        q = cal.par
        scans[PAR] = (q["Multiplier"] * 1e9 * 10 ** ((volt(PAR) - q["B"]) / q["M"])
                      / q["CalibrationConstant"] + q["Offset"])
    return scans


# SBE19 reference-frequency correction constants (SBE 19 SEACAT Profiler manual, section 2-3).
SBE19_KK, SBE19_X1, SBE19_X2 = 2.4018669e-11, 9.6036247e-9, 1.1949587e-7
SBE19_X3 = (SBE19_X2 - SBE19_X1) / (SBE19_X2 * SBE19_X1)
SBE19_PC = 1 / (1e6 * SBE19_KK)


def _datcnv_sbe19(lines: list[str], cal: Sbe19Calibration, settings: Settings) -> pd.DataFrame:
    """Original SBE19 DatCnv, following the SBE 19 SEACAT Profiler manual (section 2-3).

    Each scan is aaaa bbbb (one vvv per voltage) pppp. Raw frequencies f_T = aaaa/17 + 1950 and
    f_C = sqrt(bbbb * 2900 + 6250000) (x 303 for a narrow-range cell) are corrected with
    reference frequencies that the instrument stores in place of a pair of scans every 120
    (top bit of pppp set; xx = 05 or 08 high, FF low; rrrrrr / 256). The correction uses the
    references interpolated linearly in scan number between pairs, which is what reproduces SBE
    Data Processing exactly; T and C on the reference scans themselves are interpolated from
    their neighbours. Pressure: bits 0-13 of pppp, bit 14 the sign; psia = A0 + A1 N + A2 N^2;
    dbar = (psia - 14.7) * 0.689476 + offset; firmware older than V3.0 (#0105, V1.6) stores a
    12-bit count in bits 3-14 instead. Voltage = count / 819.
    """
    end = next(i for i, line in enumerate(lines) if line.startswith("*END*"))
    # Keep whole-hex lines only: SBE drops a corrupt scan (e.g. 'z4AF901DB0D8A' in bam16101).
    data = [line.strip() for line in lines[end + 1:]
            if re.fullmatch(r"[0-9A-Fa-f]{12,}", line.strip())]
    n_volt = (len(data[0]) - 12) // 3
    version = re.search(r"SEACAT PROFILER\s+V\s*([\d.]+)", "\n".join(lines[:end]))
    old_firmware = version is not None and float(version.group(1)[:3]) < 3.0
    word = np.array([int(line[-4:], 16) for line in data])
    is_ref = (word & 0x8000) > 0
    scan = np.arange(len(data))
    hi, lo, narrow = np.full(len(data), np.nan), np.full(len(data), np.nan), False
    for k in np.where(is_ref)[0]:
        xx, freq = data[k][:2].upper(), int(data[k][2:8], 16) / 256
        if xx == "FF":
            lo[k] = freq
        else:                                  # 05 or 08 (narrow range); 01 on firmware V1.6
            hi[k], narrow = freq, xx == "08"
    if np.isnan(hi).all() or np.isnan(lo).all():
        raise ValueError("no reference scans; cannot correct the SBE19 frequencies")
    interp = lambda a: np.interp(scan, scan[~np.isnan(a)], a[~np.isnan(a)])
    hi, lo = interp(hi), interp(lo)
    a = (hi**2 - lo**2) / SBE19_X3
    b = lo**2 - a / SBE19_X2
    correct = lambda f: np.sqrt((f**2 - b) / a - SBE19_PC)
    raw = lambda i, j: np.array([int(line[i:j], 16) for line in data], dtype=float)
    # Firmware V1.x compresses temperature differently (found by fitting SBE's own output).
    f_t = correct(raw(0, 4) / 19 + 2100) if old_firmware else correct(raw(0, 4) / 17 + 1950)
    f_c = correct(np.sqrt(raw(4, 8) * (303 if narrow else 2900) + 6250000))
    # Firmware V1.x (#0105) stores a 12-bit count in bits 3-14; V3.x is signed 14-bit.
    n_p = (word & 0x7FFF) >> 3 if old_firmware else _signed14(word)
    t, p, c = _frequency_tcp(cal, f_t, f_c, n_p)
    # Reference scans carry no T or C: interpolate from the neighbouring scans, as SBE does.
    good = ~is_ref
    t = np.interp(scan, scan[good], t[good])
    c = np.interp(scan, scan[good], c[good])
    scans = pd.DataFrame({SCAN: scan + 1, PRESSURE: p, TEMPERATURE: t, CONDUCTIVITY: c})
    volt = lambda name: raw(8 + 3 * cal.volt_channels[name], 11 + 3 * cal.volt_channels[name]) / 819
    for name, k_ in sorted(cal.volt_channels.items(), key=lambda kv: kv[1]):
        if k_ >= n_volt:
            continue
        v = volt(name)
        if name == OXYGEN_V:
            scans[name] = v
        elif name == OX_CURRENT:                 # .con M and B give amps; SBE reports uA
            m, b_ = cal.aux[name]
            scans[name] = (m * v + b_) * 1e6
        elif name in (OX_TEMP, XMISS):
            m, b_ = cal.aux[name]
            scans[name] = m * v + b_
        elif name in (FLUORESCENCE, WETSTAR):
            vblank, scale = cal.aux[name]
            scans[name] = scale * (v - vblank)
    return scans


def low_pass(scans: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Low-pass filter each variable with its own time constant (SBE Filter)."""
    out = scans.copy()
    for name, tc in settings.filter_s.items():
        if name in out:
            out[name] = pr.low_pass_filter(out[name].to_numpy(), tc, settings.sample_interval)
    return out


def align(scans: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Advance sensors relative to pressure (SBE AlignCTD)."""
    out = scans.copy()
    for name, secs in settings.align_s.items():
        if name in out:
            out[name] = pr.align_ctd(out[name].to_numpy(), secs, settings.sample_interval)
    return out


def derive(scans: pd.DataFrame, cal: AnyCalibration, settings: Settings) -> pd.DataFrame:
    """Oxygen, practical salinity, sigma-theta, potential temperature, % saturation (SBE Derive).

    EOS-80 throughout, as SBE's Derive module is, so the columns match the archive's.
    """
    out = scans.copy()
    t, p, c = out[TEMPERATURE].to_numpy(), out[PRESSURE].to_numpy(), out[CONDUCTIVITY].to_numpy()
    sp = gsw.SP_from_C(c, t, p)
    if isinstance(cal.oxygen, dict):
        name = OXYGEN if cal.oxygen["equation"] == "owens-millard" else OX_BECKMAN
        if (OXYGEN_V if name == OXYGEN else OX_CURRENT) in out:
            out[name] = derive_old_oxygen(out, sp, cal.oxygen, settings)
    elif OXYGEN_V in out and cal.oxygen is not None:
        out[OXYGEN] = cv.convert_sbe43_oxygen(
            out[OXYGEN_V].to_numpy(), t, p, sp, cal.oxygen,
            apply_tau_correction=settings.oxygen_tau, window_size=settings.tau_window_s,
            sample_interval=settings.sample_interval)
    out[SALINITY] = sp
    out[SIGMA_THETA] = seawater.pden(sp, t, p) - 1000.0
    out[POTEMP] = seawater.ptmp(sp, t, p, 0)
    if OXYGEN in out:
        out[OXYGEN_SAT] = 100 * out[OXYGEN] / cv.derive_oxygen_saturation_gg(t, sp)
    return out


def oxygen_solubility_weiss(t, s):
    """Oxygen solubility in ml/L (Weiss 1970), as SBE Data Processing uses for the old equations."""
    k = (np.asarray(t) + 273.15) / 100
    return np.exp(-173.4292 + 249.6339 / k + 143.3483 * np.log(k) - 21.8492 * k
                  + np.asarray(s) * (-0.033096 + 0.014259 * k - 0.0017 * k**2))


def derive_old_oxygen(scans: pd.DataFrame, sp, q: dict, settings: Settings) -> np.ndarray:
    """Oxygen in ml/L from the pre-2007 equations (SBE Application Notes 64 and 13-1).

    SBE43, Owens-Millard: [Soc (V + Voffset + tau dV/dt) + Boc exp(-0.03 T)] exp(Tcor T)
    Oxsol(T, S) exp(Pcor P). Beckman/YSI: [Soc (oc + tau doc/dt) + Boc] Oxsol(T, S)
    exp(Tcor (T + WT (OT - T))) exp(Pcor P), with oc in uA and OT the sensor temperature.
    Oxsol is Weiss (1970). This reproduces the archive's binned 2009-2013 SBE43 oxygen to
    0.0002 ml/L (median) and the 2005-2008 Beckman oxygen to about 0.001-0.01 ml/L.
    """
    t, p = scans[TEMPERATURE].to_numpy(), scans[PRESSURE].to_numpy()
    # SBE43 tau follows the Derive setting; SBE 5.30a always applied it to the Beckman sensor.
    use_tau = q.get("Tau", 0) and (settings.oxygen_tau or q["equation"] == "beckman")
    rate = lambda x: np.gradient(x, settings.sample_interval) if use_tau else 0.0
    if q["equation"] == "owens-millard":
        v = scans[OXYGEN_V].to_numpy()
        return ((q["Soc"] * (v + q["offset"] + q["Tau"] * rate(v))
                 + q["Boc"] * np.exp(-0.03 * t)) * np.exp(q["Tcor"] * t)
                * oxygen_solubility_weiss(t, sp) * np.exp(q["Pcor"] * p))
    oc, ot = scans[OX_CURRENT].to_numpy(), scans[OX_TEMP].to_numpy()
    return ((q["Soc"] * (oc + q["Tau"] * rate(oc)) + q["Boc"]) * oxygen_solubility_weiss(t, sp)
            * np.exp(q["Tcor"] * (t + q["WT"] * (ot - t))) * np.exp(q["Pcor"] * p))


def teos10(scans: pd.DataFrame, latitude: float, longitude: float) -> pd.DataFrame:
    """Reference salinity and Conservative Temperature (SBE DeriveTEOS_10)."""
    out = scans.copy()
    sp, t, p = out[SALINITY].to_numpy(), out[TEMPERATURE].to_numpy(), out[PRESSURE].to_numpy()
    out[SR] = gsw.SR_from_SP(sp)
    out[CT] = gsw.CT_from_t(gsw.SA_from_SP(sp, p, longitude, latitude), t, p)
    return out


def bin_average(scans: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Downcast pressure bins after the soak, interpolated to bin centres (SBE BinAvg).

    On the downcast, scans from the CTD going back up into shallower bins are left out, as SBE
    does (see below).

    An aborted cast with no downcast after the soak gives no bins, as in SBE (an empty file).
    """
    empty = pd.DataFrame(columns=[*scans.columns, NBIN], dtype=float)
    if len(scans) <= settings.skip_scans + 2:
        return empty
    axis = PRESSURE
    if settings.bin_type.startswith("meter"):
        # Depth bins (2014-2016): SBE's depSM is the UNESCO 1983 depth at a fixed latitude.
        scans = scans.assign(**{DEPTH: seawater.dpth(scans[PRESSURE].to_numpy(),
                                                     settings.depth_latitude)})
        axis = DEPTH
        empty = pd.DataFrame(columns=[*scans.columns, NBIN], dtype=float)
    if not settings.both_casts:
        # SBE BinAvg on a downcast counts a scan only if its bin is at least as deep as any bin
        # reached so far: when heave or a second descent takes the CTD back up, those scans
        # are left out until it is deeper again. Found by matching SBE's scan counts per bin
        # (2006 and 2012 casts that went down, partly up and down again; 97-98% of bins exact
        # against 87-92% when every downcast scan is counted).
        z = scans[axis].to_numpy()
        k = np.round(z / settings.bin_dbar)
        after = np.arange(len(z)) >= settings.skip_scans
        deepest = np.maximum.accumulate(np.where(after, k, -np.inf))
        scans = scans[~after | (k >= deepest)]
    data = xr.Dataset({k: ("row", scans[k].to_numpy()) for k in scans}
                      | {"flag": ("row", np.zeros(len(scans)))},
                      coords={"row": np.arange(len(scans))})
    try:
        binned = pr.bin_average(data, axis, settings.bin_dbar,
                                cast_type=pr.CastType.BOTH if settings.both_casts
                                else pr.CastType.DOWNCAST, interpolate=True,
                                trim_start=settings.skip_scans)
    except (ValueError, IndexError):
        # seabirdscientific fails this way when nothing after the soak descends a full bin
        return empty
    binned = binned.to_dataframe() if isinstance(binned, xr.Dataset) else binned
    keep = [c for c in binned.columns if c not in ("flag", "bin_number", "midpoint")]
    return binned[keep].reset_index(drop=True)


def position(header: dict, latitude: float | None = None,
             longitude: float | None = None) -> tuple[float, float, str]:
    """The position for TEOS-10: given, else the .hex header's, else FALLBACK_POSITION."""
    if latitude is not None and longitude is not None:
        return latitude, longitude, "user entered"
    if np.isfinite(header["latitude"]) and np.isfinite(header["longitude"]):
        return header["latitude"], header["longitude"], "hex header"
    return *FALLBACK_POSITION, "default (no position in hex header)"


def run_stages(hexfile: Path | str, xmlcon: Path | str, settings: Settings | None = None,
               latitude: float | None = None, longitude: float | None = None,
               derive_xmlcon: Path | str | None = None):
    """Run the whole chain on one cast, keeping every stage.

    derive_xmlcon is only for reproducing past processing that used a different .xmlcon in
    Derive than in DatCnv (2025 did). Returns (stages, header, position): stages maps each
    STAGES folder name to its DataFrame.
    """
    settings = settings or Settings.for_instrument(instrument_of(check_instrument(hexfile)))
    header = read_hex_header(hexfile)
    lat, lon, source = position(header, latitude, longitude)
    cal = read_calibration(xmlcon)
    stages = {"1_cnv": datcnv(hexfile, cal, settings)}
    stages["2_filter"] = low_pass(stages["1_cnv"], settings)
    stages["3_align"] = align(stages["2_filter"], settings)
    derive_cal = read_calibration(derive_xmlcon) if derive_xmlcon else cal
    stages["4_derive"] = derive(stages["3_align"], derive_cal, settings)
    if OXYGEN in settings.align_s and OXYGEN in stages["4_derive"]:
        # Some years (2016 SBE25) computed oxygen in DatCnv and aligned the result, not the
        # sensor voltage; apply that advance to the derived oxygen.
        stages["4_derive"][OXYGEN] = pr.align_ctd(stages["4_derive"][OXYGEN].to_numpy(),
                                                  settings.align_s[OXYGEN],
                                                  settings.sample_interval)
    stages["4b_teos10derive"] = teos10(stages["4_derive"], lat, lon)
    stages["5_bin"] = bin_average(stages["4b_teos10derive"], settings)
    return stages, header, (lat, lon, source)


def process_cast(hexfile: Path | str, xmlcon: Path | str, settings: Settings | None = None,
                 latitude: float | None = None, longitude: float | None = None,
                 derive_xmlcon: Path | str | None = None):
    """Run the whole chain on one cast. Returns (scans, binned, header).

    TEOS-10 uses the position typed into the .hex header unless one is passed.
    """
    stages, header, _ = run_stages(hexfile, xmlcon, settings, latitude, longitude,
                                   derive_xmlcon)
    return stages["4b_teos10derive"], stages["5_bin"], header


# ---- writing .cnv files as SBE Data Processing does ------------------------------------------

def _software() -> str:
    from importlib.metadata import version
    return f"seabird_ctd_processing {__version__}, seabirdscientific {version('seabirdscientific')}"


def _start_time(hex_lines: list[str]) -> str:
    """'Feb 16 2026 17:44:44' from the '* cast ...' line, as SBE writes start_time."""
    for line in hex_lines:
        m = re.match(r"\*\s*cast\s+\d+\s+(\d+) (\w+) (\d+) ([\d:]+)", line)
        if m:
            day, month, year, time = m.groups()
            return f"{month} {int(day):02d} {year} {time} [Instrument's time stamp, header]"
    return "unknown"


def _history(stage: str, files: dict, xmlcon: Path, settings: Settings, pos: tuple,
             when: str, names: dict | None = None) -> list[str]:
    """The processing-history lines one stage adds, in SBE Data Processing's keys."""
    sw = _software()
    names = names or {}
    out = lambda n: names.get(n, n)
    present = files.get("columns", set())
    settings = Settings(**{**settings.__dict__,
                           "filter_s": {n: v for n, v in settings.filter_s.items() if n in present},
                           "align_s": {n: v for n, v in settings.align_s.items() if n in present}})
    yes = lambda flag: "yes" if flag else "no"
    if stage == "1_cnv":
        return [f"datcnv_date = {when}, {sw} [datcnv_vars = {files['n_datcnv']}]",
                f"datcnv_in = {files['hex']} {xmlcon}",
                "datcnv_skipover = 0",
                f"datcnv_ox_hysteresis_correction = {yes(settings.oxygen_hysteresis)}"]
    if stage == "2_filter":
        tcs = sorted(set(settings.filter_s.values()))
        if len(tcs) > 2:
            raise ValueError("SBE Filter allows only two time constants (A and B)")
        lines = [f"filter_date = {when}, {sw}", f"filter_in = {files['1_cnv']}"]
        lines += [f"filter_low_pass_tc_{ab} = {tc:.3f}" for ab, tc in zip("AB", tcs)]
        lines += [f"filter_low_pass_{ab}_vars = "
                  + " ".join(out(n) for n, v in settings.filter_s.items() if v == tc)
                  for ab, tc in zip("AB", tcs)]
        return lines
    if stage == "3_align":
        adv = ", ".join(f"{out(n)} {v:.3f}" for n, v in settings.align_s.items())
        return [f"alignctd_date = {when}, {sw}", f"alignctd_in = {files['2_filter']}",
                f"alignctd_adv = {adv}"]
    if stage == "4_derive":
        return [f"Derive_date = {when}, {sw} [derive_vars = 5]",
                f"Derive_in = {files['3_align']} {xmlcon}",
                f"derive_time_window_docdt = seconds: {settings.tau_window_s:g}",
                f"derive_ox_tau_correction = {yes(settings.oxygen_tau)}"]
    if stage == "4b_teos10derive":
        lat, lon, source = pos
        return [f"DeriveTEOS_10_date = {when}, {sw} [DeriveTEOS_10_vars = 2]",
                f"DeriveTEOS_10_in = {files['4_derive']}",
                f"DeriveTEOS_10_latitude_source: {source} {lat:8.4f}",
                f"DeriveTEOS_10_longitude_source: {source} {lon:9.4f}",
                f"Using the GSW Toolkit version {gsw.__version__} (Python)"]
    return [f"binavg_date = {when}, {sw}",
            f"binavg_in = {files.get('4b_teos10derive', files['4_derive'])}",
            f"binavg_bintype = {settings.bin_type}", f"binavg_binsize = {settings.bin_dbar:g}",
            "binavg_excl_bad_scans = yes", f"binavg_skipover = {settings.skip_scans}",
            "binavg_omit = 0", "binavg_min_scans_bin = 1",
            "binavg_max_scans_bin = 2147483647",
            "binavg_surface_bin = no, min = 0.000, max = 0.000, value = 0.000"]


def write_cnv(path: Path, data: pd.DataFrame, hex_header: list[str], history: list[str],
              interval: str, start_time: str, instrument: str = "SBE19plus") -> None:
    """One SBE-format .cnv: the .hex header, the '#' block, *END*, fixed-width columns.

    Columns are named and ordered as the instrument's own SBE files have them.
    """
    first = INSTRUMENT_ORDER.get(instrument, [])
    cols = [c for c in first + [c for c in CNV_COLUMNS if c not in first] if c in data]
    rename = INSTRUMENT_NAMES.get(instrument, {})
    fmts = [CNV_COLUMNS[c][1] for c in cols] + ["{:11.4e}"]
    values = data[cols].to_numpy(dtype=float)
    values = np.where(np.isfinite(values), values, BAD_FLAG)
    lines = list(hex_header)
    lines += [f"# nquan = {len(cols) + 1}", f"# nvalues = {len(values)}", "# units = specified"]
    for i, c in enumerate(cols):
        name = CNV_SIGMA_NAME if c == SIGMA_THETA else rename.get(c, c)
        lines.append(f"# name {i} = {name}: {CNV_COLUMNS[c][0]}")
    lines.append(f"# name {len(cols)} = flag: flag")
    for i, (c, fmt) in enumerate(zip(cols, fmts)):
        lo, hi = ((fmt.format(v).strip() for v in (values[:, i].min(), values[:, i].max()))
                  if len(values) else ("", ""))
        lines.append(f"# span {i} = {lo:>10s}, {hi:>10s}")
    lines.append(f"# span {len(cols)} = 0.0000e+00, 0.0000e+00")
    lines += [f"# interval = {interval}", f"# start_time = {start_time}",
              f"# bad_flag = {BAD_FLAG:.3e}"]
    lines += [f"# {h}" for h in history] + ["# file_type = ascii", "*END*"]
    # Fixed width as SBE writes it, but never let a full-width value (e.g. a negative PAR in
    # e-format) run into the column before it, or the file cannot be read back.
    field = lambda f: f if f.startswith(" ") else " " + f
    lines += ["".join(field(fmt.format(v)) for fmt, v in zip(fmts, [*row, 0.0]))
              for row in values]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="latin-1", newline="\r\n") as f:
        f.write("\n".join(lines) + "\n")


def format_position(value: float, hemispheres: str) -> str:
    """-125.1393, 'EW' -> '125 08.358 W', the form typed into .hex headers."""
    degrees = int(abs(value))
    minutes = (abs(value) - degrees) * 60
    return f"{degrees} {minutes:06.3f} {hemispheres[1] if value < 0 else hemispheres[0]}"


def set_header_position(hex_header: list[str], latitude: float, longitude: float) -> list[str]:
    """The .hex header with its '** Latitude' and '** Longitude' lines replaced (or added)."""
    out, done = [], set()
    for line in hex_header:
        key = next((k for k in ("Latitude", "Longitude")
                    if line.startswith("**") and k.lower() in line.lower()), None)
        if key is None:
            out.append(line)
            continue
        value = format_position(latitude, "NS") if key == "Latitude" else \
            format_position(longitude, "EW")
        out += [f"** {key} = {value}", f"* {key} as typed in the hex header: {line[2:].strip()}"]
        done.add(key)
    extra = [f"** {k} = {format_position(v, h)}"
             for k, v, h in (("Latitude", latitude, "NS"), ("Longitude", longitude, "EW"))
             if k not in done]
    return out + extra


def read_positions(path: Path | str) -> dict[str, tuple[float, float]]:
    """cast -> (latitude, longitude) from a CSV with columns cast, latitude, longitude.

    Values may be decimal degrees or degrees and minutes as typed in a header ('48 53.353 N').
    """
    table = pd.read_csv(path, dtype=str)
    parse = lambda v: float(v) if re.fullmatch(r"\s*-?[\d.]+\s*", v) else _degrees(v)
    out = {}
    for _, row in table.iterrows():
        lat, lon = parse(row["latitude"]), parse(row["longitude"])
        if not (np.isfinite(lat) and np.isfinite(lon)):
            raise ValueError(f"{path}: cannot read the position for {row['cast']}")
        out[Path(str(row["cast"]).strip()).stem] = (lat, lon)
    return out


def write_stages(hexfile: Path | str, xmlcon: Path | str, out: Path | str,
                 settings: Settings | None = None, overwrite: bool = False,
                 latitude: float | None = None, longitude: float | None = None
                 ) -> tuple[int, str]:
    """Process one cast and write a .cnv into each stage folder under out.

    Returns (number of bins, where the TEOS-10 position came from).

    A latitude and longitude given here replace the .hex header's for TEOS-10 and in the files.
    """
    hexfile, xmlcon, out = Path(hexfile).resolve(), Path(xmlcon).resolve(), Path(out).resolve()
    instrument = instrument_of(check_instrument(hexfile))
    settings = settings or Settings.for_instrument(instrument)
    folders = STAGE_FOLDERS.get(instrument, {})
    targets = {stage: out / folders.get(stage, stage) / f"{hexfile.stem}.cnv"
               for stage in STAGES if folders.get(stage, stage) is not None}
    existing = [str(p.relative_to(out)) for p in targets.values() if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"already processed ({', '.join(existing[:2])}...); "
                              "use --overwrite to replace")
    stages, _, pos = run_stages(hexfile, xmlcon, settings, latitude, longitude)
    hex_lines = hexfile.read_text(encoding="latin-1", errors="replace").splitlines()
    hex_header = hex_lines[:next(i for i, l in enumerate(hex_lines) if l.startswith("*END*"))]
    if latitude is not None and longitude is not None:
        hex_header = set_header_position(hex_header, latitude, longitude)
    start = _start_time(hex_header)
    when = pd.Timestamp.now().strftime("%b %d %Y %H:%M:%S")
    files = {"hex": hexfile, "n_datcnv": stages["1_cnv"].shape[1] - 1,
             "columns": set(stages["1_cnv"].columns)} | targets
    history = []
    for stage in STAGES:
        if stage not in targets:
            continue
        history += _history(stage, files, xmlcon, settings, pos, when,
                            INSTRUMENT_NAMES.get(instrument))
        interval = (f"{settings.bin_type}: {settings.bin_dbar:g}" if stage == "5_bin"
                    else f"seconds: {settings.sample_interval:g}")
        write_cnv(targets[stage], stages[stage], hex_header, history, interval, start,
                  instrument)
    return len(stages["5_bin"]), pos[2]


def run_folder(folder: Path | str, xmlcon: Path | str, out: Path | str | None = None,
               settings: Settings | None = None, overwrite: bool = False,
               positions: Path | str | dict | None = None) -> None:
    """write_stages for every folder/hex/*.hex; reports each cast and carries on after failures.

    positions: a CSV for read_positions, or a dict cast -> (latitude, longitude).
    """
    folder = Path(folder)
    if positions is not None and not isinstance(positions, dict):
        positions = read_positions(positions)
    positions = positions or {}
    out = Path(out) if out else folder
    hexes = sorted((folder / "hex").glob("*.hex"))
    if not hexes:
        print(f"No .hex files in {folder / 'hex'}")
        return
    done = 0
    for h in hexes:
        try:
            n, source = write_stages(h, xmlcon, out, settings, overwrite,
                                     *positions.get(h.stem, (None, None)))
            note = "  (no downcast after the soak)" if n == 0 else ""
            if source.startswith("default"):
                note += "  NO POSITION: TEOS-10 used 48 N, 125 W; add it with --positions"
            print(f"  {h.stem}: {n} bins, position from {source.split(' (')[0]}{note}")
            done += 1
        except Exception as err:                   # report and carry on with the other casts
            print(f"  {h.stem}: SKIPPED ({type(err).__name__}: {err})")
    unused = set(positions) - {h.stem for h in hexes}
    if unused:
        print(f"  positions given for casts not in hex/: {', '.join(sorted(unused))}")
    print(f"{done} of {len(hexes)} casts written to {out}")


# ---- checking against SBE Data Processing ----------------------------------------------------

COMPARE = {TEMPERATURE: 0.001, SALINITY: 0.002, OXYGEN: 0.01, FLUORESCENCE: 0.01,
           TURBIDITY: 0.01, WETSTAR: 0.01, CSTAR: 0.01, OX_BECKMAN: 0.01}


def processing_inputs(processed_cnv: Path | str, folder: Path | str):
    """The raw .hex, calibration file(s) and settings behind an SBE-processed .cnv.

    Returns (hex_path, cal_path, derive_cal_path or None, settings). Settings not recorded in
    the header (a file from before Filter, AlignCTD or BinAvg) are the instrument's defaults.
    """
    folder = Path(folder)
    _, header = read_cnv(processed_cnv)
    # File names only (paths may contain spaces: 'C:\\Documents and Settings\\...').
    named = lambda key: re.findall(r"([^\\/]+\.(?:hex|xmlcon|con))\b",
                                   _header_value(header, key) or "", re.I)
    found_names = named("datcnv_in")
    if len(found_names) < 2:
        raise LookupError("no datcnv_in line naming the .hex and calibration file")
    hex_name, xml_name = found_names[:2]
    derive_names = [n for n in named("Derive_in") if not n.lower().endswith(".hex")]
    # Older years keep raw files in folders such as 2924hex/ and calibrations in the year
    # folder, so look under the instrument folder first and then its parent.
    def found(name):
        if not name:
            return None
        candidates = ([folder / "hex" / name, folder / name] + sorted(folder.rglob(name))
                      + sorted(folder.parent.rglob(name)))
        return next((q for q in candidates if q.exists() and "orig" not in q.parts), None)
    hex_path, cal_path = found(hex_name), found(xml_name)
    if hex_path is None or cal_path is None:
        raise LookupError(f"{hex_name if hex_path is None else xml_name} not in the archive")
    derive_xml = found(derive_names[-1]) if derive_names else None
    kind = instrument_of(Path(hex_path).read_text(errors="replace").splitlines()[:1])
    default = Settings.for_instrument(kind)
    settings = Settings.from_cnv(processed_cnv)
    if not _header_value(header, "filter_in"):
        settings.filter_s = default.filter_s
    if not _header_value(header, "alignctd_in"):
        settings.align_s = default.align_s
    if not _header_value(header, "binavg_in"):
        settings.skip_scans, settings.bin_dbar = default.skip_scans, default.bin_dbar
    if not _header_value(header, "Derive_in"):
        settings.oxygen_tau = default.oxygen_tau
    first = folder / "1_cnv" / hex_name.replace(".hex", ".cnv")
    if first.exists():                             # sample interval is only in the scan files
        settings.sample_interval = Settings.from_cnv(first).sample_interval
    elif not (_header_value(header, "interval") or "").startswith("seconds"):
        settings.sample_interval = default.sample_interval
    return hex_path, cal_path, derive_xml, settings


def check_cast(binned_cnv: Path | str, folder: Path | str) -> pd.DataFrame:
    """Reprocess one cast from its raw .hex and compare, bin by bin, with SBE's binned file."""
    ref, _ = read_cnv(binned_cnv)
    if ref.empty:
        raise LookupError("SBE's binned file is empty (cast shorter than the skipover)")
    hex_path, cal_path, derive_xml, settings = processing_inputs(binned_cnv, folder)
    _, mine, _ = process_cast(hex_path, cal_path, settings, derive_xmlcon=derive_xml)
    axis = DEPTH if settings.bin_type.startswith("meter") else PRESSURE
    key = lambda df: np.round(df[axis] / settings.bin_dbar).astype(int)
    # Direction: 0 on the way down, 1 after the deepest bin (only when the upcast was binned).
    leg = lambda df: ((np.arange(len(df)) > df[PRESSURE].to_numpy().argmax()).astype(int)
                      if len(df) else np.zeros(0, dtype=int))
    both = ref.assign(_b=key(ref), _leg=leg(ref)).merge(mine.assign(_b=key(mine), _leg=leg(mine)),
                                                        on=["_b", "_leg"], suffixes=("_sbe", "_py"),
                                                        how="outer")
    out = pd.DataFrame({"cast": Path(binned_cnv).stem, "pressure": both[f"{PRESSURE}_sbe"],
                        "nbin_sbe": both.get("nbin_sbe"), "nbin_py": both.get("nbin_py")})
    for name in COMPARE:
        if f"{name}_sbe" in both and f"{name}_py" in both:
            out[name] = both[f"{name}_py"] - both[f"{name}_sbe"]
    return out


def check_folder(folder: Path | str) -> pd.DataFrame:
    """check_cast on every binned file in folder/5_bin; prints a summary and returns every bin."""
    folder = Path(folder)
    results = []
    for f in sorted((folder / "5_bin").glob("*.cnv")):
        try:
            results.append(check_cast(f, folder))
        except LookupError as err:
            print(f"  {f.name}: not compared ({err})")
        except Exception as err:                   # report and carry on with the other casts
            print(f"  {f.name}: FAILED ({type(err).__name__}: {err})")
    if not results:
        print("No casts could be checked.")
        return pd.DataFrame()
    bins = pd.concat(results, ignore_index=True)
    print(f"{folder.name}: {bins['cast'].nunique()} casts, {len(bins)} bins")
    unmatched = bins["nbin_sbe"].isna() | bins["nbin_py"].isna()
    print(f"  bins present in only one of SBE and Python: {unmatched.sum()}")
    same_scans = bins["nbin_sbe"] == bins["nbin_py"]
    for name, tol in COMPARE.items():
        if name not in bins:
            continue
        d = bins.loc[~unmatched, name].abs().dropna()     # NaN: cast lacks this sensor
        if d.empty:
            continue
        print(f"  {name:11s} within ±{tol}: {100 * (d <= tol).mean():5.1f}% of {len(d)} bins;"
              f" 99th pct {d.quantile(0.99):.1e}; max {d.max():.1e}"
              f" (max where scan counts agree {bins.loc[same_scans, name].abs().max():.1e})")
    return bins


def main(argv=None) -> None:
    from importlib.metadata import version
    if version("seabirdscientific") != TESTED_VERSION:
        print(f"WARNING: tested with seabirdscientific {TESTED_VERSION}, found "
              f"{version('seabirdscientific')}. Run 'check' on a known cast first.")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process every FOLDER/hex/*.hex into the stage folders")
    r.add_argument("folder"); r.add_argument("xmlcon")
    r.add_argument("--out", help="where to put the stage folders (default: FOLDER)")
    r.add_argument("--overwrite", action="store_true", help="replace existing .cnv files")
    r.add_argument("--positions", help="CSV of cast,latitude,longitude to use instead of the "
                                       "hex header's")
    a = sub.add_parser("process", help="process one cast with its instrument's default settings")
    a.add_argument("hex"); a.add_argument("xmlcon")
    a.add_argument("--out", help="write the binned profile to this CSV instead of printing it")
    a.add_argument("--lat", type=float, help="latitude, decimal degrees (default: hex header)")
    a.add_argument("--lon", type=float, help="longitude, decimal degrees east (west negative)")
    b = sub.add_parser("check", help="compare with SBE's own processing in an instrument folder")
    b.add_argument("folder"); b.add_argument("--csv")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run_folder(args.folder, args.xmlcon, args.out, overwrite=args.overwrite,
                   positions=args.positions)
    elif args.cmd == "process":
        if (args.lat is None) != (args.lon is None):
            ap.error("give both --lat and --lon, or neither")
        _, binned, header = process_cast(args.hex, args.xmlcon, latitude=args.lat,
                                         longitude=args.lon)
        print(header)
        if args.out:
            binned.to_csv(args.out, index=False)
            print(f"wrote {len(binned)} bins to {args.out}")
        else:
            print(binned.round(4).to_string(index=False))
    else:
        bins = check_folder(args.folder)
        if args.csv and len(bins):
            bins.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
