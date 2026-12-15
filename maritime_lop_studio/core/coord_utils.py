import re
from typing import Any, Dict, Optional, Tuple


def is_template_placeholder_position(text: str) -> bool:
    """Return True if text is an untouched blank template placeholder (with ____ or N/S or E/W)."""
    s = (text or "").strip()
    if not s:
        return True
    low = s.lower()
    if "____" in s or "___" in s or "n/s" in low or "e/w" in low:
        return True
    if low in ("on", "at position", "position", "lat / long position", "at position on"):
        return True
    return False


def strip_position_wrappers(text: str) -> str:
    """Strip surrounding NOR/LOP wrapper phrases like 'at position ... on' to get bare coordinates/place."""
    s = (text or "").strip()
    s = re.sub(r"^\s*at\s+position\s+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+on\s*$", "", s, flags=re.IGNORECASE)
    return s.strip()


def _clamp_coord_parts(deg: int, minutes: float, axis: str) -> Tuple[int, float]:
    max_deg = 90 if axis == "lat" else 180
    d = max(0, min(max_deg, int(deg)))
    m = max(0.0, float(minutes))
    if m >= 60.0:
        extra_d = int(m // 60)
        d = min(max_deg, d + extra_d)
        m = m % 60.0
    if d == max_deg:
        m = 0.0
    return d, round(m, 2)


def format_minutes_str(minutes: float) -> str:
    """Format minutes cleanly as 00.0 (or 00.00 if second decimal place is non-zero)."""
    m = max(0.0, min(59.99, round(float(minutes), 2)))
    s2 = f"{m:05.2f}"
    if s2.endswith("0"):
        return f"{m:04.1f}"
    return s2


def format_single_coord(
    deg: int,
    minutes: float,
    hemi: str,
    axis: str = "lat",
    style: str = "maritime",
) -> str:
    """
    Format a single Latitude or Longitude coordinate cleanly.
    - style='maritime' (default NOR/LOP): 23°12.4' N  /  036°24.8' E
    - style='compact':                    23-12.4N    /  036-24.8E
    """
    d, m = _clamp_coord_parts(deg, minutes, axis)
    h = (hemi or ("N" if axis == "lat" else "E")).strip().upper()
    if axis == "lat" and h not in ("N", "S"):
        h = "N"
    if axis == "lon" and h not in ("E", "W"):
        h = "E"
    d_str = f"{d:02d}" if axis == "lat" else f"{d:03d}"
    m_str = format_minutes_str(m)
    if style == "compact":
        return f"{d_str}-{m_str}{h}"
    return f"{d_str}°{m_str}' {h}"


def format_lat_long(
    lat_deg: int,
    lat_min: float,
    lat_hemi: str,
    lon_deg: int,
    lon_min: float,
    lon_hemi: str,
    style: str = "maritime",
) -> str:
    """
    Format full Lat/Long pair cleanly.
    - style='maritime' (default NOR/LOP): Lat. 23°12.4' N, Long. 036°24.8' E
    - style='compact':                    LAT 23-12.4N LONG 036-24.8E
    """
    lat_s = format_single_coord(lat_deg, lat_min, lat_hemi, axis="lat", style=style)
    lon_s = format_single_coord(lon_deg, lon_min, lon_hemi, axis="lon", style=style)
    if style == "compact":
        return f"LAT {lat_s} LONG {lon_s}"
    return f"Lat. {lat_s}, Long. {lon_s}"


def parse_single_coord(text: str, axis: str = "lat") -> Optional[Tuple[int, float, str]]:
    """
    Parse a single Latitude or Longitude string in any common maritime format:
    - 23°12.4' N  /  23° 12.45' S  /  036°24.8' E
    - 23-12.4N    /  036-24.8E
    - 23 12.4 N   /  107 04.2 E
    - 23°12'24"N  (DMS -> Degrees & Decimal Minutes)
    - -23.2067    (Signed Decimal Degrees -> Degrees & Decimal Minutes)
    - 2312.4N     (Compact NMEA/ECDIS DDMM.M format)
    Returns (deg: int, minutes: float, hemi: str) or None.
    """
    if is_template_placeholder_position(text):
        return None
    s = (text or "").strip()
    s = re.sub(r"^(?:lat(?:itude)?|long(?:itude)?|lon)\.?\s*:?\s*", "", s, flags=re.IGNORECASE).strip()
    s = s.replace("º", "°").replace("′", "'").replace("’", "'").replace("″", '"').replace("”", '"')

    valid_h = ("N", "S") if axis == "lat" else ("E", "W")
    h_pat = r"[NS]" if axis == "lat" else r"[EW]"

    # 1. DMS: 23° 12' 24.5" N  or  N 23° 12' 24"
    m_dms = re.search(
        rf"(?:(?P<h1>{h_pat})\s*)?(?P<d>\d{{1,3}})\s*[°\-\s]\s*(?P<m>\d{{1,2}})\s*['\-\s]\s*(?P<s>\d{{1,2}}(?:\.\d+)?)\s*\"?\s*(?P<h2>{h_pat})?",
        s,
        flags=re.IGNORECASE,
    )
    if m_dms and (m_dms.group("h1") or m_dms.group("h2")):
        h = (m_dms.group("h1") or m_dms.group("h2")).upper()
        d = int(m_dms.group("d"))
        mins = float(m_dms.group("m")) + float(m_dms.group("s")) / 60.0
        d, mins = _clamp_coord_parts(d, mins, axis)
        return d, mins, h

    # 2. Degrees & Decimal Minutes: 23°12.4' N  /  23-12.4N  /  N 23 12.4
    m_dm = re.search(
        rf"(?:(?P<h1>{h_pat})\s*)?(?P<d>\d{{1,3}})\s*[°\-\s:]\s*(?P<m>\d{{1,2}}(?:\.\d+)?)\s*'?\s*(?P<h2>{h_pat})?",
        s,
        flags=re.IGNORECASE,
    )
    if m_dm and (m_dm.group("h1") or m_dm.group("h2")):
        h = (m_dm.group("h1") or m_dm.group("h2")).upper()
        d = int(m_dm.group("d"))
        mins = float(m_dm.group("m"))
        d, mins = _clamp_coord_parts(d, mins, axis)
        return d, mins, h

    # 3. Compact NMEA/AIS DDMM.mH or DDDMM.mH (e.g. 2312.4N or 03624.8E)
    m_nmea = re.fullmatch(rf"(?P<num>\d{{4,5}}(?:\.\d+)?)\s*(?P<h>{h_pat})", s, flags=re.IGNORECASE)
    if m_nmea:
        raw_num = m_nmea.group("num")
        h = m_nmea.group("h").upper()
        int_part = raw_num.split(".")[0]
        if len(int_part) >= 4:
            d = int(int_part[:-2])
            mins = float(raw_num[len(int_part) - 2:])
            d, mins = _clamp_coord_parts(d, mins, axis)
            return d, mins, h

    # 4. Degrees with decimal + hemisphere: 23.2067° N or 23.2067N
    m_dec_h = re.search(rf"(?P<val>\d{{1,3}}(?:\.\d+)?)\s*°?\s*(?P<h>{h_pat})\b", s, flags=re.IGNORECASE)
    if m_dec_h:
        val = float(m_dec_h.group("val"))
        h = m_dec_h.group("h").upper()
        d = int(val)
        mins = (val - d) * 60.0
        d, mins = _clamp_coord_parts(d, mins, axis)
        return d, mins, h

    # 5. Pure signed decimal degrees: -23.2067 or +107.075
    m_signed = re.fullmatch(r"(?P<sign>[+\-]?)(?P<val>\d{1,3}(?:\.\d+)?)°?", s)
    if m_signed:
        val = float(m_signed.group("val"))
        max_deg = 90.0 if axis == "lat" else 180.0
        if val <= max_deg:
            neg = m_signed.group("sign") == "-"
            h = valid_h[1] if neg else valid_h[0]
            d = int(val)
            mins = (val - d) * 60.0
            d, mins = _clamp_coord_parts(d, mins, axis)
            return d, mins, h

    return None


def parse_lat_long(text: str) -> Optional[Dict[str, Any]]:
    """
    Parse a full Lat/Long coordinate string from ANY maritime, ECDIS, AIS, or Google Maps format:
    - Lat. 23°12.4' N, Long. 036°24.8' E
    - at position Lat. 23°12.4' N, Long. 036°24.8' E on
    - LAT 23-12.0N LONG 036-24.8E
    - 10°22'30"N, 107°04'12"E
    - 10.3750, 107.0750   or   -23.9608, -46.3336
    Returns dict: {lat_deg, lat_min, lat_hemi, lon_deg, lon_min, lon_hemi} or None.
    """
    if is_template_placeholder_position(text):
        return None
    s = strip_position_wrappers(text)
    s = s.replace("º", "°").replace("′", "'").replace("’", "'").replace("″", '"').replace("”", '"')

    # Strategy 1: Explicit split around Long / Lon keyword
    m_split = re.split(r"[,;/|\s]+(?=(?:long(?:itude)?|lon)\b)", s, maxsplit=1, flags=re.IGNORECASE)
    if len(m_split) == 2:
        p_lat = parse_single_coord(m_split[0], axis="lat")
        p_lon = parse_single_coord(m_split[1], axis="lon")
        if p_lat and p_lon:
            return {
                "lat_deg": p_lat[0], "lat_min": p_lat[1], "lat_hemi": p_lat[2],
                "lon_deg": p_lon[0], "lon_min": p_lon[1], "lon_hemi": p_lon[2],
            }

    # Strategy 2: Two parts separated around N/S marker
    m_ns = re.search(r"([NS])\b", s, flags=re.IGNORECASE)
    if m_ns:
        idx_end = m_ns.end()
        left_part = s[:idx_end].strip(" ,;/|")
        right_part = s[idx_end:].strip(" ,;/|")
        p_lat = parse_single_coord(left_part, axis="lat")
        p_lon = parse_single_coord(right_part, axis="lon")
        if p_lat and p_lon:
            return {
                "lat_deg": p_lat[0], "lat_min": p_lat[1], "lat_hemi": p_lat[2],
                "lon_deg": p_lon[0], "lon_min": p_lon[1], "lon_hemi": p_lon[2],
            }

    # Strategy 3: Decimal degrees pair (e.g. Google Maps / AIS: "10.3750, 107.0750" or "-23.9608 -46.3336")
    m_dec_pair = re.fullmatch(
        r"\s*([+\-]?\d{1,2}(?:\.\d+)?)°?\s*[,;/\s]+\s*([+\-]?\d{1,3}(?:\.\d+)?)°?\s*",
        s,
    )
    if m_dec_pair:
        p_lat = parse_single_coord(m_dec_pair.group(1), axis="lat")
        p_lon = parse_single_coord(m_dec_pair.group(2), axis="lon")
        if p_lat and p_lon:
            return {
                "lat_deg": p_lat[0], "lat_min": p_lat[1], "lat_hemi": p_lat[2],
                "lon_deg": p_lon[0], "lon_min": p_lon[1], "lon_hemi": p_lon[2],
            }

    return None
