"""Washington DC: paid-parking geometry from DDOT's own published layers.

Miami was the hard case -- no published on-street geometry, so zones had to be
reverse-engineered from ParkMobile's API and block faces derived from OSM (see
`parkmobile.py`, `blockface.py`). DC is the opposite. DDOT publishes a **Parking
Blockface** layer on DC GIS where every row is one side of one block, carrying:

    MOBILEPAY_ZONE    the ParkMobile zone number printed on the signs
    PTP_POLICY_DESC   meter hours, rate and time limit
    RPP_ZONE          residential permit zone, if any
    PARKING_SPACES    DDOT's own space count
    BLOCK_ADDRESS     e.g. "900 13TH ST NW"
    BLOCK_SIDE        compass side of the street: N, S, E, W

So in DC the zone verdict rests on the city's inventory, not on an inferred
scaffold, and no probing of ParkMobile's payment API is needed.

What the layer does **not** give is where the parking lane is. Measured on
900 13th St NW and 1300 L St NW, the E/W (and N/S) lines of one block are 6 m
apart -- each is drawn ~3 m off the centreline for display, not at the kerb. The
lane band is therefore still the `zonebox` design default, offset towards the
named side, and every box carries ``calibrated=False`` until
`zonebox.calibrate_from_observations` has been run on real fixes. DC streets vary
far more in width than downtown Miami's (L St NW is a multi-lane one-way), so the
calibration matters more here.

The plateless caveat from `zonebox.character` applies with a DC twist: many
metered faces downtown also carry an RPP zone. Whether a permit changes the
verdict on a given face depends on the posted signs, which this data does not
encode -- `rpp_zone` is carried through so an operator can see it.
"""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from carloc.zonebox import CORNER_CLEARANCE_M, LANE_INNER_M, LANE_OUTER_M, ZoneBox

SERVICE = ("https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/"
           "Transportation_Parking_WebMercator/MapServer")
BLOCKFACE_LAYER = 0
PAGE = 2000
"""The service's MaxRecordCount; larger extents are paged."""

CACHE = Path(".cache/dcgis")
USER_AGENT = "carloc/0.1 (parking research; contact via repo)"
DELAY_S = 1.0
"""Pause between requests. The server answers "The service is unavailable" when
hit back-to-back, so this is load management as much as politeness."""

SIDE_LINE_OFFSET_M = 3.0
"""How far DDOT draws each side's line from the street centreline. Measured
(two blocks, both 6 m between sides); used to recover the centreline."""

EARTH_R = 6_378_137.0

_COMPASS = {
    "N": (0.0, 1.0), "S": (0.0, -1.0), "E": (1.0, 0.0), "W": (-1.0, 0.0),
    "NE": (0.7071, 0.7071), "NW": (-0.7071, 0.7071),
    "SE": (0.7071, -0.7071), "SW": (-0.7071, -0.7071),
}


@dataclass(frozen=True)
class Blockface:
    """One side of one DC block, as DDOT records it."""

    block: str
    """Block address, e.g. ``900 13TH ST NW``."""

    side: str
    """Compass side of the street the face is on: N, S, E, W (or a diagonal)."""

    zone: str | None
    """ParkMobile zone number, as on the signs. None where there is no meter."""

    rpp_zone: str | None
    spaces: int | None
    policy: str | None
    """Meter hours, rate and limit, verbatim from DDOT."""

    line: tuple[tuple[float, float], ...]
    """(lon, lat) vertices. Display line ~3 m off the centreline, not the kerb."""

    @property
    def street(self) -> str:
        """``13TH ST NW`` from ``900 13TH ST NW``."""
        number, _, rest = self.block.partition(" ")
        return rest if number.isdigit() else self.block

    @property
    def metered(self) -> bool:
        return bool(self.zone) and bool(self.policy)


# --------------------------------------------------------------------------
# fetch
# --------------------------------------------------------------------------

def _get(url: str, retries: int = 4) -> dict:
    """GET JSON, retrying the server's intermittent "service is unavailable"."""
    last = ""
    for attempt in range(retries):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                body = response.read().decode("utf-8", "replace")
            return json.loads(body)
        except (OSError, json.JSONDecodeError) as error:
            last = str(error)[:200]
            time.sleep(DELAY_S * (2 ** attempt))
    raise RuntimeError(f"DC GIS unavailable after {retries} tries: {last}")


def _query(layer: int, params: dict) -> list[dict]:
    """All GeoJSON features for a query, paged past MaxRecordCount."""
    features: list[dict] = []
    offset = 0
    while True:
        page = dict(params, outFields="*", outSR=4326, f="geojson",
                    resultOffset=offset, resultRecordCount=PAGE)
        url = f"{SERVICE}/{layer}/query?{urllib.parse.urlencode(page)}"
        batch = _get(url).get("features") or []
        features.extend(batch)
        if len(batch) < PAGE:
            return features
        offset += PAGE
        time.sleep(DELAY_S)


def fetch_blockfaces(west: float, south: float, east: float, north: float,
                     use_cache: bool = True) -> list[Blockface]:
    """Every DDOT block face intersecting a lon/lat box. Cached on disk."""
    key = f"{BLOCKFACE_LAYER}_{west:.5f}_{south:.5f}_{east:.5f}_{north:.5f}.json"
    path = CACHE / key
    if use_cache and path.exists():
        return parse(json.loads(path.read_text()))
    features = _query(BLOCKFACE_LAYER, {
        "where": "1=1",
        "geometry": f"{west},{south},{east},{north}",
        "geometryType": "esriGeometryEnvelope", "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
    })
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(features))
    return parse(features)


def fetch_zone(code: str) -> list[Blockface]:
    """Every block face carrying one ParkMobile zone number."""
    if not str(code).isdigit():
        raise ValueError(f"zone code must be numeric, got {code!r}")
    return parse(_query(BLOCKFACE_LAYER, {"where": f"MOBILEPAY_ZONE='{code}'"}))


def _line(geometry: dict | None) -> tuple[tuple[float, float], ...]:
    """LineString coordinates; for a MultiLineString, the longest part."""
    if not geometry:
        return ()
    coords = geometry.get("coordinates") or []
    if geometry.get("type") == "MultiLineString":
        coords = max(coords, key=len, default=[])
    return tuple((float(p[0]), float(p[1])) for p in coords)


def parse(features: list[dict]) -> list[Blockface]:
    """GeoJSON features from the blockface layer -> Blockface records."""
    out: list[Blockface] = []
    for feature in features:
        props = feature.get("properties") or {}
        line = _line(feature.get("geometry"))
        if len(line) < 2:
            continue
        spaces = props.get("PARKING_SPACES")
        out.append(Blockface(
            block=(props.get("BLOCK_ADDRESS") or "").strip(),
            side=(props.get("BLOCK_SIDE") or "").strip().upper(),
            zone=props.get("MOBILEPAY_ZONE") or None,
            rpp_zone=props.get("RPP_ZONE") or None,
            spaces=int(spaces) if spaces is not None else None,
            policy=props.get("PTP_POLICY_DESC") or None,
            line=line,
        ))
    return out


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------

def _frame(lat0: float) -> tuple[float, float]:
    """Metres per degree (lon, lat) at a latitude."""
    my = (math.pi / 180) * EARTH_R
    return my * math.cos(math.radians(lat0)), my


def to_zoneboxes(faces: list[Blockface], inner_m: float = LANE_INNER_M,
                 outer_m: float = LANE_OUTER_M,
                 metered_only: bool = True) -> list[ZoneBox]:
    """Block faces -> parking-lane polygons, on the side DDOT names.

    Unlike `zonebox.build`, the side is known, so only one box is made per face
    and the "box on a side with no parking" error does not arise. The lane band
    (``inner_m``..``outer_m`` from the centreline) is still assumed.
    """
    boxes: list[ZoneBox] = []
    for face in faces:
        if metered_only and not face.metered:
            continue
        outward = _COMPASS.get(face.side)
        if outward is None:
            continue
        (lon0, lat0), (lon1, lat1) = face.line[0], face.line[-1]
        mx, my = _frame((lat0 + lat1) / 2)
        p0 = (lon0 * mx, lat0 * my)
        p1 = (lon1 * mx, lat1 * my)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy)
        if length < 2 * CORNER_CLEARANCE_M + 4.0:
            continue
        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux
        if nx * outward[0] + ny * outward[1] < 0:
            nx, ny = -nx, -ny

        # Back to the centreline, then trim the corners.
        sx = p0[0] + ux * CORNER_CLEARANCE_M - nx * SIDE_LINE_OFFSET_M
        sy = p0[1] + uy * CORNER_CLEARANCE_M - ny * SIDE_LINE_OFFSET_M
        ex = p1[0] - ux * CORNER_CLEARANCE_M - nx * SIDE_LINE_OFFSET_M
        ey = p1[1] - uy * CORNER_CLEARANCE_M - ny * SIDE_LINE_OFFSET_M
        usable = length - 2 * CORNER_CLEARANCE_M

        corners = [(sx + nx * inner_m, sy + ny * inner_m),
                   (ex + nx * inner_m, ey + ny * inner_m),
                   (ex + nx * outer_m, ey + ny * outer_m),
                   (sx + nx * outer_m, sy + ny * outer_m)]
        polygon = [(x / mx, y / my) for x, y in corners]
        polygon.append(polygon[0])
        boxes.append(ZoneBox(
            box_id=f"dc:{face.block}:{face.side}",
            zone=face.zone or "", street=face.street, side=face.side,
            polygon=polygon, length_m=round(usable, 1), width_m=outer_m - inner_m,
            spaces=face.spaces if face.spaces is not None else int(usable // 6.7),
        ))
    return boxes


def _nearest_on(point: tuple[float, float], lines, mx: float, my: float
                ) -> tuple[float, tuple[float, float]]:
    """Closest point on any of ``lines`` to ``point``, and its distance in metres."""
    px, py = point[0] * mx, point[1] * my
    best = (float("inf"), point)
    for line in lines:
        for (ax, ay), (bx, by) in zip(line, line[1:], strict=False):
            ax, ay, bx, by = ax * mx, ay * my, bx * mx, by * my
            dx, dy = bx - ax, by - ay
            length2 = dx * dx + dy * dy or 1e-9
            t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length2))
            qx, qy = ax + t * dx, ay + t * dy
            distance = math.hypot(px - qx, py - qy)
            if distance < best[0]:
                best = (distance, (qx / mx, qy / my))
    return best


def intersection(faces: list[Blockface], street_a: str, street_b: str,
                 max_gap_m: float = 40.0) -> tuple[float, float, float] | None:
    """Where two named streets cross, from DDOT's block-face lines.

    For anchoring a drive: read two street-name blades in the video, look the
    crossing up here, and pass ``(t, lat, lon)`` to `Trajectory.from_anchors`.
    Returns ``(lat, lon, gap_m)`` -- ``gap_m`` is the smallest end-to-line
    distance, a rough sigma for the anchor -- or None if the streets do not come
    within ``max_gap_m`` of each other in the fetched faces.

    Each street's face *ends* are matched against the other street's whole
    *line*, not its ends: a minor street can meet a major one mid-block (DDOT's
    17th St NW blocks run Q to R, so Corcoran has no 17th St face ending at it).
    """
    a_name, b_name = street_a.strip().upper(), street_b.strip().upper()
    a_lines = [f.line for f in faces if f.street == a_name]
    b_lines = [f.line for f in faces if f.street == b_name]
    if not a_lines or not b_lines:
        return None
    mx, my = _frame(a_lines[0][0][1])
    hits = []
    for ends, others in (([(ln[0], ln[-1]) for ln in a_lines], b_lines),
                         ([(ln[0], ln[-1]) for ln in b_lines], a_lines)):
        for end in (p for pair in ends for p in pair):
            gap, foot = _nearest_on(end, others, mx, my)
            if gap <= max_gap_m:
                hits.append((gap, ((end[0] + foot[0]) / 2, (end[1] + foot[1]) / 2)))
    if not hits:
        return None
    # Each hit is one corner of the crossing; the corners are symmetric about
    # its middle, so their mean is the middle.
    gap = min(h[0] for h in hits)
    lon = sum(h[1][0] for h in hits) / len(hits)
    lat = sum(h[1][1] for h in hits) / len(hits)
    return lat, lon, gap
