"""DC adaptation: DDOT blockfaces -> lane boxes, offline.

Fixtures are shaped like the live layer's GeoJSON (900 13th St NW and 1300 L St
NW, whose side lines sit 3 m either side of the centreline).
"""

import math

from carloc.dcgis import Blockface, intersection, parse, to_zoneboxes
from carloc.zonebox import Verdict, _mean_lat, classify

LAT = 38.9019
MY = (math.pi / 180) * 6_378_137.0
MX = MY * math.cos(math.radians(LAT))
CENTRE_LON = -77.029626  # 13th St NW
L_ST_LAT = 38.903745     # L St NW


def _feature(block, side, line, zone="21166", policy="07:00AM-06:30PM Mon-Sat $2.30 120",
             rpp="2", spaces=9):
    return {"type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [list(p) for p in line]},
            "properties": {"BLOCK_ADDRESS": block, "BLOCK_SIDE": side,
                           "MOBILEPAY_ZONE": zone, "PTP_POLICY_DESC": policy,
                           "RPP_ZONE": rpp, "PARKING_SPACES": spaces}}


def _thirteenth(side, **kw):
    lon = CENTRE_LON + (3.0 if side == "E" else -3.0) / MX
    return _feature("900 13TH ST NW", side, [(lon, 38.90133), (lon, 38.90370)], **kw)


def _l_street(side, block="1300 L ST NW", west=-77.0322, east=-77.02970):
    lat = L_ST_LAT + (3.0 if side == "N" else -3.0) / MY
    return _feature(block, side, [(west, lat), (east, lat)])


def test_parse_reads_ddot_fields():
    (face,) = parse([_thirteenth("W")])
    assert face.street == "13TH ST NW"
    assert face.side == "W" and face.zone == "21166" and face.rpp_zone == "2"
    assert face.spaces == 9 and face.metered


def test_unmetered_face_gets_no_box():
    faces = parse([_thirteenth("E", zone=None, policy=None)])
    assert not faces[0].metered
    assert to_zoneboxes(faces) == []
    assert len(to_zoneboxes(faces, metered_only=False)) == 1


def test_box_sits_in_the_lane_on_the_named_side():
    # Line digitised south->north and north->south must give the same side.
    forward = parse([_thirteenth("W")])[0]
    reverse = Blockface(**{**forward.__dict__, "line": forward.line[::-1]})
    for face in (forward, reverse):
        (box,) = to_zoneboxes([face])
        lons = [p[0] for p in box.polygon[:4]]
        offsets = sorted((lon - CENTRE_LON) * MX for lon in lons)
        # West of the centreline, spanning the assumed 3.3-5.9 m band.
        assert math.isclose(offsets[0], -5.9, abs_tol=0.05)
        assert math.isclose(offsets[-1], -3.3, abs_tol=0.05)
        assert box.zone == "21166" and box.spaces == 9 and not box.calibrated


def test_verdicts_against_a_dc_box():
    (box,) = to_zoneboxes(parse([_thirteenth("E")]))
    mid_lat = 38.9025
    in_lane = CENTRE_LON + 4.6 / MX
    travel_lane = CENTRE_LON + 1.0 / MX
    assert classify(box, mid_lat, in_lane, sigma_m=0.5)[0] is Verdict.INSIDE
    assert classify(box, mid_lat, travel_lane, sigma_m=0.5)[0] is Verdict.OUTSIDE


def test_intersection_is_the_middle_of_the_crossing():
    east = {"block": "1200 L ST NW", "west": -77.02955, "east": -77.0280}
    faces = parse([_thirteenth("E"), _thirteenth("W"), _l_street("N"), _l_street("S"),
                   _l_street("N", **east), _l_street("S", **east)])
    lat, lon, gap = intersection(faces, "13th st nw", "L ST NW")
    assert abs((lon - CENTRE_LON) * MX) < 2.0
    assert abs((lat - L_ST_LAT) * MY) < 6.0
    assert gap < 10.0
    assert intersection(faces, "13TH ST NW", "K ST NW") is None


def test_reference_latitude_follows_the_data():
    ways = [{"geometry": [{"lat": 38.90, "lon": -77.03}, {"lat": 38.91, "lon": -77.03}]}]
    assert math.isclose(_mean_lat(ways), 38.905)


def test_right_side_box_centre_is_inside():
    """Regression: `build()` winds right-side boxes clockwise, and `classify`
    used to call a car at their exact centre OUTSIDE."""
    from types import SimpleNamespace

    from carloc.zonebox import build

    ways = [{"id": 1, "tags": {"name": "Test St"},
             "geometry": [{"lat": 25.7700, "lon": -80.19}, {"lat": 25.7710, "lon": -80.19}]}]
    zones = [SimpleNamespace(signage_code="40703", points=[(-80.19, 25.7705)])]
    for box in build(ways, zones):
        lon, lat = box.centre
        assert classify(box, lat, lon, sigma_m=0.3)[0] is Verdict.INSIDE, box.side


def test_intersection_mid_block():
    """A minor street meeting a major one mid-block, where the major street has
    no face ending at the crossing (Corcoran St at 17th St NW)."""
    corcoran_lat, seventeenth_lon = 38.911877, -77.038487
    faces = parse([
        _feature("1600 17TH ST NW", side, [(seventeenth_lon + d / MX, 38.911133),
                                          (seventeenth_lon + d / MX, 38.912618)])
        for side, d in (("E", 3.0), ("W", -3.0))
    ] + [
        _feature(block, side, [(lon0, corcoran_lat + d / MY), (lon1, corcoran_lat + d / MY)])
        for block, lon0, lon1 in (("1600 CORCORAN ST NW", -77.036517, -77.038486),
                                  ("1700 CORCORAN ST NW", -77.038486, -77.041356))
        for side, d in (("N", 3.0), ("S", -3.0))
    ])
    lat, lon, _ = intersection(faces, "CORCORAN ST NW", "17TH ST NW")
    assert abs((lon - seventeenth_lon) * MX) < 2.0
    assert abs((lat - corcoran_lat) * MY) < 2.0
