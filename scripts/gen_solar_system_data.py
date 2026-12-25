#!/usr/bin/env python3
"""Build crates/woxi-data/resources/solar_system.tsv.gz, the planets, dwarf
planets and moons behind AstronomicalData.

Sources (all public domain):
  - JPL Solar System Dynamics: physical parameters of the planets and dwarf
    planets; physical parameters, mean orbital elements and discovery
    circumstances of the planetary satellites
  - NASA NSSDC planetary fact sheet: obliquities
  - NASA Image and Video Library: the pictures, cropped to the body

Output columns (tab separated, one body per line; planets by distance from
the Sun, then dwarf planets, then moons by planet and distance from it):
    class  name  display_name  orbit_center  properties  image
  properties  space separated Name=value pairs in SI units and degrees
  image       base64 JPEG, possibly empty

Usage: uv run --with pillow scripts/gen_solar_system_data.py
"""

import base64
import gzip
import html
import io
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "crates" / "woxi-data" / "resources" / "solar_system.tsv.gz"
JPL = "https://ssd.jpl.nasa.gov/"
FACT_SHEET = "https://nssdc.gsfc.nasa.gov/planetary/factsheet/"
ASSETS = "https://images-api.nasa.gov/asset/"
G = 6.67430e-11
DAY = 86400.0
JULIAN_YEAR = 365.25 * DAY
IMAGE_SIZE = 120

# NASA image ids of pictures that show the whole body on a black background.
IMAGES = {
    "Mercury": "PIA15162", "Venus": "PIA00104", "Earth": "PIA18033",
    "Mars": "PIA00407", "Jupiter": "PIA00343", "Saturn": "PIA11141",
    "Uranus": "PIA18182", "Neptune": "PIA01492", "Pluto": "PIA19952",
    "Moon": "PIA00405", "Phobos": "PIA10368", "Io": "PIA02308",
    "Ganymede": "PIA00716", "Callisto": "PIA03456", "Titan": "PIA14602",
    "Enceladus": "PIA06254", "Mimas": "PIA12570", "Tethys": "PIA18317",
    "Rhea": "PIA07763", "Miranda": "PIA18185", "Triton": "PIA00317",
    "Charon": "PIA19968", "Deimos": "PIA11826", "Europa": "PIA00502",
    "Iapetus": "PIA11690",
}
# The part (left and right edge, as fractions of the width) of a picture
# showing two views of the body side by side.
IMAGE_PARTS = {"Deimos": (0, 0.5), "Europa": (0, 0.5), "Iapetus": (0.52, 1)}


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(request, timeout=60) as r:
        return r.read()


def tables(url):
    """The tables of a page as lists of rows of cell texts."""
    text = fetch(url).decode("utf-8", "replace")
    result = []
    for table in re.findall(r"<table.*?</table>", text, re.S | re.I):
        rows = []
        for row in re.findall(r"<tr.*?(?=<tr|</table>)", table, re.S | re.I):
            cells = re.findall(r"<t[dh].*?(?=<t[dh]|</tr|$)", row, re.S | re.I)
            rows.append([
                " ".join(html.unescape(re.sub(r"<[^>]+>", "", c)).split())
                for c in cells
            ])
        result.append(rows)
    return result


def number(cell):
    """The leading number of a cell such as "0.106 [B] ±0.1", or None."""
    m = re.match(r"[-+]?\d[\d,]*\.?\d*", cell)
    return float(m[0].replace(",", "")) if m else None


def image(name):
    """The body's picture, cropped to the lit disk, as a base64 JPEG."""
    if name not in IMAGES:
        return ""
    items = json.loads(fetch(ASSETS + IMAGES[name]))["collection"]["items"]
    urls = [
        i["href"] for size in ["~medium", "~small", "~orig", "~thumb"]
        for i in items if size in i["href"]
    ]
    url = urllib.parse.quote(urls[0].replace("http:", "https:"), safe=":/~")
    picture = Image.open(io.BytesIO(fetch(url))).convert("RGB")
    if name in IMAGE_PARTS:
        w, h = picture.size
        start, end = IMAGE_PARTS[name]
        picture = picture.crop((int(start * w), 0, int(end * w), h))
    left, top, right, bottom = (
        picture.convert("L").point(lambda v: 255 * (v > 24)).getbbox()
    )
    side = int(max(right - left, bottom - top) * 1.06)
    x, y = (left + right - side) // 2, (top + bottom - side) // 2
    picture = picture.crop((x, y, x + side, y + side))
    picture = picture.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=85, optimize=True)
    return base64.b64encode(out.getvalue()).decode()


def standard_name(name):
    """"S/2003 J 2" is addressed as "S2003J2"."""
    return re.sub(r"[^A-Za-z0-9]", "", name)


def line(cls, name, center, properties):
    pairs = " ".join(
        f"{k}={v:.8g}" for k, v in properties.items() if v is not None
    )
    return "\t".join(
        [cls, standard_name(name), name, center, pairs, image(name)]
    )


def scaled(value, factor):
    return None if value is None else value * factor


def main():
    fact_sheet = {r[0]: r[1:] for r in tables(FACT_SHEET)[0]}
    obliquity = dict(zip(
        (n.capitalize() for n in fact_sheet[""]),
        map(number, fact_sheet["Obliquity to Orbit (degrees)"]),
    ))
    lines = []
    physical = tables(JPL + "planets/phys_par.html")
    for cls, table, mass_unit in [
        ("Planet", physical[0], 1e24), ("DwarfPlanet", physical[1], 1e18),
    ]:
        for row in table[2:]:
            v = [number(c) for c in row]
            lines.append(line(cls, row[0], "Sun", {
                "EquatorialRadius": scaled(v[1], 1e3),
                "Radius": scaled(v[2], 1e3),
                "Mass": scaled(v[3], mass_unit),
                "Density": scaled(v[4], 1e3),
                "RotationPeriod": scaled(v[5], DAY),
                "OrbitPeriod": scaled(v[6], JULIAN_YEAR),
                "AbsoluteMagnitude": v[7],
                "Albedo": v[8],
                "Gravity": v[9],
                "EscapeVelocity": scaled(v[10], 1e3),
                "Obliquity": obliquity.get(row[0]),
            }))

    sizes = {
        row[1]: (number(row[3]), number(row[6]), number(row[9]))
        for row in tables(JPL + "sats/phys_par/")[0][2:]
    }
    years = {"Moon": None}
    for row in tables(JPL + "sats/discovery.html")[0]:
        if len(row) >= 4:
            for name in row[1:3]:
                years.setdefault(standard_name(name), number(row[3]))
    planets = [
        "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune", "Pluto",
    ]
    moons = {}
    for row in tables(JPL + "sats/elem/")[0][1:]:
        # The table spells the provisional "S/2003 J 2" as "S2003_J_2".
        name = re.sub(r"^S(\d{4})_([A-Z])_?(\d+)$", r"S/\1 \2 \3", row[2])
        moons.setdefault(name, row)
    for name, row in sorted(
        moons.items(),
        key=lambda m: (planets.index(m[1][1]), number(m[1][7])),
    ):
        gm, radius, density = sizes.get(name, (None, None, None))
        gm = scaled(gm or None, 1e9)
        radius = scaled(radius or None, 1e3)
        both = gm and radius
        lines.append(line("PlanetaryMoon", name, row[1], {
            "Radius": radius,
            "Mass": scaled(gm, 1 / G),
            "Density": scaled(density or None, 1e3),
            "Gravity": gm / radius**2 if both else None,
            "EscapeVelocity": (2 * gm / radius) ** 0.5 if both else None,
            "SemimajorAxis": scaled(number(row[7]), 1e3),
            "Eccentricity": number(row[8]),
            "Inclination": number(row[11]),
            "OrbitPeriod": scaled(number(row[13]), DAY),
            "DiscoveryYear": years.get(standard_name(name)),
        }))
    text = "\n".join(lines) + "\n"
    OUT.write_bytes(gzip.compress(text.encode(), 9, mtime=0))
    print(f"{len(lines)} bodies, {OUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
