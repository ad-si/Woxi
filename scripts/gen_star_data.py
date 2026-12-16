#!/usr/bin/env python3
"""Build crates/woxi-data/resources/star_data.tsv.gz, the star catalog behind
AstronomicalData's star entities.

Sources:
  - Hipparcos main catalog (ESA 1997, public domain) via NASA HEASARC:
    positions, V magnitudes and HD cross-identifications
  - Yale Bright Star Catalogue, 5th revised ed. (Hoffleit & Warren 1991,
    public domain) via the Harvard TDC: Bayer and Flamsteed designations
  - IAU Catalog of Star Names (IAU-CSN, CC BY 4.0): proper names

Every Hipparcos star brighter than V = 6.5 is kept, plus every fainter star
that carries a proper or Bayer name. Positions are propagated from the
Hipparcos epoch J1991.25 to J2000.0 using the catalog proper motions.

Output columns (tab separated, one star per line, brightest first):
    hip  ra_hours  dec_deg  vmag  names
  names  comma separated, the canonical one first: the proper name, then
         the Bayer ("Iota1Cygni") and Flamsteed ("61Cygni") designations

Usage: uv run scripts/gen_star_data.py
"""

import gzip
import io
import math
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "crates" / "woxi-data" / "resources" / "star_data.tsv.gz"
HIP_URL = (
    "https://heasarc.gsfc.nasa.gov/FTP/heasarc/dbase/tdat_files/"
    "heasarc_hipparcos.tdat.gz"
)
BSC_URL = "http://tdc-www.harvard.edu/catalogs/bsc5.dat.gz"
CSN_URL = "https://www.pas.rochester.edu/~emamajek/WGSN/IAU-CSN.txt"
MAG_LIMIT = 6.5


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(request, timeout=300) as r:
        return r.read()


GREEK = {
    "Alp": "Alpha", "Bet": "Beta", "Gam": "Gamma", "Del": "Delta",
    "Eps": "Epsilon", "Zet": "Zeta", "Eta": "Eta", "The": "Theta",
    "Iot": "Iota", "Kap": "Kappa", "Lam": "Lambda", "Mu": "Mu",
    "Nu": "Nu", "Xi": "Xi", "Omi": "Omicron", "Pi": "Pi", "Rho": "Rho",
    "Sig": "Sigma", "Tau": "Tau", "Ups": "Upsilon", "Phi": "Phi",
    "Chi": "Chi", "Psi": "Psi", "Ome": "Omega",
}

GENITIVE = {
    "And": "Andromedae", "Ant": "Antliae", "Aps": "Apodis", "Aqr": "Aquarii",
    "Aql": "Aquilae", "Ara": "Arae", "Ari": "Arietis", "Aur": "Aurigae",
    "Boo": "Bootis", "Cae": "Caeli", "Cam": "Camelopardalis",
    "Cnc": "Cancri", "CVn": "CanumVenaticorum", "CMa": "CanisMajoris",
    "CMi": "CanisMinoris", "Cap": "Capricorni", "Car": "Carinae",
    "Cas": "Cassiopeiae", "Cen": "Centauri", "Cep": "Cephei", "Cet": "Ceti",
    "Cha": "Chamaeleontis", "Cir": "Circini", "Col": "Columbae",
    "Com": "ComaeBerenices", "CrA": "CoronaeAustralis",
    "CrB": "CoronaeBorealis", "Crv": "Corvi", "Crt": "Crateris",
    "Cru": "Crucis", "Cyg": "Cygni", "Del": "Delphini", "Dor": "Doradus",
    "Dra": "Draconis", "Equ": "Equulei", "Eri": "Eridani", "For": "Fornacis",
    "Gem": "Geminorum", "Gru": "Gruis", "Her": "Herculis", "Hor": "Horologii",
    "Hya": "Hydrae", "Hyi": "Hydri", "Ind": "Indi", "Lac": "Lacertae",
    "Leo": "Leonis", "LMi": "LeonisMinoris", "Lep": "Leporis", "Lib": "Librae",
    "Lup": "Lupi", "Lyn": "Lyncis", "Lyr": "Lyrae", "Men": "Mensae",
    "Mic": "Microscopii", "Mon": "Monocerotis", "Mus": "Muscae",
    "Nor": "Normae", "Oct": "Octantis", "Oph": "Ophiuchi", "Ori": "Orionis",
    "Pav": "Pavonis", "Peg": "Pegasi", "Per": "Persei", "Phe": "Phoenicis",
    "Pic": "Pictoris", "Psc": "Piscium", "PsA": "PiscisAustrini",
    "Pup": "Puppis", "Pyx": "Pyxidis", "Ret": "Reticulii", "Sge": "Sagittae",
    "Sgr": "Sagittarii", "Sco": "Scorpii", "Scl": "Sculptoris", "Sct": "Scuti",
    "Ser": "Serpentis", "Sex": "Sextantis", "Tau": "Tauri",
    "Tel": "Telescopii", "Tri": "Trianguli", "TrA": "TrianguliAustralis",
    "Tuc": "Tucanae", "UMa": "UrsaeMajoris", "UMi": "UrsaeMinoris",
    "Vel": "Velorum", "Vir": "Virginis", "Vol": "Volantis",
    "Vul": "Vulpeculae",
}

# Traditional names used by Mathematica's star data that differ from the
# IAU-adopted spelling, keyed to their Bayer designation (BSC5 form).
TRADITIONAL = {
    "AlGiedi": "Alp2Cap", "Alaraph": "Bet Vir", "Alchibah": "Alp Crv",
    "Alnath": "Bet Tau", "Alphekka": "Alp CrB", "Alrai": "Gam Cep",
    "Alsuhail": "Lam Vel", "Alwaid": "Bet Dra", "Auva": "Del Vir",
    "Baham": "The Peg", "Celbalrai": "Bet Oph", "Chort": "The Leo",
    "Dnoces": "Iot UMa", "Etamin": "Gam Dra", "Giauzar": "Lam Dra",
    "Kaffaljidhm": "Gam Cet", "Maaz": "Eps Aur", "Mirphak": "Alp Per",
    "Navi": "Eps Cas", "Phad": "Gam UMa", "Regor": "Gam2Vel",
    "RigelKentaurusA": "Alp1Cen", "Rukbah": "Del Cas", "Shedir": "Alp Cas",
    "Shelyak": "Bet Lyr", "Sulaphat": "Gam Lyr", "TalithaAustralis": "Kap UMa",
    "TaniaAustralis": "Mu UMa", "TaniaBorealis": "Lam UMa", "Tsih": "Gam Cas",
    "Tyl": "Eps Dra", "YedPrior": "Del Oph", "YedPosterior": "Eps Oph",
    "Zaurac": "Gam Eri", "Zubeneshamali": "Bet Lib", "Arkab": "Bet1Sgr",
    "DenebAlgiedi": "Del Cap", "Alpha1ComaeBerenices": "Alp Com",
    "Gamma1CoronaeAustralis": "Gam CrA", "Iota1Cancri": "Iot Cnc",
}

def main():
    # Hipparcos: hip -> [ra_deg(J2000), dec_deg, vmag, hd]
    stars = {}
    fields = None
    with io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(fetch(HIP_URL)))) as f:
        in_data = False
        for line in f:
            if line.startswith("line[1]"):
                fields = line.split("=", 1)[1].split()
                continue
            if line.startswith("<DATA>"):
                in_data = True
                continue
            if line.startswith("<END>"):
                break
            if not in_data:
                continue
            v = line.rstrip("\n").split("|")
            row = dict(zip(fields, v))
            try:
                hip = int(row["hip_number"])
                ra = float(row["ra"])
                dec = float(row["dec"])
                vmag = float(row["vmag"])
            except ValueError:
                continue
            pmra = float(row["pm_ra"] or 0)
            pmde = float(row["pm_dec"] or 0)
            # Propagate from epoch J1991.25 to J2000.0.
            dt = 8.75
            cosd = math.cos(math.radians(dec))
            if abs(cosd) > 1e-9:
                ra += pmra * dt / 3.6e6 / cosd
            dec += pmde * dt / 3.6e6
            ra %= 360.0
            hd = int(row["hd_id"]) if row["hd_id"].strip() else None
            stars[hip] = [ra, dec, vmag, hd]

    hd_to_hip = {}
    for hip, (_, _, vmag, hd) in stars.items():
        if hd is not None:
            # Keep the brightest HIP entry for a shared HD number.
            if hd not in hd_to_hip or stars[hd_to_hip[hd]][2] > vmag:
                hd_to_hip[hd] = hip

    names = {hip: [] for hip in stars}
    bayer_to_hip = {}
    with io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(fetch(BSC_URL))), encoding="latin-1") as f:
        for line in f:
            line = line.ljust(200)
            hd = line[25:31].strip()
            if not hd:
                continue
            hip = hd_to_hip.get(int(hd))
            if hip is None:
                continue
            flam = line[4:7].strip()
            bayer = line[7:10].strip()
            sup = line[10].strip()
            con = line[11:14].strip()
            if not con:
                continue
            gen = GENITIVE[con]
            if bayer:
                bayer_to_hip[f"{bayer:<3}{sup or ' '}{con}".replace("  ", " ")] = hip
                bayer_to_hip[line[7:14]] = hip
                names[hip].append(f"{GREEK[bayer]}{sup}{gen}")
            if flam:
                names[hip].append(f"{flam}{gen}")

    proper = {}
    with io.StringIO(fetch(CSN_URL).decode("utf-8")) as f:
        for line in f:
            if line.startswith("#") or line.startswith("$") or not line.strip():
                continue
            name = line[:18].strip().replace(" ", "").replace("'", "").replace("-", "")
            toks = line.split()
            if toks[-1] == "*":
                toks = toks[:-1]
            hip = toks[-5]
            if hip.isdigit() and int(hip) in stars:
                proper[name] = int(hip)

    for name, bayer in TRADITIONAL.items():
        hip = bayer_to_hip.get(bayer)
        if hip is None:
            raise SystemExit(f"unresolved traditional name {name} ({bayer})")
        proper[name] = hip

    for name, hip in proper.items():
        if name not in names[hip]:
            names[hip].insert(0, name)

    rows = []
    for hip, (ra, dec, vmag, _) in stars.items():
        if vmag <= MAG_LIMIT or names[hip] and any(
            not n[0].isdigit() for n in names[hip]
        ):
            rows.append((vmag, hip, ra, dec, names[hip]))
    rows.sort()
    with io.TextIOWrapper(
        gzip.GzipFile(OUT, "wb", mtime=0), encoding="utf-8"
    ) as out:
        out.write("# hip\tra_hours\tdec_deg\tvmag\tnames\n")
        for vmag, hip, ra, dec, ns in rows:
            out.write(f"{hip}\t{ra / 15:.6f}\t{dec:.5f}\t{vmag:.2f}\t{','.join(ns)}\n")
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
