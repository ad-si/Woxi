#!/usr/bin/env python3
"""Generate resources/movie_data.tsv.gz from Wikidata (CC0).

The table holds every actor (occupation "actor" or "film actor") linked
from at least MIN_SITELINKS Wikimedia sites, i.e. the actors well known
enough to have an article in many Wikipedias, together with the films
(feature, animated and television films) Wikidata lists them as a cast
member of.

Rows:

    P <tab> canonical name <tab> display name <tab> film ids (comma separated)
    M <tab> film id <tab> title <tab> release year (or empty)

A film id is its Wikidata item number (`Q187423` is `187423`). A canonical
name is the display name camel-cased and folded to ASCII
(`"Helena Bonham Carter"` is `"HelenaBonhamCarter"`), the form Wolfram's
`Entity["Person", …]` names start with.

Usage: python3 scripts/gen_movie_data.py
"""

import csv
import gzip
import io
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "woxi-datagen/0.1 (https://github.com/ad-si/woxi)"
MIN_SITELINKS = 40
OCCUPATIONS = ["Q33999", "Q10800557"]  # actor, film actor
FILM_TYPES = ["Q11424", "Q24869", "Q202866", "Q506240"]
BATCH = 150
# The English label, else the language-neutral "mul" one that Wikidata now
# keeps many names under instead (Meryl Streep has no "en" label).
LABEL = """OPTIONAL {{ {item} rdfs:label ?en. FILTER(LANG(?en) = "en") }}
              OPTIONAL {{ {item} rdfs:label ?mul. FILTER(LANG(?mul) = "mul") }}
              BIND(COALESCE(?en, ?mul) AS ?label) FILTER(BOUND(?label))"""
OUT = Path(__file__).resolve().parent.parent / "resources/movie_data.tsv.gz"


def sparql(query):
    data = urllib.parse.urlencode({"query": query}).encode()
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                ENDPOINT,
                data=data,
                headers={"Accept": "text/csv", "User-Agent": USER_AGENT},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                text = resp.read().decode("utf-8")
            return list(csv.DictReader(io.StringIO(text)))
        except Exception as err:  # noqa: BLE001
            print(f"  retry {attempt + 1}: {err}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("SPARQL query failed repeatedly")


def qid(uri):
    return uri.rsplit("/", 1)[-1]


def canonical(name):
    ascii_name = (
        unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    )
    words = re.split(r"[^A-Za-z0-9]+", ascii_name)
    return "".join(w[:1].upper() + w[1:] for w in words if w)


def clean(text):
    return text.replace("\t", " ").replace("\n", " ").strip()


def fetch_actors():
    actors = {}
    for occ in OCCUPATIONS:
        rows = sparql(
            f"""SELECT ?p ?label ?s WHERE {{
              ?p wdt:P106 wd:{occ}; wikibase:sitelinks ?s.
              FILTER(?s >= {MIN_SITELINKS})
              {LABEL.format(item="?p")}
            }}"""
        )
        for r in rows:
            actors[qid(r["p"])] = (clean(r["label"]), int(r["s"]))
    return actors


def fetch_films(actor_ids):
    films_of = {a: set() for a in actor_ids}
    years = {}
    types = " ".join(f"wd:{t}" for t in FILM_TYPES)
    for i in range(0, len(actor_ids), BATCH):
        values = " ".join(f"wd:{a}" for a in actor_ids[i : i + BATCH])
        rows = sparql(
            f"""SELECT ?p ?film (MIN(YEAR(?date)) AS ?year) WHERE {{
              VALUES ?p {{ {values} }}
              VALUES ?type {{ {types} }}
              ?film wdt:P161 ?p; wdt:P31 ?type.
              OPTIONAL {{ ?film wdt:P577 ?date. }}
            }} GROUP BY ?p ?film"""
        )
        for r in rows:
            film = qid(r["film"])
            films_of[qid(r["p"])].add(film)
            if r["year"]:
                years[film] = int(r["year"])
        print(f"  actors {i + len(values.split())}/{len(actor_ids)}", file=sys.stderr)
    return films_of, years


def fetch_titles(film_ids):
    titles = {}
    for i in range(0, len(film_ids), 400):
        values = " ".join(f"wd:{f}" for f in film_ids[i : i + 400])
        rows = sparql(
            f"""SELECT ?film ?label WHERE {{
              VALUES ?film {{ {values} }}
              {LABEL.format(item="?film")}
            }}"""
        )
        for r in rows:
            titles[qid(r["film"])] = clean(r["label"])
        print(f"  titles {min(i + 400, len(film_ids))}/{len(film_ids)}", file=sys.stderr)
    return titles


def main():
    actors = fetch_actors()
    print(f"{len(actors)} actors", file=sys.stderr)
    # One canonical name per actor: on a clash the better-known one wins.
    by_name = {}
    for a, (label, links) in actors.items():
        name = canonical(label)
        if name and (name not in by_name or by_name[name][2] < links):
            by_name[name] = (a, label, links)
    actor_ids = sorted(a for a, _, _ in by_name.values())
    films_of, years = fetch_films(actor_ids)
    film_ids = sorted({f for fs in films_of.values() for f in fs}, key=lambda f: int(f[1:]))
    titles = fetch_titles(film_ids)

    lines = []
    for name in sorted(by_name):
        a, label, _ = by_name[name]
        films = sorted(
            (f for f in films_of[a] if f in titles), key=lambda f: int(f[1:])
        )
        if films:
            lines.append(f"P\t{name}\t{label}\t{','.join(f[1:] for f in films)}")
    used = {f for line in lines for f in line.split("\t")[3].split(",")}
    for f in film_ids:
        if f[1:] in used:
            lines.append(f"M\t{f[1:]}\t{titles[f]}\t{years.get(f, '')}")
    data = ("\n".join(lines) + "\n").encode("utf-8")
    with gzip.GzipFile(OUT, "wb", compresslevel=9, mtime=0) as out:
        out.write(data)
    print(f"wrote {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
