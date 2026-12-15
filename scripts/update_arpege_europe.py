#!/usr/bin/env python3
"""Grilles Europe ARPEGE 0,25° (Météo-France) pour les cartes des isobares du site.

Produit, au même format que les cartes Europe du pipeline GFS (dépôt GFS, branche ``data-europe``), des grilles numériques
compactes « CEV1 » sur le cadre -45° à 41° de longitude, 28° à 61° N :

- ``pression`` : pression réduite au niveau de la mer (hPa), champ PRMSL du paquet SP1 (pas une estimation) ;
- ``temperature`` : température à 2 m (°C) ;
- ``pluie_1h`` : pluie tombée depuis l'échéance précédente (mm), d'après le cumul depuis le début du run.

Échéances : toutes les 3 h jusqu'à +102 h. Les données viennent des paquets SP1 ouverts de data.gouv.fr (licence ouverte 2.0),
déjà utilisés par le pipeline France (update_arpege_france.py).

Format CEV1 (gzip) : en-tête ``<4sHHff`` (« CEV1 », largeur, hauteur, minimum, maximum), puis largeur × hauteur
entiers 16 bits petit-boutistes, ligne 0 au nord, lignes régulières en ordonnée Web Mercator, colonnes régulières en
longitude ; 65535 = valeur manquante. Valeur = minimum + q / 65534 × (maximum − minimum).
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import re
import struct
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests
from eccodes import codes_get, codes_get_long, codes_get_values, codes_grib_new_from_file, codes_release

LOGGER = logging.getLogger("arpege.europe")
USER_AGENT = "alertes-meteo.com/arpege-europe/1.0.0"
DATASET_API = "https://www.data.gouv.fr/api/1/datasets/paquets-arpege-resolution-0-25deg/"
DEFAULT_CURRENT_INDEX_URL = "https://raw.githubusercontent.com/meteofrance66/ARPEGE-0.25/data-europe/maps-europe/index.json"
RESOURCE_RE = re.compile(r"^arpege__025__SP1__(?P<start>\d{3})H(?P<end>\d{3})H__(?P<run>.+)\.grib2$", re.IGNORECASE)

BOUNDS = {"south": 28.0, "west": -45.0, "north": 61.0, "east": 41.0}
STEP = 0.25
WIDTH = round((BOUNDS["east"] - BOUNDS["west"]) / STEP) + 1
MAX_HOURS = 102
MIN_HOURS = 72
LEADS = list(range(0, MAX_HOURS + 1, 3))


def merc(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


Y_NORTH = float(merc(BOUNDS["north"]))
Y_SOUTH = float(merc(BOUNDS["south"]))
HEIGHT = round((Y_NORTH - Y_SOUTH) / math.radians(STEP)) + 1
ROW_LATS = np.degrees(2 * np.arctan(np.exp(np.linspace(Y_NORTH, Y_SOUTH, HEIGHT))) - np.pi / 2)
# Cadre en lignes sud → nord et colonnes ouest → est, pas de 0,25°.
TARGET_LATS = BOUNDS["south"] + STEP * np.arange(round((BOUNDS["north"] - BOUNDS["south"]) / STEP) + 1)
TARGET_LONS = BOUNDS["west"] + STEP * np.arange(WIDTH)


def iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def covers(spans: list[tuple[int, int]], upto: int) -> bool:
    covered = -1
    for start, end in sorted(spans):
        if start > covered + 1:
            break
        covered = max(covered, end)
    return covered >= upto


def list_runs(session: requests.Session) -> dict[str, dict[tuple[int, int], dict]]:
    response = session.get(DATASET_API, params={"_": int(time.time())}, headers={"Cache-Control": "no-cache"}, timeout=(15, 90))
    response.raise_for_status()
    runs: dict[str, dict[tuple[int, int], dict]] = {}
    for item in response.json().get("resources") or []:
        match = RESOURCE_RE.match(str(item.get("title") or ""))
        if match:
            runs.setdefault(match.group("run"), {})[int(match.group("start")), int(match.group("end"))] = item
    return runs


def current_run(url: str) -> tuple[str | None, int]:
    try:
        response = requests.get(url, timeout=(10, 30))
        if response.status_code != 200:
            return None, -1
        data = response.json()
        return data.get("run_time"), max((s["lead_hour"] for s in data.get("steps", [])), default=-1)
    except (requests.RequestException, ValueError):
        return None, -1


def select_run(session: requests.Session, current_index_url: str, force: bool):
    runs = list_runs(session)
    published_run, published_hours = current_run(current_index_url)
    for run_text in sorted(runs, reverse=True):
        spans = list(runs[run_text])
        hours = MAX_HOURS if covers(spans, MAX_HOURS) else max((e for _, e in spans if covers(spans, e)), default=-1)
        if hours < MIN_HOURS:
            LOGGER.info("Run %s : +%s h seulement, trop tôt", run_text, hours)
            continue
        if not force and published_run == run_text and published_hours >= min(hours, MAX_HOURS) - 3:
            LOGGER.info("Run %s déjà publié jusqu'à +%s h : rien à faire", run_text, published_hours)
            return None
        return run_text, runs[run_text], min(hours, MAX_HOURS)
    return None


def download(session: requests.Session, item: dict, destination: Path) -> None:
    last: Exception | None = None
    for attempt in range(1, 4):
        try:
            with session.get(item["url"], stream=True, timeout=(20, 180), headers={"User-Agent": USER_AGENT}) as response:
                response.raise_for_status()
                with destination.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=2 * 1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            expected = int(item.get("filesize") or 0)
            if expected and destination.stat().st_size != expected:
                raise RuntimeError(f"Taille inattendue : {destination.stat().st_size} au lieu de {expected}")
            return
        except (requests.RequestException, OSError, RuntimeError) as error:
            last = error
            destination.unlink(missing_ok=True)
            LOGGER.warning("Téléchargement à retenter (%s/3) : %s", attempt, error)
            time.sleep(5 * attempt)
    assert last is not None
    raise last


def crop(gid: int) -> np.ndarray:
    """Champ du message sur le cadre Europe (lignes sud → nord, colonnes ouest → est, pas 0,25°)."""
    ni, nj = codes_get(gid, "Ni"), codes_get(gid, "Nj")
    values = np.asarray(codes_get_values(gid), dtype=np.float64).reshape(nj, ni)
    missing = codes_get(gid, "missingValue")
    values = np.where((values == missing) | (np.abs(values) > 1e20), np.nan, values)
    lat_first = codes_get(gid, "latitudeOfFirstGridPointInDegrees")
    lat_last = codes_get(gid, "latitudeOfLastGridPointInDegrees")
    lon_first = codes_get(gid, "longitudeOfFirstGridPointInDegrees")
    lon_last = codes_get(gid, "longitudeOfLastGridPointInDegrees")
    lats = np.linspace(lat_first, lat_last, nj)
    lons = np.linspace(lon_first, lon_last, ni)
    rows = np.rint((TARGET_LATS - lats[0]) / ((lats[-1] - lats[0]) / (nj - 1))).astype(int)
    step_lon = (lons[-1] - lons[0]) / (ni - 1)
    columns = np.rint((((TARGET_LONS - lon_first) % 360.0)) / step_lon).astype(int) % ni
    if rows.min() < 0 or rows.max() >= nj:
        raise RuntimeError(f"Latitudes hors de la grille ARPEGE ({lat_first} à {lat_last})")
    return values[np.ix_(rows, columns)]


def read_message(gid: int) -> tuple[str, int, int] | None:
    """(champ, début de période, échéance) du message, None s'il ne sert pas."""
    # Entiers explicites : « typeOfFirstFixedSurface » renvoie sinon une abréviation (« sfc »).
    discipline = codes_get_long(gid, "discipline")
    category = codes_get_long(gid, "parameterCategory")
    number = codes_get_long(gid, "parameterNumber")
    surface = codes_get_long(gid, "typeOfFirstFixedSurface")
    end = int(codes_get(gid, "endStep"))
    start = int(codes_get(gid, "startStep"))
    if (discipline, category, number, surface) == (0, 3, 1, 101):
        return "pression", start, end
    if (discipline, category, number, surface) == (0, 0, 0, 103) and codes_get_long(gid, "level") == 2:
        return "temperature", start, end
    if (discipline, category, number) == (0, 1, 52) and surface == 1:
        return "pluie_cumul", start, end
    return None


def describe(gid: int) -> str:
    keys = ("discipline", "parameterCategory", "parameterNumber", "typeOfFirstFixedSurface", "level", "startStep", "endStep", "shortName")
    out = []
    for key in keys:
        try:
            out.append(str(codes_get(gid, key)))
        except Exception as error:  # noqa: BLE001
            out.append(f"?{type(error).__name__}")
    return "/".join(out)


def to_mercator(values: np.ndarray) -> np.ndarray:
    rows = (ROW_LATS - BOUNDS["south"]) / STEP
    r0 = np.clip(np.floor(rows).astype(int), 0, values.shape[0] - 2)
    weight = (rows - r0)[:, None]
    return values[r0] * (1 - weight) + values[r0 + 1] * weight


def write_probe(values: np.ndarray, destination: Path) -> None:
    grid = to_mercator(values).astype(np.float64)
    valid = np.isfinite(grid)
    minimum = float(np.nanmin(grid)) if valid.any() else 0.0
    maximum = float(np.nanmax(grid)) if valid.any() else 1.0
    if not maximum > minimum:
        maximum = minimum + 1.0
    encoded = np.full(grid.shape, 65535, dtype="<u2")
    encoded[valid] = np.rint((grid[valid] - minimum) / (maximum - minimum) * 65534.0).astype("<u2")
    destination.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sHHff", b"CEV1", grid.shape[1], grid.shape[0], minimum, maximum)
    with destination.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as compressed:
        compressed.write(header)
        compressed.write(encoded.tobytes(order="C"))


def build(session: requests.Session, run_text: str, spans: dict[tuple[int, int], dict], hours: int, output: Path) -> None:
    run = datetime.strptime(run_text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    wanted = {h for h in LEADS if h <= hours}
    fields: dict[int, dict[str, np.ndarray]] = {h: {} for h in wanted}
    cumulative: dict[int, np.ndarray] = {}
    seen: list[str] = []
    with tempfile.TemporaryDirectory() as work:
        for (start, end), item in sorted(spans.items()):
            if start > hours:
                continue
            path = Path(work) / f"sp1_{start:03d}_{end:03d}.grib2"
            LOGGER.info("Téléchargement SP1 +%s à +%s h (%.0f Mo)", start, end, int(item.get("filesize") or 0) / 1e6)
            download(session, item, path)
            with path.open("rb") as handle:
                while True:
                    gid = codes_grib_new_from_file(handle)
                    if gid is None:
                        break
                    try:
                        if len(seen) < 40:
                            seen.append(describe(gid))
                        info = read_message(gid)
                        if info is None:
                            continue
                        name, begin, lead = info
                        if name == "pluie_cumul":
                            if begin == 0 and lead in wanted | {h for h in range(0, hours + 1)}:
                                cumulative[lead] = crop(gid)
                        elif lead in wanted:
                            values = crop(gid)
                            fields[lead]["pression" if name == "pression" else "temperature"] = values / 100.0 if name == "pression" else values - 273.15
                    finally:
                        codes_release(gid)
            path.unlink(missing_ok=True)
    steps = []
    previous: int | None = None
    for lead in sorted(wanted):
        f = fields[lead]
        if "pression" not in f:
            LOGGER.error("Premiers messages lus : %s", " | ".join(seen))
            raise RuntimeError(f"Pression absente de l'échéance +{lead} h")
        if previous is not None and lead in cumulative and previous in cumulative:
            f["pluie_1h"] = np.maximum(0.0, cumulative[lead] - cumulative[previous])
        probes = {}
        for key, values in f.items():
            relative = f"maps-europe/values/{key}/{lead:03d}.hkv.gz"
            write_probe(values, output / relative)
            probes[key] = relative
        steps.append({"lead_hour": lead, "valid_time": iso(run + timedelta(hours=lead)), "probes": probes})
        LOGGER.info("+%s h : %s", lead, ", ".join(sorted(probes)))
        previous = lead
    index = {
        "model": "ARPEGE 0,25° (Météo-France)",
        "run_time": run_text,
        "generated_at": iso(datetime.now(timezone.utc)),
        "bounds": BOUNDS,
        "grid": {"width": WIDTH, "height": HEIGHT, "projection": "mercator"},
        "steps": steps,
    }
    root = output / "maps-europe"
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Run %s publié jusqu'à +%s h (%s échéances)", run_text, steps[-1]["lead_hour"], len(steps))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--current-index-url", default=DEFAULT_CURRENT_INDEX_URL)
    parser.add_argument("--force", action="store_true", help="reconstruire même si le run est déjà publié")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    session = requests.Session()
    choice = select_run(session, args.current_index_url, args.force)
    if choice is None:
        return
    build(session, choice[0], choice[1], choice[2], args.output_dir)


if __name__ == "__main__":
    main()
