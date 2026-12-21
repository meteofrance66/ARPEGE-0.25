from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from arpege_maps import ArpegeMapRenderer  # noqa: E402
from update_arpege_france import (  # noqa: E402
    GridSpec,
    IncompleteRunError,
    MapSampler,
    Resource,
    choose_resources,
    grid_index,
    load_catalog,
    message_field,
    transform_step,
    wait_for_complete_remote_run,
)


class ArpegePipelineTests(unittest.TestCase):
    def test_map_sampler_wraps_across_zero_meridian(self) -> None:
        grid = GridSpec(ni=4, nj=3, lat_first=90.0, lon_first=0.0, step=90.0)
        with patch("update_arpege_france.DEFAULT_BOUNDS", {
            "south": -1.0, "north": 1.0, "west": -45.0, "east": 45.0,
        }):
            sampler = MapSampler(3, 3, grid)
        values = np.tile(np.asarray([10.0, 20.0, 30.0, 40.0]), (3, 1))
        class GridValidator:
            def validate(self, gid: int) -> None:
                pass
        with patch("update_arpege_france.codes_get_double_array", return_value=values.ravel()), patch(
            "update_arpege_france.safe_get", return_value=None
        ):
            sampled = sampler.extract(0, GridValidator())
        self.assertTrue(np.isfinite(sampled).all())
        self.assertAlmostEqual(float(sampled[1, 0]), 25.0, places=1)

    @staticmethod
    def resource(group: str, lead: int, run: str) -> Resource:
        return Resource(
            group=group,
            lead_start=lead,
            lead_end=lead,
            run_text=run,
            title=f"arpege__025__{group}__{lead:03d}H{lead:03d}H__{run}.grib2",
            url="https://example.invalid/arpege.grib2",
            size=1,
        )

    def test_resource_selection_never_mixes_runs(self) -> None:
        run_a = "2026-08-21T06:00:00Z"
        run_b = "2026-08-21T09:00:00Z"
        resources = [
            *(self.resource("SP1", lead, run_b) for lead in range(3)),
            *(self.resource("SP2", lead, run_a) for lead in range(3)),
            self.resource("HP1", 0, run_a),
        ]
        with self.assertRaisesRegex(
            IncompleteRunError, "Catalogue ARPEGE en cours de synchronisation"
        ):
            choose_resources(resources, 2)

    def test_resource_selection_uses_latest_complete_run(self) -> None:
        older = "2026-08-21T06:00:00Z"
        latest = "2026-08-21T09:00:00Z"
        resources = []
        for run in (older, latest):
            resources.extend(
                self.resource(group, lead, run)
                for group in ("SP1", "SP2")
                for lead in range(3)
            )
            resources.append(self.resource("HP1", 0, run))
        selected, run_time = choose_resources(resources, 2)
        self.assertEqual(run_time, datetime(2026, 8, 21, 9, tzinfo=timezone.utc))
        self.assertEqual(selected["SP1", 2, 2].run_text, latest)
        self.assertNotIn(("HP1", 0, 0), selected)

    def test_catalog_retry_accepts_run_after_transient_replacement(self) -> None:
        old = "2026-08-21T06:00:00Z"
        new = "2026-08-21T09:00:00Z"
        mixed = [
            *(self.resource("SP1", lead, new) for lead in range(2)),
            *(self.resource("SP2", lead, old) for lead in range(2)),
            self.resource("HP1", 0, old),
        ]
        complete = [
            *(
                self.resource(group, lead, new)
                for group in ("SP1", "SP2")
                for lead in range(2)
            ),
            self.resource("HP1", 0, new),
        ]
        with patch(
            "update_arpege_france.api_resources", side_effect=(mixed, complete)
        ) as mocked_api:
            selection = wait_for_complete_remote_run(object(), 1, 2, 0)
        self.assertIsNotNone(selection)
        self.assertEqual(mocked_api.call_count, 2)
        self.assertEqual(selection[1], datetime(2026, 8, 21, 9, tzinfo=timezone.utc))

    def test_catalog_is_remapped_to_arpege_grid(self) -> None:
        catalog = load_catalog(ROOT / "config" / "communes-france.json")
        self.assertEqual(catalog.commune_count, 34746)
        self.assertEqual(len(catalog.departments), 96)
        # Several communes share a 0.25-degree grid point. Count communes
        # separately and verify every local/global point reference instead.
        raw_communes = json.loads(
            (ROOT / "config" / "communes-france.json").read_text(encoding="utf-8")
        )["communes"]
        expected_indexes = {grid_index(c[5], c[6])[0] for c in raw_communes}
        self.assertEqual(catalog.model_indexes, sorted(expected_indexes))
        self.assertEqual(
            sum(len(d.communes) for d in catalog.departments.values()),
            catalog.commune_count,
        )
        for department in catalog.departments.values():
            for commune in department.communes:
                point_id = commune[6]
                self.assertGreaterEqual(point_id, 0)
                self.assertLess(point_id, len(department.points))
                point = department.points[point_id]
                expected_index, latitude, longitude = grid_index(commune[4], commune[5])
                self.assertEqual(point[0], expected_index)
                self.assertEqual(
                    catalog.model_indexes[department.global_point_ids[point_id]],
                    expected_index,
                )
                self.assertAlmostEqual(point[1], latitude, places=5)
                self.assertAlmostEqual(point[2], longitude, places=5)
                self.assertLessEqual(abs(point[1] - commune[4]), 0.12500001)
                self.assertLessEqual(abs(point[2] - commune[5]), 0.12500001)
        perpignan = next(
            commune
            for commune in catalog.departments["66"].communes
            if commune[0] == "66136"
        )
        point = catalog.departments["66"].points[perpignan[6]]
        expected_index, latitude, longitude = grid_index(42.699, 2.9045)
        self.assertEqual(point[0], expected_index)
        self.assertAlmostEqual(point[1], latitude, places=5)
        self.assertAlmostEqual(point[2], longitude, places=5)

    def test_glob025_total_precipitation_is_read(self) -> None:
        # Les paquets SP1 mondiaux (GLOB025) n'ont que « tp » pour la pluie (pas « tirf ») : il doit être lu.
        import eccodes

        gid = eccodes.codes_grib_new_from_samples("GRIB2")
        try:
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", 8)
            eccodes.codes_set(gid, "shortName", "tp")
            self.assertEqual(message_field(gid), "precipitation_total_mm")
        finally:
            eccodes.codes_release(gid)

    def test_model_msl_pressure_preferred(self) -> None:
        # La pression mer du modèle (prmsl) l'emporte sur la réduction maison,
        # qui reste le secours quand prmsl manque (NaN).
        shape = (2,)
        altitude = np.asarray([874.0, 874.0])
        raw = {
            "temperature_k": np.asarray([280.0, 280.0]),
            "wind_u_ms": np.asarray([1.0, 1.0]),
            "wind_v_ms": np.asarray([1.0, 1.0]),
            "surface_pressure_pa": np.asarray([93000.0, 93000.0]),
            "msl_pressure_pa": np.asarray([101150.0, np.nan]),
        }
        transformed, _ = transform_step(raw, altitude, {}, 1)
        self.assertEqual(float(transformed["pressure_hpa"][0]), 1012.0)
        self.assertGreater(float(transformed["pressure_hpa"][1]), 1030.0)

    def test_accumulations_and_derived_pressure(self) -> None:
        shape = (2,)
        altitude = np.asarray([0.0, 500.0])
        common = {
            "temperature_k": np.asarray([283.15, 273.15]),
            "humidity_pct": np.asarray([80.0, 90.0]),
            "wind_u_ms": np.asarray([3.0, 4.0]),
            "wind_v_ms": np.asarray([4.0, 3.0]),
            "gust_u_ms": np.asarray([6.0, 8.0]),
            "gust_v_ms": np.asarray([8.0, 6.0]),
            "surface_pressure_pa": np.asarray([101300.0, 95000.0]),
            "cape_jkg": np.asarray([0.0, 1500.0]),
            "cloud_low_pct": np.asarray([10.0, 70.0]),
            "cloud_mid_pct": np.asarray([20.0, 50.0]),
            "cloud_high_pct": np.asarray([30.0, 20.0]),
        }
        first = dict(common)
        first.update(
            {
                "precipitation_total_mm": np.asarray([0.0, 1.0]),
                "snow_total_mm": np.asarray([0.0, 0.2]),
            }
        )
        transformed, state = transform_step(first, altitude, {}, 1)
        second = dict(common)
        second.update(
            {
                "precipitation_total_mm": np.asarray([0.5, 3.5]),
                "snow_total_mm": np.asarray([0.0, 0.7]),
            }
        )
        transformed2, _state2 = transform_step(second, altitude, state, 2)
        np.testing.assert_allclose(transformed2["precipitation_mm"], [0.5, 2.5])
        np.testing.assert_allclose(transformed2["snowfall_mm"], [0.0, 0.5])
        self.assertGreater(transformed["pressure_hpa"][1], 950)
        self.assertEqual(int(transformed["thunder_risk_code"][1]), 3)
        self.assertEqual(transformed["temperature_c"].shape, shape)

    def test_pregridded_renderer_and_static_altitude(self) -> None:
        with tempfile.TemporaryDirectory(prefix="arpege-map-test-") as temporary:
            destination = Path(temporary) / "maps"
            renderer = ArpegeMapRenderer(
                np.empty(0),
                np.empty(0),
                destination,
                width=80,
                height=60,
                pregridded=True,
            )
            temperature = np.linspace(5, 25, 80 * 60).reshape(60, 80)
            altitude = np.linspace(0, 1000, 80 * 60).reshape(60, 80)
            renderer.render_step(
                lead_hour=0,
                valid_time=datetime(2026, 8, 21, 6, tzinfo=timezone.utc),
                fields={"temperature_c": temperature, "altitude_m": altitude},
            )
            renderer.render_step(
                lead_hour=1,
                valid_time=datetime(2026, 8, 21, 7, tzinfo=timezone.utc),
                fields={"temperature_c": temperature + 1, "altitude_m": altitude},
            )
            manifest = renderer.write_manifest(
                generated_at="2026-08-21T06:30:00Z",
                run_time="2026-08-21T06:00:00Z",
            )
            self.assertEqual(len(manifest["steps"]), 2)
            self.assertEqual(
                manifest["steps"][0]["files"]["altitude"],
                manifest["steps"][1]["files"]["altitude"],
            )
            self.assertTrue((destination / "temperature/000.webp").is_file())
            self.assertTrue((destination / "values/temperature/000.hkv.gz").is_file())
            disk_manifest = json.loads((destination / "index.json").read_text())
            self.assertEqual(disk_manifest["status"], "ok")


if __name__ == "__main__":
    unittest.main()
