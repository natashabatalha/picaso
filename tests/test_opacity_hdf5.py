"""Small standalone SQLite fixtures for the version 2 opacity writer and reader."""

from contextlib import closing
from io import BytesIO
import pickle
import sqlite3

import h5py
import numpy as np
import pytest

from picaso.opacity_hdf5 import OpacityFile, convert_sqlite_to_hdf5, decode_log10


def blob(values):
    stream = BytesIO()
    np.save(stream, values)
    return stream.getvalue()


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "test opacities.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE header (pressure_unit, temperature_unit, molecular_unit,
                                 continuum_unit, wavenumber_grid);
            CREATE TABLE molecular (molecule, ptid, pressure, temperature, opacity);
            CREATE TABLE continuum (molecule, temperature, opacity);
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT);
            INSERT INTO metadata VALUES ('version', 'test source');
        """)
        db.execute(
            "INSERT INTO header VALUES ('bar', 'kelvin', 'cm2/molecule', 'cm-1 amagat-2', ?)",
            (blob([5000., 10000., 2000.]),),
        )
        # Neither ptid nor insertion order identifies a point's array index.
        for name in ("H2O", "CO"):
            for i, temp in enumerate((900, 300, 475)):
                for j, pressure in enumerate((5., 0.01)):
                    v = pressure * temp * 1e-27
                    raw = [v, 0., v * 10] if name == "H2O" else [1e-20] * 3
                    db.execute("INSERT INTO molecular VALUES (?, ?, ?, ?, ?)",
                               (name, 90 - 2 * i - j, pressure, temp, blob(raw)))
        for name, peak in (("H2He", 1e-4), ("H2H2", 1e-3), ("H-bf", 1e-17),
                           ("H-ff", 1e-39), ("H2-", 1e-26)):
            for temp in (1200, 600):
                db.execute("INSERT INTO continuum VALUES (?, ?, ?)",
                           (name, temp, blob([peak, 0., peak / 2])))
        db.commit()
    return path


def check_log(dataset, expected, storage):
    expected = np.asarray(expected)
    if storage == "log10_float32":
        assert dataset.dtype == np.float32
        assert "log10_min" not in dataset.attrs and "log10_max" not in dataset.attrs
        np.testing.assert_array_equal(dataset[:], expected.astype("f4"))
    else:
        assert dataset.dtype == np.uint16
        assert dataset.attrs["log10_min"] == pytest.approx(expected.min())
        assert dataset.attrs["log10_max"] == pytest.approx(expected.max())
        tolerance = np.ptp(expected) / (2 * 65535) + 1e-12
        np.testing.assert_allclose(decode_log10(dataset, dataset[:]), expected,
                                   atol=tolerance, rtol=0)


@pytest.mark.parametrize("storage", ["log10_uint16", "log10_float32"])
def test_conversion(database, tmp_path, storage):
    original = database.read_bytes()
    output = tmp_path / "converted.h5"
    convert_sqlite_to_hdf5(database, output, storage_format=storage, verbose=False)
    assert database.read_bytes() == original
    with h5py.File(output) as file:
        h = file["header"]
        assert h["format_version"].asstr()[()] == "2.0"
        assert h["opacity_type"].asstr()[()] == "molecular+continuum"
        assert h["storage_format"].asstr()[()] == storage
        assert file["metadata/version"].asstr()[()] == "test source"
        for key, values in (("pressure", [0.01, 5.]), ("temperature", [300, 475, 900]),
                            ("wavelength", [1., 2., 5.]), ("continuum_temperatures", [600, 1200])):
            np.testing.assert_array_equal(h[key][:], values)
        for group in ("molecular", "continuum"):
            assert list(h[group + "_names"].asstr()[:]) == sorted(file[group])
        assert h["molecular_floor"][()] == 1e-50
        assert h["cross_section_floor"][()] == 1e-50
        assert h["binary_floor"][()] == 1e-150
        water = file["molecular/H2O"]
        assert water.chunks == (1, 1, 3)
        assert water.compression == "lzf" and water.shuffle
        v = np.outer([0.01, 5.], [300., 475., 900.]) * 1e-27
        expected = np.stack([np.full_like(v, 1e-50), v, 10 * v], axis=-1)
        check_log(water, np.log10(expected), storage)
        check_log(file["molecular/CO"], np.full((2, 3, 3), -20.), storage)

        # Independent reference for one amagat. H2- uses electron pressure,
        # whereas H-ff already includes k_B T in the SQLite coefficient.
        n0 = 2.6867801117984444e19
        cases = [
            ("H2-He", "H2", "He", 1e-4 / n0**2),
            ("H2-H2", "H2", "H2", 1e-3 / n0**2),
            ("H-bf", "H-", None, 1e-17),
            ("H-ff", "H", "e-", 1e-39),
            ("H2-", "H2", "e-", 1e-26 * 1.380649e-16 * np.array([600., 1200.])),
        ]
        for name, primary, secondary, peak in cases:
            d = file["continuum"][name]
            assert d.chunks == (1, 3)
            assert d.attrs["primary_species"] == primary
            assert d.attrs.get("secondary_species") == secondary
            assert d.attrs["continuum_type"] == ("binary" if secondary else "cross_section")
            assert d.attrs["opacity_unit"] == ("cm5" if secondary else "cm2/molecule")
            assert "log10_floor" not in d.attrs
            floor = 1e-150 if secondary else 1e-50
            expected = np.empty((2, 3))
            expected[:, 0], expected[:, 1], expected[:, 2] = floor, peak, peak / 2
            check_log(d, np.log10(expected), storage)


def change(database, sql, params=()):
    with closing(sqlite3.connect(database)) as db:
        db.execute(sql, params)
        db.commit()


@pytest.mark.parametrize("chunks", [2, (1, 2), (1, 1, 2)])
def test_options(database, tmp_path, chunks):
    change(database, "DROP TABLE metadata")
    output = tmp_path / "custom.h5"
    convert_sqlite_to_hdf5(database, output, compression=None, shuffle=False, chunks=chunks,
                           molecular_floor=1e-45, cross_section_floor=1e-40,
                           binary_floor=1e-90)
    with h5py.File(output) as file:
        assert "metadata" not in file
        assert file["molecular/H2O"].chunks == (1, 1, 2)
        assert file["continuum/H2-He"].chunks == (1, 2)
        assert file["molecular/H2O"].compression is None
        assert not file["molecular/H2O"].shuffle
        assert file["molecular/H2O"].attrs["log10_min"] == -45
        assert file["continuum/H-bf"].attrs["log10_min"] == -40
        assert file["continuum/H-ff"].attrs["log10_min"] == -90


@pytest.mark.parametrize(("sql", "message"), [
    ("DELETE FROM molecular WHERE rowid=1", "Missing molecular"),
    ("INSERT INTO molecular SELECT * FROM molecular LIMIT 1", "Duplicate molecular"),
    ("DELETE FROM continuum WHERE rowid=1", "Missing continuum"),
    ("INSERT INTO continuum SELECT * FROM continuum LIMIT 1", "Duplicate continuum"),
    ("UPDATE molecular SET pressure=-1 WHERE rowid=1", "Invalid pressure"),
    ("UPDATE continuum SET molecule='unknown' WHERE molecule='H2He'", "Unknown"),
    ("UPDATE header SET pressure_unit='Pa'", "Unsupported SQLite units"),
    ("UPDATE header SET continuum_unit='cm5'", "Unsupported SQLite units"),
])
def test_invalid_database(database, tmp_path, sql, message):
    change(database, sql)
    with pytest.raises(ValueError, match=message):
        convert_sqlite_to_hdf5(database, tmp_path / "bad.h5")


@pytest.mark.parametrize("values", [[0., 1.], [0., 1., np.nan], [1., 2., -1.]])
def test_failed_write_preserves_previous_output(database, tmp_path, values):
    change(database, "UPDATE continuum SET opacity=? WHERE molecule='H2He'", (blob(values),))
    output = tmp_path / "previous.h5"
    output.write_bytes(b"existing")
    with pytest.raises(ValueError, match="Invalid opacity"):
        convert_sqlite_to_hdf5(database, output)
    assert output.read_bytes() == b"existing"


def test_invalid_inputs(database, tmp_path):
    with pytest.raises(ValueError, match="different files"):
        convert_sqlite_to_hdf5(database, database)
    for options in [dict(storage_format="bad"), dict(binary_floor=0), dict(chunks=(0, 2))]:
        with pytest.raises(ValueError):
            convert_sqlite_to_hdf5(database, tmp_path / "bad.h5", **options)
    change(database, "UPDATE header SET wavenumber_grid=?", (blob([1., 2., 1.]),))
    with pytest.raises(ValueError, match="unique"):
        convert_sqlite_to_hdf5(database, tmp_path / "bad.h5")


def test_continuum_name_collision(database, tmp_path):
    change(database, "INSERT INTO continuum SELECT 'H2-He', temperature, opacity "
                     "FROM continuum WHERE molecule='H2He'")
    with pytest.raises(ValueError, match="Duplicate continuum process H2-He"):
        convert_sqlite_to_hdf5(database, tmp_path / "bad.h5")


def test_molecular_only_and_singleton(database, tmp_path):
    change(database, "DELETE FROM continuum")
    change(database, "DELETE FROM molecular WHERE pressure > 1")
    output = tmp_path / "molecular.h5"
    convert_sqlite_to_hdf5(database, output)
    with h5py.File(output) as file:
        assert file["molecular/H2O"].shape == (1, 3, 3)
        assert file["header/continuum_names"].shape == (0,)
        assert file["header/continuum_temperatures"].shape == (0,)
        assert len(file["continuum"]) == 0


def test_small_real_database(tmp_path):
    from conftest import MINI_OPACITY_DB

    output = tmp_path / "example.h5"
    convert_sqlite_to_hdf5(MINI_OPACITY_DB, output)
    with h5py.File(output) as file:
        assert set(file["molecular"]) == {"H2O", "CO2"}
        assert set(file["continuum"]) == {"H2-H2", "H2-He"}
        assert file["molecular/H2O"].shape == (20, 12, 1719)
        assert np.all(np.diff(file["header/wavelength"][:]) > 0)


@pytest.mark.parametrize("storage", ["log10_uint16", "log10_float32"])
def test_reader_interpolation(database, tmp_path, storage):
    # Bilinear in log pressure and inverse temperature, including the cross term.
    def log_sigma(p, t):
        x, y = np.log10(p), 300 / t
        return -25 + x + 2 * y + x * y

    for p in (0.01, 5.):
        for t in (300, 475, 900):
            data = 10**log_sigma(p, t) * np.array([1., 10., 0.1])
            change(database, "UPDATE molecular SET opacity=? WHERE pressure=? AND temperature=?",
                   (blob(data), p, t))
    output = tmp_path / "tables.h5"
    convert_sqlite_to_hdf5(database, output, storage_format=storage)
    with OpacityFile(output) as tables:
        np.testing.assert_array_equal(tables.wno, [2000., 5000., 10000.])
        p = np.array([5., .01, 5., .01, 5., .01, .3, .001, 100.])
        t = np.array([900., 900., 475., 475., 300., 300., 410., 100., 2000.])
        ref = log_sigma(np.clip(p, .01, 5.), np.clip(t, 300., 900.))
        got = tables.lookup("molecular", ["CO"], t, p)["CO"]
        tol = 0.00008 if storage == "log10_uint16" else 1.1e-6
        np.testing.assert_allclose(np.log10(got), ref[:, None] + [-1., 0., 1.], atol=tol, rtol=0)

        # 800 K is halfway between 600 and 1200 K in reciprocal temperature.
        # H2- contains k_B T after conversion, so expect the geometric mean.
        cont = tables.lookup("continuum", ["H2-"], [800., 1200., 500.])["H2-"]
        expected = 1e-26 * 1.380649e-16 * np.array([np.sqrt(600 * 1200), 1200, 600])
        np.testing.assert_allclose(cont[:, 1], expected, rtol=.002, atol=0)


def test_nearest_reuse_and_slicing(database, tmp_path):
    output = tmp_path / "nearest.h5"
    convert_sqlite_to_hdf5(database, output, storage_format="log10_float32")
    with OpacityFile(output, wave_range=(1.5, 5.5)) as tables:
        np.testing.assert_array_equal(tables.wave, [5., 2.])
        # 0.5 bar is closer to 5 than 0.01 in log P. 675 K is closer to 475 in K.
        first = tables.lookup("molecular", ["H2O"], [675.], [.5], nearest=True)
        np.testing.assert_allclose(first["H2O"][0], 5 * 475e-27 * np.array([10., 1.]), rtol=3e-6)
        second = tables.lookup("molecular", ["H2O"], [300.], [.01], nearest=True, reuse=first)
        assert first["H2O"] is second["H2O"]
        np.testing.assert_allclose(second["H2O"][0], .01 * 300e-27 * np.array([10., 1.]), rtol=3e-6)
        with pytest.raises(ValueError, match="positive"):
            tables.lookup("molecular", ["CO"], [0.], [1.])
    with pytest.raises(ValueError, match="overlap"):
        OpacityFile(output, wave_range=(10., 20.))


@pytest.mark.parametrize("chunk_size", [1, 3])
def test_resampled_lookup_after_pickle(database, tmp_path, chunk_size):
    output = tmp_path / "stride.h5"
    convert_sqlite_to_hdf5(database, output, chunks=(1, chunk_size))
    with OpacityFile(output) as full, OpacityFile(output, resample=2) as sampled:
        sampled.lookup("molecular", ["H2O"], [400.], [.2])
        state = pickle.dumps(sampled)
        expected = full.lookup("molecular", ["H2O"], [700.], [.3])["H2O"]
    with pickle.loads(state) as worker:
        result = worker.lookup("molecular", ["H2O"], [700.], [.3])["H2O"]
        np.testing.assert_allclose(result, expected[:, ::2], rtol=1e-12, atol=0)


def test_singleton_axes(database, tmp_path):
    change(database, "DELETE FROM molecular WHERE pressure > 1 OR temperature != 475")
    change(database, "DELETE FROM continuum WHERE temperature != 600")
    output = tmp_path / "single.h5"
    convert_sqlite_to_hdf5(database, output)
    with OpacityFile(output) as tables:
        result = tables.lookup("molecular", ["CO"], [100., 900.], [1., 100.])
        np.testing.assert_allclose(result["CO"], 1e-20, rtol=1e-12, atol=0)
        cont = tables.lookup("continuum", ["H2He"], [50., 800.])
        np.testing.assert_array_equal(cont["H2He"][0], cont["H2He"][1])


@pytest.mark.parametrize("error", ["version", "unit", "grid", "bounds", "manifest"])
def test_reject_bad_header(database, tmp_path, error):
    output = tmp_path / "bad.h5"
    convert_sqlite_to_hdf5(database, output)
    with h5py.File(output, "r+") as f:
        if error == "version":
            del f["header/format_version"]
        elif error == "unit":
            f["continuum/H-ff"].attrs["opacity_unit"] = "cm-1 amagat-2"
        elif error == "grid":
            f["header/temperature"][1] = 0
        elif error == "bounds":
            del f["molecular/CO"].attrs["log10_min"]
        elif error == "manifest":
            del f["molecular/CO"]
    with pytest.raises(ValueError):
        OpacityFile(output)


def test_inspection_helpers(database, tmp_path):
    from picaso import opacity_factory as factory

    path = tmp_path / "converted.h5"
    factory.convert_sqlite_to_hdf5(database, path, storage_format="log10_float32")
    molecules, pairs = factory.molecular_avail(path)
    assert molecules == ["CO", "H2O"]
    assert pairs[-1] == (5, 5., 900.)
    processes, temperatures = factory.continuum_avail(path)
    assert set(processes) == {"H2He", "H2H2", "H-bf", "H-ff", "H2-"}
    assert temperatures == [600., 1200.]
    mol = factory.get_molecular(path, ["H2O"], [899.], [4.9])
    cont = factory.get_continuum(path, ["H2-"], [1199.])
    for data in (mol, cont):
        np.testing.assert_array_equal(data["wavenumber"], [2000., 5000., 10000.])
    assert mol["H2O"][900.][5.][1] == pytest.approx(5 * 900e-27, rel=4e-6, abs=0)
    assert cont["H2-"][1200.][1] == pytest.approx(1e-26 * 1.380649e-16 * 1200., rel=5e-6, abs=0)


@pytest.mark.parametrize("method", ["nearest", "linear"])
def test_solver_adapter_units(database, tmp_path, method):
    """The solver consumes native PICASO coefficients even between knots."""
    from types import SimpleNamespace
    from picaso import justdoit as jdi

    # A varying H2- coefficient separates interpolation of the source
    # coefficient from interpolation of its temperature-dependent CGS factor.
    change(database, "UPDATE continuum SET opacity=? WHERE molecule='H2-' AND temperature=1200",
           (blob([4e-26, 0., 2e-26]),))
    path = tmp_path / "solver.h5"
    convert_sqlite_to_hdf5(database, path, storage_format="log10_float32")
    t = np.array([500., 600., 800., 1200., 1500.])
    atm = SimpleNamespace(
        layer={"pressure": np.full(t.size, 1e6), "temperature": t},
        c=SimpleNamespace(pconv=1e6), molecules=["CO"],
        continuum_molecules=[("H2", "He"), ("H2", "H2"), ("H-", "bf"), ("H-", "ff"), ("H2-", "")],
    )
    op = jdi.opannection(filename_db=path, query_method=method, verbose=False)
    try:
        # Check the middle spectral channel on both fresh and reused arrays.
        for _ in range(2):
            op.get_opacities(atm)
            np.testing.assert_allclose(op.molecular_opa["CO"], 1e-20 * 6.02214086e23)
            for key, expected in {"H2He": 1e-4, "H2H2": 1e-3, "H-bf": 1e-17, "H-ff": 1e-39}.items():
                np.testing.assert_allclose(op.continuum_opa[key][:, 1], expected, rtol=1e-5, atol=0)
            mid = 2. if method == "linear" else 1.
            expected = 1e-26 * np.array([1., 1., mid, 4., 4.])
            np.testing.assert_allclose(op.continuum_opa["H2-"][:, 1], expected, rtol=1e-5, atol=0)
    finally:
        op.close()
