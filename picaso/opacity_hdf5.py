"""Version 2 resampled PICASO opacity files.

The header holds increasing physical axes, ordered species names and the
storage format. Each molecular dataset has axes (pressure, temperature,
wavelength). Continuum datasets share a separate (temperature, wavelength)
grid. A cross_section multiplies one number density and a binary coefficient
multiplies two. All coefficients are in CGS before the log10 encoding.
"""

from contextlib import closing
from io import BytesIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import h5py
import numpy as np


FORMAT_VERSION = "2.0"
STORAGE_FORMATS = ("log10_uint16", "log10_float32")
_K_B = 1.380649e-16  # erg/K
_AMAGAT = 1013250.0 / (_K_B * 273.15)  # molecules/cm³ at 1 atm
_CIA_PARTNERS = frozenset("H2 He H N2 O2 O3 H2O NH3 CO CO2 CH4 C2H6 C2H2".split())


def _continuum(name, temperatures):
    """Return file key, primary, secondary and native-to-CGS factor.

    PICASO's SQLite continuum unit describes ordinary CIA only. The
    hydrogen generators store cm², cm⁵ and cm⁴/dyn, respectively.
    """
    if name == "H-bf":
        return name, "H-", None, 1.0
    if name == "H-ff":
        return name, "H", "e-", 1.0
    if name == "H2-":
        # Electron pressure = electron density * k_B * T.
        return name, "H2", "e-", _K_B * temperatures

    pairs = [
        (name[:i], name[i:]) for i in range(1, len(name))
        if name[:i] in _CIA_PARTNERS and name[i:] in _CIA_PARTNERS
    ]
    if name.count("-") == 1:
        left, right = name.split("-")
        if left in _CIA_PARTNERS and right in _CIA_PARTNERS:
            pairs = [(left, right)]
    if len(pairs) != 1:
        raise ValueError(f"Unknown or ambiguous PICASO continuum process {name!r}")
    primary, secondary = pairs[0]
    return f"{primary}-{secondary}", primary, secondary, _AMAGAT ** -2


def _check_name(name):
    if not isinstance(name, str) or name in ("", ".", "..") or "/" in name or "\x00" in name:
        raise ValueError(f"Invalid HDF5 name {name!r}")


def _grid(db, table, columns):
    """Index rows without loading opacity blobs or assuming a ptid ordering."""
    rows = {}
    axes = [set() for _ in columns]
    for rowid, name, *point in db.execute(
        f"SELECT rowid, molecule, {', '.join(columns)} FROM {table}"
    ):
        _check_name(name)
        for axis, value, label in zip(axes, point, columns):
            if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {label} for {name} at {point}")
            axis.add(value)
        species = rows.setdefault(name, {})
        if tuple(point) in species:
            raise ValueError(f"Duplicate {table} row for {name} at {point}")
        species[tuple(point)] = rowid

    axes = tuple(np.array(sorted(axis), dtype=np.float64) for axis in axes)
    shape = tuple(len(axis) for axis in axes)
    for name, species in rows.items():
        if len(species) != np.prod(shape):
            for index in np.ndindex(shape):
                point = tuple(float(axis[i]) for axis, i in zip(axes, index))
                if point not in species:
                    raise ValueError(f"Missing {table} row for {name} at {point}")
    return axes, rows


def _vector(blob, label):
    array = np.load(BytesIO(blob), allow_pickle=False)
    if array.ndim != 1 or not array.size or array.dtype.kind not in "fiu":
        raise ValueError(f"Expected a numeric vector for {label}")
    return array.astype(np.float64, copy=False)


def _wavelength_grid(db):
    header = db.execute(
        "SELECT pressure_unit, temperature_unit, molecular_unit, continuum_unit, "
        "wavenumber_grid FROM header"
    ).fetchall()
    if len(header) != 1:
        raise ValueError("Expected exactly one SQLite header")
    p, t, mol, cia, blob = header[0]
    if (p, t, mol) != ("bar", "kelvin", "cm2/molecule") or cia not in (
        "cm-1 amagat-2", "cm-1 amagat^-2"
    ):
        raise ValueError(f"Unsupported SQLite units: {p}, {t}, {mol}, {cia}")
    wno = _vector(blob, "wavenumber_grid")
    if not np.all(np.isfinite(wno) & (wno > 0)):
        raise ValueError("Wavenumbers must be positive and finite")
    order = np.argsort(wno)[::-1]
    wavelength = 1e4 / wno[order]
    if not np.all(np.isfinite(wavelength)) or np.any(np.diff(wavelength) <= 0):
        raise ValueError("Wavelengths must be finite and unique")
    return wavelength, order


def _chunks(chunks, shape):
    if isinstance(chunks, (int, np.integer)):
        chunks = (1, chunks)
    if len(chunks) not in (2, 3) or any(
        not isinstance(c, (int, np.integer)) or c < 1 for c in chunks
    ):
        raise ValueError("Expected positive chunk sizes for (P, T, wavelength) or (T, wavelength)")
    sizes = (1, *chunks)[-len(shape):]
    return tuple(min(c, n) for c, n in zip(sizes, shape))


def decode_log10(dataset, values):
    """Decode a slice of a version 2 dataset to float64 log10 coefficients."""
    values = np.asarray(values, dtype=np.float64)
    if dataset.dtype.type == np.float32:
        return values
    if dataset.dtype.type != np.uint16:
        raise ValueError(f"Unsupported opacity dtype {dataset.dtype}")
    low, high = dataset.attrs["y_min"], dataset.attrs["y_max"]
    return low + (high - low) * (values / 65535.0)


def _read_log_table(db, table, name, rows, axes, order, factor, floor, dtype):
    # Buffer one log table so the quantizer can use its actual extrema.
    # Row-sized transforms avoid a second full-size copy of the table.
    shape = tuple(len(axis) for axis in axes) + (len(order),)
    data = np.empty(shape, dtype=dtype)
    factors = np.broadcast_to(factor, shape[:-1])
    for index in np.ndindex(shape[:-1]):
        point = tuple(axis[i] for axis, i in zip(axes, index))
        blob, = db.execute(
            f"SELECT opacity FROM {table} WHERE rowid = ?", (rows[point],)
        ).fetchone()
        raw = _vector(blob, name)
        if raw.size != order.size or not np.all(np.isfinite(raw) & (raw >= 0)):
            raise ValueError(f"Invalid opacity vector for {name} at {point}")
        values = raw[order]
        values *= factors[index]
        np.maximum(values, floor, out=values)
        np.log10(values, out=values)
        data[index] = values

    return data


def _write_log_table(group, name, data, storage, chunks, filters):
    """Write one table, reusing its buffer for quantized codes."""
    quantize = storage == "log10_uint16"
    dataset = group.create_dataset(
        name, shape=data.shape, dtype="u2" if quantize else "f4",
        chunks=_chunks(chunks, data.shape), **filters
    )
    if quantize:
        low, high = data.min(), data.max()
        dataset.attrs.update(y_min=low, y_max=high)
        if high != low:
            data -= low
            data /= high - low
            data *= 65535.0
            np.rint(data, out=data)
        else:
            data.fill(0)
    dataset.write_direct(data)
    return dataset


def _write_header(file, db, pt, ct, wavelength, molecular, processes, storage, floors):
    header = file.create_group("header")
    header["format_version"] = FORMAT_VERSION
    header["opacity_type"] = "molecular+continuum"
    header["storage_format"] = storage
    header["pressure"], header["temperature"] = pt
    header["continuum_temperatures"] = ct[0]
    header["wavelength"] = wavelength
    header["pressure_unit"] = "bar"
    header["temperature_unit"] = "kelvin"
    header["wavelength_unit"] = "micron"
    header["molecular_unit"] = "cm2/molecule"
    for key, value in floors.items():
        header[key] = np.float64(value)
    for kind, tables in (("molecular", molecular), ("continuum", processes)):
        header[kind + "_names"] = np.asarray(sorted(tables), dtype=h5py.string_dtype())

    query = "SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'"
    if db.execute(query).fetchone():
        metadata = file.create_group("metadata")
        for key, value in db.execute("SELECT key, value FROM metadata"):
            _check_name(key)
            metadata[key] = value


def convert_sqlite_to_hdf5(
    input_db,
    output_hdf5,
    compression="lzf",
    shuffle=True,
    storage_format="log10_uint16",
    chunks=(1, 4096),
    molecular_log10_floor=1e-50,
    cross_section_log10_floor=1e-50,
    binary_log10_floor=1e-150,
    verbose=True,
):
    """Convert a resampled PICASO SQLite database to version 2 HDF5.

    Use log10_uint16 for per-species quantization or log10_float32 for
    direct log storage. Floors are positive linear CGS values applied before
    log10. Chunks may be a wavelength length, (T, wavelength) or (P, T,
    wavelength). Continuum ignores the pressure chunk.

    The source is read-only. A successful conversion replaces output_hdf5.
    """
    if storage_format not in STORAGE_FORMATS:
        raise ValueError(f"Unsupported storage_format {storage_format!r}")
    floors = {
        "molecular_log10_floor": molecular_log10_floor,
        "cross_section_log10_floor": cross_section_log10_floor,
        "binary_log10_floor": binary_log10_floor,
    }
    for key, value in floors.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be positive and finite")
    source = Path(input_db).resolve(strict=True)
    output = Path(output_hdf5)
    if output.exists() and source.samefile(output):
        raise ValueError("Input and output must be different files")
    filters = dict(compression=compression, shuffle=shuffle)
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        wavelength, order = _wavelength_grid(db)
        pt, molecular = _grid(db, "molecular", ("pressure", "temperature"))
        if not molecular:
            raise ValueError("No molecular opacity rows")
        ct, continuum = _grid(db, "continuum", ("temperature",))
        processes = {}
        for source_name, rows in continuum.items():
            name, primary, secondary, factor = _continuum(source_name, ct[0])
            if name in processes:
                raise ValueError(f"Duplicate continuum process {name}")
            processes[name] = (rows, primary, secondary, factor)

        def write_species(group, name, rows, axes, factor, floor):
            if verbose:
                print(f"Writing {group.name}/{name}")
            dtype = np.float64 if storage_format == "log10_uint16" else np.float32
            data = _read_log_table(
                db, group.name.lstrip("/"), name, rows, axes, order, factor, floor, dtype
            )
            return _write_log_table(group, name, data, storage_format, chunks, filters)

        with TemporaryDirectory(dir=output.parent) as directory:
            tmp = Path(directory) / "opacity.h5"
            with h5py.File(tmp, "w") as file:
                _write_header(
                    file, db, pt, ct, wavelength, molecular, processes, storage_format, floors
                )
                mol = file.create_group("molecular")
                for name in sorted(molecular):
                    write_species(mol, name, molecular[name], pt, 1.0, molecular_log10_floor)

                cont = file.create_group("continuum")
                for name in sorted(processes):
                    rows, primary, secondary, factor = processes[name]
                    floor = cross_section_log10_floor if secondary is None else binary_log10_floor
                    ds = write_species(cont, name, rows, ct, factor, floor)
                    ds.attrs["primary_species"] = primary
                    if secondary is None:
                        ds.attrs.update(continuum_type="cross_section", opacity_unit="cm2/molecule")
                    else:
                        ds.attrs.update(
                            continuum_type="binary", opacity_unit="cm5", secondary_species=secondary
                        )
            tmp.replace(output)
