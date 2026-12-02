"""Loading, merging, cleaning and exporting driver.toml configs."""
import copy
import glob
import json
import os
import tomllib

import numpy as np


# =======================================
# LOADING
# =======================================
def driver_template_path(refdata):
    return os.path.join(refdata, "input_tomls", "driver.toml")


def climate_template_path(refdata):
    return os.path.join(refdata, "input_tomls", "climate.toml")


def new_climate_config(refdata):
    """The reference climate.toml that seeds the climate page, with `_default_` paths resolved."""
    with open(climate_template_path(refdata), "rb") as f:
        return resolve_climate_defaults(tomllib.load(f), refdata)


def resolve_climate_defaults(config, refdata):
    """Like resolve_defaults, but climate opacity files are ck tables, so they are not swapped for the resampled database."""
    return _replace_in_strings(config, "_default_", refdata)


def new_config(refdata):
    """The reference driver.toml that seeds every new UI session, with `_default_` paths resolved."""
    with open(driver_template_path(refdata), "rb") as f:
        return resolve_defaults(tomllib.load(f), refdata)


def resolve_defaults(config, refdata):
    """
    Replaces the `_default_` placeholder in paths with the reference data directory.
    The opacity file follows the same naming lookup as justdoit.opannection().
    """
    optical = config.get("OpticalProperties", {})
    if "_default_" in optical.get("opacity_file", ""):
        optical["opacity_file"] = default_opacity_file(refdata)
    return _replace_in_strings(config, "_default_", refdata)


def default_opacity_file(refdata):
    with open(os.path.join(refdata, "config.json")) as f:
        pattern = json.load(f)["opacities"]["files"]["opacity"]
    matches = glob.glob(os.path.join(refdata, pattern))
    return matches[0] if matches else os.path.join(refdata, "opacities", "opacities.db")


def merge_config(base, overrides):
    """Recursively writes `overrides` (e.g. an uploaded TOML) over `base`, in place."""
    for key, value in overrides.items():
        if isinstance(base.get(key), dict) and isinstance(value, dict):
            merge_config(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def _replace_in_strings(data, old, new):
    if isinstance(data, dict):
        return {k: _replace_in_strings(v, old, new) for k, v in data.items()}
    if isinstance(data, list):
        return [_replace_in_strings(v, old, new) for v in data]
    if isinstance(data, str):
        return data.replace(old, new)
    return data


# =======================================
# EXPORT
# =======================================
def is_irradiated(config):
    """Only thermal emission can be computed without a host star."""
    return config["observation_type"] != "thermal" or config.get("irradiated", False)


def heterogeneity_allowed(config):
    """Stellar heterogeneity (TLSE) only changes transit depths, and needs a stellar grid model (not a userfile)."""
    transit = any(part in ("transit_depth", "transmission") for part in config["observation_type"].split("+"))
    return transit and is_irradiated(config) and config.get("star", {}).get("type", "grid") == "grid"


def heterogeneity_on(config):
    return heterogeneity_allowed(config) and bool(config.get("star", {}).get("heterogeneity", False))


def export_config(config, include_clouds=True, retrieval=None, prune=False):
    """
    The config as PICASO should receive it: options stripped, and sections the
    user switched off removed. The UI keeps those in its own state so toggling
    back restores the user's values.

    Parameters
    ----------
    config : dict
        The UI's working config
    include_clouds : bool
        Whether the user wants clouds
    retrieval : dict
        Retrieval section built by the UI (replaces any retrieval section in config)
    prune : bool
        Keep only the selected temperature/chemistry/cloud options (used for retrievals)
    """
    config = clean_dictionary(config)
    config["irradiated"] = is_irradiated(config)
    if not config["irradiated"]:
        config.pop("star", None)
    elif not heterogeneity_on(config):
        # no stellar heterogeneity: its parameters are not run, and are not free parameters
        config["star"]["heterogeneity"] = False
        config["star"].pop("tlse", None)
    if not include_clouds:
        config.pop("clouds", None)
    config.pop("retrieval", None)

    chemistry = config.get("chemistry", {})
    if chemistry.get("method") == "xarray_grid":
        # chemistry is read from the same grid (and grid point) as the temperature profile
        molecules = chemistry.get("xarray_grid", {}).get("grid_kwargs", {}).get("molecules", "all")
        chemistry["xarray_grid"] = copy.deepcopy(config["temperature"].get("xarray_grid", {}))
        chemistry["xarray_grid"].setdefault("grid_kwargs", {})["molecules"] = molecules

    if prune:
        config = prune_to_selected(config)
    if retrieval:
        config["retrieval"] = retrieval
    return config


def export_climate_config(config):
    """
    The climate config as driver.run_climate should receive it: options stripped, star removed unless
    irradiated, clouds removed unless cloudy.
    """
    config = clean_dictionary(config)
    if not config.get("irradiated", False):
        config.pop("star", None)
    if not config.get("cloudy", False):
        config.pop("clouds", None)
    return config


def prune_to_selected(config):
    """Drops the temperature profiles, chemistry methods, free-chemistry parameters and cloud types that are not selected."""
    config = copy.deepcopy(config)
    temperature = config["temperature"]
    profile = temperature["profile"]
    config["temperature"] = {profile: temperature[profile], "pressure": temperature["pressure"], "profile": profile}

    chemistry = config["chemistry"]
    method = chemistry["method"]
    config["chemistry"] = {method: chemistry[method], "method": method}
    if method == "free":
        free = config["chemistry"]["free"]
        profile_options = free.get("profile_options", {})
        for mol in free.get("species", []):
            if mol in free and free[mol].get("profile") in profile_options:
                allowed = profile_options[free[mol]["profile"]]
                keep = ["profile", "unit"] + (allowed if isinstance(allowed, list) else [])
                free[mol] = {k: v for k, v in free[mol].items() if k in keep}

    if "clouds" in config:
        clouds = {}
        for key, cloud_type in config["clouds"].items():
            if key.endswith("_type"):
                cloud_id = key[: -len("_type")]
                clouds[key] = cloud_type
                clouds[cloud_id] = {cloud_type: config["clouds"][cloud_id][cloud_type]}
        config["clouds"] = clouds
    return config


def clean_dictionary(data, suffix="_options"):
    """
    Recursively removes keys ending in `suffix` (UI-only option lists that PICASO
    does not expect) and converts numpy types to native python types for TOML serialization.
    """
    if isinstance(data, dict):
        return {k: clean_dictionary(v, suffix) for k, v in data.items() if not k.endswith(suffix)}
    if isinstance(data, list):
        return [clean_dictionary(v, suffix) for v in data]
    if isinstance(data, (np.floating, np.integer, np.str_, np.bool_)):
        return data.item()
    if isinstance(data, np.ndarray):
        return data.tolist()
    return data


def format_references(references, always_cite=()):
    """Formats driver.references() output ({section: {func_name: [doi, ...]}}) as a plain-text file.

    always_cite : list of (version, doi), the PICASO papers cited for every model
    (references.always_cite_references), listed first."""
    section_titles = {"spectrum": "Radiative Transfer", "climate": "Climate", "temperature": "Temperature Profile",
                      "chemistry": "Chemistry", "clouds": "Clouds"}
    lines = ["PICASO References", "=================="]
    if always_cite:
        lines += ["", "PICASO (cite for every model)"] + [f"  {version}: https://doi.org/{doi}" for version, doi in always_cite]
    methods = []
    for section, funcs in references.items():
        if funcs:
            methods += ["", section_titles.get(section, section.capitalize())]
            for func, dois in funcs.items():
                methods += [f"  {func.removeprefix('picaso.')}: " + ", ".join(f"https://doi.org/{doi}" for doi in dois)]
    if not methods:
        methods = ["", "No citations found for the selected parameterizations."]
    return "\n".join(lines + methods)


def references_txt(config):
    """references.txt for a driver or climate config: the PICASO papers, then each selected parameterization."""
    import picaso.driver as go
    from picaso.references import always_cite_references
    always = [(r["function"], r["doi"]) for r in always_cite_references()]
    return format_references(go.references(driver_dict=config), always_cite=always)


def references_bib(config):
    """references.bib for a driver or climate config: every paper in references_txt once.
    DOIs that are not in this PICASO reference data are added as comments with their doi.org links."""
    import tempfile
    import picaso.driver as go
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "references.bib")
        missing = go.display_references(driver_dict=config).to_bib(path)
        with open(path) as f:
            text = f.read()
    if missing:
        text += "\n" + "".join(f"% not in the PICASO reference data: https://doi.org/{doi}\n" for doi in missing)
    return text
