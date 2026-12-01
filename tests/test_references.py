"""
picaso.references on bibtexparser 2.x (#450).

tests/data/references_bibtexparser1.json holds what References.get_opa returned under
bibtexparser 1.4.4. The 2.x port has to give the same LaTeX table and the same entries.
Two things differ between the parsers by design, and are normalised before comparing:
  - 1.x expanded month macros (oct -> October); 2.x keeps the macro and writes it bare
    (month = oct), which BibTeX expands itself.
  - 1.x stripped the indentation of continuation lines inside a field; 2.x keeps it.
"""
import json
import re
from pathlib import Path

import bibtexparser
import pytest

from picaso import references as pref

SNAPSHOT = Path(__file__).parent / 'data' / 'references_bibtexparser1.json'

MONTHS = {m[:3].lower(): m for m in ['January', 'February', 'March', 'April', 'May', 'June', 'July',
                                     'August', 'September', 'October', 'November', 'December']}


def _normalise(fields):
    """Lower-case the field names, expand month macros and collapse continuation-line indentation."""
    out = {}
    for key, value in fields.items():
        key = key.lower()
        value = re.sub(r'\n\s*', '\n', str(value))
        if key == 'month':
            value = MONTHS.get(value.lower(), value)
        out[key] = value
    return out


def _entry_fields(entry):
    """bibtexparser 2.x Entry -> the flat dict bibtexparser 1.x used, including ENTRYTYPE and ID."""
    fields = {f.key: f.value for f in entry.fields}
    fields['ENTRYTYPE'] = entry.entry_type
    fields['ID'] = entry.key
    return _normalise(fields)


with open(SNAPSHOT) as f:
    CASES = json.load(f)['cases']


@pytest.fixture(scope='module')
def refs():
    return pref.References()


def test_bib_parses_cleanly(refs):
    # these keys used to appear twice in references.bib; each is now kept once
    assert {'Bittner2018Lis', 'GharibNezhad2021', 'Ryabchikova2015'} <= set(refs.bib_dict)
    assert all(isinstance(e, bibtexparser.model.Entry) for e in refs.bib_dict.values())


def test_every_reference_list_id_is_in_the_bib(refs):
    missing = []
    for mol, ids in refs.reflist['opacities'].items():
        for ID in ([ids] if isinstance(ids, str) else ids):
            if ID not in refs.bib_dict:
                missing.append((mol, ID))
    assert missing == []


@pytest.mark.parametrize('case', sorted(CASES))
def test_get_opa_matches_bibtexparser1(refs, case):
    expected = CASES[case]
    tex, db = refs.get_opa(molecules=expected['molecules'])

    assert isinstance(db, bibtexparser.Library)
    assert tex == expected['tex']
    assert [e.key for e in db.entries] == [e['ID'] for e in expected['entries']]
    for got, want in zip(db.entries, expected['entries']):
        assert _entry_fields(got) == _normalise(want), got.key


@pytest.mark.parametrize('case', sorted(CASES))
def test_create_bib_round_trips(refs, case, tmp_path):
    _, db = refs.get_opa(molecules=CASES[case]['molecules'])
    filename = tmp_path / 'refs.bib'
    pref.create_bib(db, str(filename))
    # writing twice must not change the shared entries in refs.bib_dict (e.g. add extra braces)
    pref.create_bib(db, str(filename))

    reread = bibtexparser.parse_file(str(filename))
    assert reread.failed_blocks == []
    assert [e.key for e in reread.entries] == [e.key for e in db.entries]
    for got, want in zip(reread.entries, db.entries):
        assert _entry_fields(got) == _entry_fields(want), got.key


def test_get_opa_needs_input(refs):
    with pytest.raises(Exception, match='Need to either'):
        refs.get_opa()


# ---------------------------------------------------------------------------
# @cite registry (no reference data needed)
# ---------------------------------------------------------------------------

def test_cite_registers_qualified_name():
    @pref.cite('10.0000/registry_a')
    def _registry_unique_func():
        pass

    key = f'{__name__}.test_cite_registers_qualified_name.<locals>._registry_unique_func'
    assert pref.all_citations()[key] == ('10.0000/registry_a',)
    assert _registry_unique_func.dois == ('10.0000/registry_a',)
    # qualified and short lookups agree
    assert pref.get_citations(key) == ('10.0000/registry_a',)
    assert pref.get_citations('_registry_unique_func') == ('10.0000/registry_a',)


def test_cite_short_name_collision():
    class A:
        @pref.cite('10.0000/collide_a')
        def _registry_collide(self):
            pass

    class B:
        @pref.cite('10.0000/collide_b')
        def _registry_collide(self):
            pass

    # both are kept, under different qualified names
    assert pref.get_citations(A._registry_collide.__module__ + '.' + A._registry_collide.__qualname__) == ('10.0000/collide_a',)
    assert pref.get_citations(B._registry_collide.__module__ + '.' + B._registry_collide.__qualname__) == ('10.0000/collide_b',)
    # an ambiguous short name raises instead of silently picking one
    with pytest.raises(ValueError, match='several cited functions'):
        pref.get_citations('_registry_collide')


def test_cite_uncited_and_parameterizations():
    import picaso.parameterizations  # registers the pt_/chem_/cloud_ citations
    assert pref.get_citations('not_a_cited_function') == ()
    assert pref.get_citations('pt_guillot') == ('10.1051/0004-6361/200913396',)
    assert pref.get_citations('picaso.parameterizations.Parameterize.pt_guillot') == ('10.1051/0004-6361/200913396',)


def test_cite_works_on_numba_and_staticmethod():
    from numba import jit

    @pref.cite('10.0000/numba')
    @jit(nopython=True)
    def _registry_jitted(x):
        return x + 1

    class C:
        @pref.cite('10.0000/static')
        @staticmethod
        def _registry_static():
            return 1

    assert _registry_jitted(1) == 2
    assert pref.get_citations('_registry_jitted') == ('10.0000/numba',)
    assert pref.get_citations('_registry_static') == ('10.0000/static',)
    assert C._registry_static() == 1


def test_cite_needs_a_doi():
    with pytest.raises(ValueError):
        pref.cite()


def test_format_references_lists_dois_not_function_names():
    from picaso.driver_ui.core.config_ops import format_references
    text = format_references({'temperature': {'pt_guillot': ['10.1051/0004-6361/200913396']},
                              'chemistry': {}, 'clouds': {'cloud_brewster_mie': ['10.1/a', '10.1/b']}})
    assert 'pt_guillot: https://doi.org/10.1051/0004-6361/200913396' in text
    assert 'cloud_brewster_mie: https://doi.org/10.1/a, https://doi.org/10.1/b' in text
    assert 'https://doi.org/pt_guillot' not in text
    assert 'Chemistry' not in text
    assert 'No citations found' in format_references({'temperature': {}, 'chemistry': {}, 'clouds': {}})


# ---------------------------------------------------------------------------
# @cite decorators in the code == the vetted list in reference_list.json
# ---------------------------------------------------------------------------

CITED_MODULES = ['analyze', 'climate', 'deq_chem', 'disco', 'driver', 'fluxes', 'fluxes_noalloc',
                 'justdoit', 'justplotit', 'optics', 'parameterizations', 'sonora']


def _registry():
    import importlib
    for mod in CITED_MODULES:
        importlib.import_module(f'picaso.{mod}')
    return {k: v for k, v in pref.all_citations().items() if k.startswith('picaso.')}


def test_specific_functions_match_cite_decorators(refs):
    """Every function in reference_list.json['specific_functions'] carries exactly those DOIs in @cite."""
    vetted = {k: tuple(v.values()) for k, v in refs.reflist['specific_functions'].items() if not k.startswith('_')}
    registry = _registry()
    missing = sorted(k for k in vetted if k not in registry)
    assert missing == [], f'listed in reference_list.json but not decorated with @cite: {missing}'
    wrong = {k: (registry[k], vetted[k]) for k in vetted if registry[k] != vetted[k]}
    assert wrong == {}, f'@cite DOIs differ from reference_list.json (code, json): {wrong}'


def test_cite_decorators_are_all_vetted(refs):
    """A new @cite must also be added to reference_list.json['specific_functions'] for review."""
    vetted = set(refs.reflist['specific_functions'])
    unvetted = sorted(k for k in _registry() if k not in vetted)
    assert unvetted == [], f'@cite added without an entry in reference_list.json: {unvetted}'


#`current` entries whose function citation is waiting on a paper without a DOI yet.
#retrievals: driver.retrieve will cite the PICASO v5 paper (not Mukherjee et al. 2021)
PENDING_CURRENT = {'retrievals'}


def test_current_references_are_covered_by_cite(refs):
    """Every paper in reference_list.json['current'] is carried by at least one @cite, so `current`
    can be retired once References builds method citations from the registry."""
    cited = {doi for dois in _registry().values() for doi in dois}
    uncovered = {}
    for label, ids in refs.reflist['current'].items():
        if label in PENDING_CURRENT:
            continue
        for ID in ([ids] if isinstance(ids, str) else ids):
            doi = refs.bib_dict[ID].fields_dict['doi'].value if 'doi' in refs.bib_dict[ID].fields_dict else None
            if doi not in cited:
                uncovered[label] = (ID, doi)
    assert uncovered == {}, f'current entries with no @cite carrying their DOI: {uncovered}'


# ---------------------------------------------------------------------------
# @cite DOIs -> references.bib entries
# ---------------------------------------------------------------------------

def test_every_cited_doi_has_a_bib_entry(refs):
    """Each DOI used in @cite resolves to exactly one references.bib entry (catches drift)."""
    cited = sorted({doi for dois in _registry().values() for doi in dois})
    missing = [doi for doi in cited if refs.bib_key(doi) is None]
    assert missing == [], f'@cite DOIs with no entry in references.bib: {missing}'


def test_bib_dois_are_unique(refs):
    from collections import Counter
    dois = Counter(e.fields_dict['doi'].value.strip().lower() for e in refs.bib_dict.values() if 'doi' in e.fields_dict)
    assert [d for d, n in dois.items() if n > 1] == []


def test_get_dois_returns_library_and_missing(refs):
    lib, missing = refs.get_dois(['10.1029/JD094iD13p16287', '10.1029/jd094id13p16287',  # same DOI, other case
                                  '10.0000/not-in-the-bib'])
    assert [e.key for e in lib.entries] == ['toon1989rapid']
    assert missing == ['10.0000/not-in-the-bib']


def test_bib_keys_are_unique_in_file():
    """bibtexparser silently keeps one copy of a duplicated key, so check the raw file."""
    import os
    from collections import Counter
    with open(os.path.join(os.environ['picaso_refdata'], 'references', 'references.bib')) as f:
        keys = re.findall(r'^@\w+\{([^,]+),', f.read(), flags=re.M)
    assert [k for k, n in Counter(keys).items() if n > 1] == []


# ---------------------------------------------------------------------------
# References for a run (Step 4): recording, feature labels, tables
# ---------------------------------------------------------------------------

def test_every_cite_has_a_feature_label():
    _registry()
    unlabelled = sorted(k for k in _registry() if not pref.FEATURES.get(k))
    assert unlabelled == [], f'@cite without feature=...: {unlabelled}'


def test_cited_setup_methods_record_their_use():
    """Each cited method on justdoit.inputs / Parameterize writes its own qualified name to the run record."""
    import inspect
    from picaso import justdoit as jdi
    from picaso.parameterizations import Parameterize
    missing = []
    for cls, module in [(jdi.inputs, 'picaso.justdoit'), (Parameterize, 'picaso.parameterizations')]:
        for name, func in vars(cls).items():
            if getattr(func, 'dois', None) is None or func.__name__ != name:   #skip aliases, e.g. flex_cloud
                continue
            qual = f'{module}.{cls.__name__}.{name}'
            if f"['{qual}'] = True" not in inspect.getsource(func):
                missing.append(qual)
    assert missing == [], f'cited setup methods that do not record their use: {missing}'


def test_spectrum_record_maps_to_cited_functions():
    registry = _registry()
    names = set()
    for dim in ('1d', '3d'):
        for calc in ('reflected', 'thermal', 'transmission', 'reflected+thermal'):
            for rt in ('toon', 'SH'):
                for raman in ('0', '1', '2'):
                    for opa in ('get_opacities', 'get_opacities_deq_onfly'):
                        names.update(pref.run_functions({f'spectrum|{dim}|{calc}|{rt}|{raman}|{opa}': True}))
    assert sorted(n for n in names if n not in registry) == []
    assert pref.run_functions({'spectrum|1d|reflected+thermal|SH|0|get_opacities': True}) == [
        'picaso.fluxes.get_reflected_SH', 'picaso.fluxes.get_thermal_SH', 'picaso.optics.compute_raman']
    assert pref.run_functions({'spectrum|1d|reflected|toon|1|get_opacities': True}) == [
        'picaso.fluxes_noalloc.get_reflected_1d', 'picaso.optics.raman_pollack']
    assert pref.run_functions({'spectrum|1d|reflected|toon|2|get_opacities': True}) == [
        'picaso.fluxes_noalloc.get_reflected_1d']
    assert pref.run_functions({'spectrum|3d|transmission|toon|1|get_opacities_deq_onfly': True}) == [
        'picaso.fluxes.get_transit_3d', 'picaso.optics.RetrieveCKs.mix_my_opacities_gasesfly']


def test_method_references_dedupe_and_order(refs):
    _registry()
    record = {'picaso.parameterizations.Parameterize.cloud_virga': True,   # calls inputs.virga: same paper
              'picaso.justdoit.inputs.virga': True,
              'spectrum|1d|thermal|toon|1|get_opacities': True}
    rows = pref.method_references(record, refs=refs)
    features = [r['feature'] for r in rows]
    assert features == ['Thermal emission', 'Thermal emission', 'Clouds (Virga)']   # RT first, virga once
    assert rows[0]['paper'] == 'Toon et al. 1989' and rows[0]['key'] == 'toon1989rapid'
    assert rows[-1]['function'] == 'Parameterize.cloud_virga'


def test_paper_label(refs):
    assert pref.paper_label(refs.bib_dict['Guillot2010']) == 'Guillot 2010'
    assert pref.paper_label(refs.bib_dict['Madhusudhan2009']) == 'Madhusudhan & Seager 2009'
    assert pref.paper_label(refs.bib_dict['Oklopcic2016']) == 'Oklopčić et al. 2016'


def test_doi_urls_are_normalised(refs):
    assert refs.bib_key('https://doi.org/10.1029/JD094iD13p16287') == 'toon1989rapid'
    assert pref.bare_doi('http://dx.doi.org/10.1088/0004-637X/750/1/74') == '10.1088/0004-637X/750/1/74'


def test_output_xarray_references_round_trip(mini_opacity, tmp_path):
    import xarray as xr
    from picaso import justdoit as jdi
    case = jdi.inputs()
    case.phase_angle(0)
    case.gravity(gravity=25, gravity_unit=jdi.u.Unit('m/(s**2)'))
    case.star(mini_opacity, 5000, 0, 4.0)
    case.atmosphere(filename=jdi.jupiter_pt(), sep=r'\s+')
    df = case.spectrum(mini_opacity, calculation='reflected', full_output=True)

    #default: no references saved, output unchanged
    assert 'method_references' not in jdi.output_xarray(df, case).attrs

    ds = jdi.output_xarray(df, case, get_method_references=True, get_opa_references=True,
                           savefile=str(tmp_path / 'model.nc'))
    table = jdi.display_references(ds)
    methods = [r for r in table.rows if r['section'] == 'Methods']
    #default raman=1 is the Pollack et al. 1986 approximation
    assert [r['feature'] for r in methods] == ['Reflected light', 'Reflected light', 'Raman scattering (Pollack approximation)']
    assert [r['paper'] for r in methods] == ['Toon et al. 1989', 'Batalha et al. 2019', 'Pollack et al. 1986']
    assert any(r['section'] == 'Opacities' and r['function'] == 'H2O' for r in table.rows)
    assert 'href="https://doi.org/10.1029/JD094iD13p16287"' in table._repr_html_()
    assert list(table.table.columns) == ['Section', 'Feature', 'Function', 'Paper', 'DOI']

    #saved file carries its references
    back = jdi.display_references(xr.load_dataset(tmp_path / 'model.nc'))
    assert back.rows == table.rows
    assert jdi.display_references(ds, show='methods').rows == methods

    #.bib with each paper once
    missing = table.to_bib(str(tmp_path / 'refs.bib'))
    assert missing == []
    lib = bibtexparser.parse_file(str(tmp_path / 'refs.bib'))
    assert {'toon1989rapid', 'batalha19'} <= {e.key for e in lib.entries}

    #without an xarray: the inputs class itself
    assert [r['feature'] for r in jdi.display_references(case).rows] == [r['feature'] for r in methods]


def test_display_references_needs_saved_references(mini_opacity):
    import xarray as xr
    from picaso import justdoit as jdi
    with pytest.raises(ValueError, match='get_method_references=True'):
        jdi.display_references(xr.Dataset())
    with pytest.raises(ValueError):
        jdi.display_references(xr.Dataset(), show='bad')
