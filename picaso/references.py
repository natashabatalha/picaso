"""
Zero-overhead citation tracking for PICASO functions and opacity references.

Functions are tagged with DOIs at *definition* time via the `@cite`
decorator below. The decorator only attaches metadata to the function
object and records it in a module-level registry -- it never wraps the
function, so calling a cited function costs exactly what calling the
undecorated function would cost (no added runtime overhead).

`@cite` says which papers a function needs. Which functions a run actually
used is recorded separately, by name, in `inputs.inputs['references']`:

- `justdoit.picaso` (the spectrum calculation) writes one entry describing
  the radiative-transfer setup (dimension, calculation, rt_method, raman,
  opacity method); `run_functions` turns it into function names later.
- Cited setup methods (`inputs.virga`, `inputs.guillot_pt`, the
  `Parameterize` ``pt_``/``chem_``/``cloud_`` functions, ...) write their own name.

Each is a single dict write in a call that takes milliseconds or more, and
nothing is recorded inside numba kernels or loops. The DOIs are only looked
up (from the `@cite` registry) when references are requested, e.g. by
`justdoit.output_xarray(..., get_method_references=True)` followed by
`justdoit.display_references(ds)`.

Driver runs can also get their references without running anything:
`driver.references(driver_file)` reads the TOML config to see which
``pt_``/``chem_``/``cloud_`` functions it selects.

To cite a new function anywhere in the codebase, decorate it::

    from .references import cite

    @cite('10.1051/0004-6361/200913396', feature='P–T profile (Guillot)')
    def pt_guillot(self, ...):
        ...

A function may carry more than one DOI (e.g. the framework it implements
plus the paper defining its exact equations). `feature` is the label shown
in reference tables: use "Category (variant)" so tables can group by
category, e.g. 'Clouds (Virga)'. Also add the function to
reference_list.json["specific_functions"] (checked by tests/test_references.py),
and, if it is a setup method on `justdoit.inputs` or `Parameterize`, record
its use (see `inputs.virga` for the one-line pattern).

Functions are registered under their fully qualified name
(`module.Class.function`, e.g. 'picaso.parameterizations.Parameterize.pt_guillot')
because short names repeat across the codebase (e.g. `get_reflected_1d` is
defined in both fluxes.py and fluxes_noalloc.py). `get_citations` accepts
either the qualified name or, when it is unambiguous, the short name
('pt_guillot'), which is how the driver and picaso-app look parameterizations up.

Put `@cite` outermost, above `@jit`, `@staticmethod`, etc. It works on numba
dispatchers, so jitted functions can be cited without changing them.

This module imports bibtexparser and pandas only when references are
requested, so `from .references import cite` costs nothing in any module.
"""

import os
import re
import json

#{qualified function name: (doi, ...)}
CITATIONS = {}


def bare_doi(doi):
    """DOI without a doi.org URL prefix, case kept (for display)."""
    return re.sub(r'^(https?://)?(dx\.)?doi\.org/', '', doi.strip(), flags=re.I)


def normalize_doi(doi):
    """Bare, lower-case DOI (DOIs are case-insensitive), for matching."""
    return bare_doi(doi).lower()
#{qualified function name: feature label, e.g. 'Reflected light'}
FEATURES = {}
#{short function name: [qualified function name, ...]}
_SHORT_NAMES = {}


def _qualified_name(func):
    """'module.Class.function' for a function, method, staticmethod or numba dispatcher."""
    target = getattr(func, '__func__', func)  #staticmethod/classmethod objects
    module = getattr(target, '__module__', None) or ''
    qualname = getattr(target, '__qualname__', None) or target.__name__
    return f'{module}.{qualname}' if module else qualname


def cite(*dois, feature=None):
    """
    Decorator that tags a function with one or more DOI references.

    Attaches metadata only (`.dois` and `.feature` attributes) and registers
    the function in the module-level CITATIONS registry under its qualified
    name -- it does not wrap or call the function, so there is no runtime
    cost to citing a function.

    Parameters
    ----------
    *dois : str
        One or more DOI strings, e.g. '10.1051/0004-6361/200913396'
    feature : str
        Label shown in reference tables, as "Category (variant)",
        e.g. 'Reflected light' or 'Clouds (Virga)'
    """
    if len(dois) == 0:
        raise ValueError('@cite needs at least one DOI')
    def decorator(func):
        func.dois = dois
        func.feature = feature
        key = _qualified_name(func)
        CITATIONS[key] = dois
        FEATURES[key] = feature
        short = key.rsplit('.', 1)[-1]
        keys = _SHORT_NAMES.setdefault(short, [])
        if key not in keys:
            keys.append(key)
        return func
    return decorator


def get_citations(func_name):
    """
    Look up the DOIs registered for a function (empty tuple if none).

    Parameters
    ----------
    func_name : str
        Qualified name ('picaso.parameterizations.Parameterize.pt_guillot')
        or short name ('pt_guillot'). A short name that matches more than one
        cited function with different DOIs raises a ValueError naming them,
        so pass the qualified name in that case.

    Returns
    -------
    tuple
        DOI strings
    """
    if func_name in CITATIONS:
        return CITATIONS[func_name]
    keys = _SHORT_NAMES.get(func_name, [])
    if len(keys) == 0:
        return ()
    dois = {CITATIONS[k] for k in keys}
    if len(dois) > 1:
        raise ValueError(f"'{func_name}' matches several cited functions with different DOIs: {keys}. "
                         "Pass the qualified name instead.")
    return dois.pop()


def _resolve(func_name):
    """Qualified name for a qualified or unambiguous short name (None if not cited)."""
    if func_name in CITATIONS:
        return func_name
    keys = _SHORT_NAMES.get(func_name, [])
    if len(keys) == 1:
        return keys[0]
    if len(keys) > 1:
        raise ValueError(f"'{func_name}' matches several cited functions: {keys}. Pass the qualified name instead.")
    return None


def get_feature(func_name):
    """
    Feature label of a cited function (e.g. 'Reflected light'), or None.

    Parameters
    ----------
    func_name : str
        Qualified or unambiguous short name, as in `get_citations`
    """
    key = _resolve(func_name)
    return FEATURES.get(key) if key else None


def docstring_citation_lines(obj, refs=None):
    """
    reStructuredText lines listing the papers a cited function needs, for the API docs
    (docs/conf.py adds them to each docstring with Sphinx's autodoc-process-docstring event).

    Parameters
    ----------
    obj : object
        Any object autodoc documents; only functions tagged with `@cite` give lines
    refs : References
        Optional, loaded References for paper names (e.g. 'Toon et al. 1989').
        Without it the bare DOIs are shown.

    Returns
    -------
    list of str
        empty if `obj` is not cited
    """
    dois = getattr(obj, 'dois', None)
    feature = getattr(obj, 'feature', None)
    if not dois:
        #e.g. the function under a cited staticmethod
        try:
            key = _qualified_name(obj)
        except Exception:
            return []
        dois, feature = CITATIONS.get(key), FEATURES.get(key)
    if not dois or not isinstance(dois, tuple):
        return []
    lines = ['', '.. rubric:: Cite', '']
    if feature:
        lines += [f'*{feature}*', '']
    for doi in dois:
        key = refs.bib_key(doi) if refs is not None else None
        label = paper_label(refs.bib_dict[key]) if key else doi
        #anonymous link (__): the same DOI appears under many functions
        lines.append(f'- {label}: `{doi} <https://doi.org/{doi}>`__')
    return lines + ['']


def all_citations():
    """
    Return the full citation registry as {qualified_function_name: (doi, ...)}.
    """
    return dict(CITATIONS)


class References(): 
    """
    Class structure to get references from PICASO
    """
    def __init__(self): 
        bibfile = os.path.join(os.environ['picaso_refdata'],'references','references.bib')
        reflist = os.path.join(os.environ['picaso_refdata'],'references','reference_list.json')
        # bibtexparser>=2: duplicate keys in the .bib are kept once (the
        # first occurrence) and the extras are reported in failed_blocks
        import bibtexparser
        bib_database = bibtexparser.parse_file(bibfile)

        #{ID: bibtexparser.model.Entry}
        self.bib_dict = bib_database.entries_dict
        #{lower-case doi: ID}, so @cite DOIs can be turned into bib entries
        self.doi_index = {}
        for ID, entry in self.bib_dict.items():
            if 'doi' in entry.fields_dict:
                self.doi_index.setdefault(normalize_doi(entry.fields_dict['doi'].value), ID)
        with open(reflist) as f:
            self.reflist = json.load(f)

    def bib_key(self, doi):
        """
        Bib key (ID) of the references.bib entry with this DOI, or None if there is none.
        """
        return self.doi_index.get(normalize_doi(doi))

    def get_dois(self, dois):
        """
        Bib entries for a list of DOIs (e.g. from `get_citations` or `all_citations`).

        Reference data is versioned separately from the code, so an older
        references.bib may not have an entry for a DOI that a newer `@cite`
        uses. Those DOIs are returned in `missing` instead of raising, so the
        caller can still print them as https://doi.org/ links.

        Parameters
        ----------
        dois : list of str
            DOI strings; duplicates are kept once, in order

        Returns
        -------
        bibtexparser.Library, list of str
            library holding each found entry once (pass it to `create_bib`),
            and the DOIs that have no entry in references.bib
        """
        from bibtexparser import Library
        keys, missing = [], []
        for doi in dict.fromkeys(dois):
            key = self.bib_key(doi)
            if key is None:
                missing.append(doi)
            elif key not in keys:
                keys.append(key)
        return Library([self.bib_dict[k] for k in keys]), missing

    def opacity_ids(self, molecules):
        """
        Opacity references for a list of molecules, including the CIA and
        continuum sources they imply (e.g. H2 → H2--H2).

        Parameters
        ----------
        molecules : list of str
            Molecule names, e.g. list(full_output['layer']['mixingratios'].keys())

        Returns
        -------
        dict
            {opacity source: bib ID or list of bib IDs}, as in reference_list.json
        """
        opacity_refs = self.reflist['opacities']
        all_opacity_refs_ids = {}
        for imol in molecules:
            for iref in opacity_refs.keys():
                if imol == iref: 
                    all_opacity_refs_ids[iref] = opacity_refs[iref]

        if "H2" in molecules:
            all_opacity_refs_ids['H2--H2'] = opacity_refs['H2--H2']
        if ("H2" in molecules) and ("He" in molecules):
            all_opacity_refs_ids['H2--He'] = opacity_refs['H2--He']
        if ("H2" in molecules) and ("N2" in molecules):
            all_opacity_refs_ids['H2--N2'] = opacity_refs['H2--N2']  
        if  ("H2" in molecules) and ("H" in molecules):
            all_opacity_refs_ids['H2--H'] = opacity_refs['H2--H']
        if  ("H2" in molecules) and ("CH4" in molecules):
            all_opacity_refs_ids['H2--CH4'] = opacity_refs['H2--CH4']
        if ("H-" in molecules):
            all_opacity_refs_ids['H-bf'] = opacity_refs['H-bf']
        if ("H" in molecules) and ("e-" in molecules):
            all_opacity_refs_ids['H-ff'] = opacity_refs['H-ff']
        if ("H2" in molecules) and ("e-" in molecules):
            all_opacity_refs_ids['H2-'] = opacity_refs['H2-']  
        return all_opacity_refs_ids

    def get_opa(self, full_output=None, molecules=[]):
        """
        Get opacities references based on full output or a list of molecules 

        Parameters
        ----------
        full_output : dict 
            Full output dictionary from picaso.spectrum e.g. (out['full_output'])
        molecules : list 
            list of string of molecules 

        Returns
        -------
        str, bibtexparser.Library
            latex formatted table, and a bib library holding each cited
            entry once (pass it to `create_bib` to write a .bib file)
        """
        opa_tex_start = r"""
        \begin{table*}
        \centering
        \begin{tabular}{c|c}
        """
        opa_tex_mid=r"""molXX &  \citet{ID} \\ 
        """
        opa_tex_end=r"""
            \end{tabular}
            \caption{Line lists used to make PICASO Opacities}
            \label{tab:opas}
        \end{table*}
        """


        opacity_refs = self.reflist['opacities']
        if not isinstance(full_output,type(None)):
            molecules = list(full_output['layer']['mixingratios'].keys())
        elif len(molecules) > 0: 
            molecules = molecules 
        else: 
            raise Exception('Need to either entire in a full_ouput or a list of molecules')

        all_opacity_refs_ids = self.opacity_ids(molecules)

        opa_tex=""""""
        all_ids = []
        for imol in all_opacity_refs_ids.keys():
            if isinstance(all_opacity_refs_ids[imol],str):
                #ged ids in string form for latex
                i_ids=all_opacity_refs_ids[imol]
                #get list of refs
                all_ids += [all_opacity_refs_ids[imol]]
            else: 
                i_ids=','.join(all_opacity_refs_ids[imol])
                all_ids += all_opacity_refs_ids[imol]

            opa_tex += opa_tex_mid.replace('ID',i_ids).replace('molXX',imol)

        opa_tex = opa_tex_start+opa_tex+opa_tex_end

        #several molecules can share a reference (e.g. the alkali lines)
        #so keep each entry once, in the order it is first cited
        unique_ids = list(dict.fromkeys(all_ids))
        missing = [ID for ID in unique_ids if ID not in self.bib_dict]
        if len(missing) > 0:
            raise KeyError(f'References {missing} are listed in reference_list.json but are not in references.bib')
        from bibtexparser import Library
        db = Library([self.bib_dict[ID] for ID in unique_ids])

        return opa_tex, db

def create_bib(bibdb, filename):
    """
    Creates bib file 
    
    Parameters
    ----------
    bibdb : bibtexparser.Library
        bib library, e.g. the second output of `References.get_opa`
    filename : str
        filename
    """
    import bibtexparser
    bibtexparser.write_file(filename, bibdb)


# ---------------------------------------------------------------------------
# References for a run: which cited functions it used, shown as a table
# ---------------------------------------------------------------------------

#first words of feature labels that stay capitalised mid-sentence (ReferenceTable.acknowledgement)
_PROPER_NAMES = {'Raman', 'Sonora'}

#display order of feature categories (the part of the label before "(")
_CATEGORY_ORDER = ['Reflected light', 'Thermal emission', 'Transmission', 'Stellar heterogeneity', 'Phase curves', 'Bond albedo',
                   'Raman scattering', 'Opacity mixing', 'Climate', 'Disequilibrium chemistry',
                   'Chemical equilibrium', 'Chemistry', 'Clouds', 'P–T profile', 'Sonora grid']


def _spectrum_functions(dimension, calculation, rt_method, raman, opacity_method):
    """Cited functions `justdoit.picaso` calls for one RT setup (mirrors its dispatch)."""
    funcs = []
    if dimension == '3d':
        if 'reflected' in calculation: funcs.append('picaso.fluxes.get_reflected_3d')
        if 'thermal' in calculation: funcs.append('picaso.fluxes.get_thermal_3d')
        if 'transmission' in calculation: funcs.append('picaso.fluxes.get_transit_3d')
    else:
        if 'reflected' in calculation:
            funcs.append('picaso.fluxes.get_reflected_SH' if rt_method == 'SH' else 'picaso.fluxes_noalloc.get_reflected_1d')
        if 'thermal' in calculation:
            funcs.append('picaso.fluxes.get_thermal_SH' if rt_method == 'SH' else 'picaso.fluxes.get_thermal_1d')
        if 'transmission' in calculation:
            funcs.append('picaso.fluxes.get_transit_1d')
    #reflected light is integrated over the visible disk (1d and 3d) with compress_disco
    if 'reflected' in calculation:
        funcs.append('picaso.disco.compress_disco')
    #raman=0 uses the Oklopcic et al. 2016 cross sections (compute_raman); 1 is the Pollack et al. 1986
    #approximation (raman_pollack); anything else turns Raman scattering off
    if 'reflected' in calculation and str(raman) == '0':
        funcs.append('picaso.optics.compute_raman')
    elif 'reflected' in calculation and str(raman) == '1':
        funcs.append('picaso.optics.raman_pollack')
    if opacity_method == 'get_opacities_deq_onfly':
        funcs.append('picaso.optics.RetrieveCKs.mix_my_opacities_gasesfly')
    return funcs


def run_functions(record):
    """
    Cited functions a run used, from its record (`inputs.inputs['references']`).

    Parameters
    ----------
    record : dict
        `case.inputs['references']`: qualified function names written by cited
        setup methods, plus one 'spectrum|dimension|calculation|rt_method|raman|opacity_method'
        entry per spectrum setup written by `justdoit.picaso`

    Returns
    -------
    list of str
        qualified function names, in the order they were first used
    """
    funcs = []
    for key in record:
        if key.startswith('spectrum|'):
            funcs += _spectrum_functions(*key.split('|')[1:])
        else:
            funcs.append(key)
    return list(dict.fromkeys(funcs))


_LATEX_ACCENTS = {r"{\`e}": 'è', r"{\'e}": 'é', r'{\v{c}}': 'č', r"{\'c}": 'ć', r'{\"o}': 'ö', r'{\"u}': 'ü',
                  r"{\'a}": 'á', r"{\'\i}": 'í', r'{\~n}': 'ñ', r'{\o}': 'ø', r'{\aa}': 'å', r'{\"a}': 'ä',
                  r"{\'o}": 'ó', r'{\v{s}}': 'š'}


def _plain(text):
    """Bib text → plain text for display (accents, braces, ties)."""
    for k, v in _LATEX_ACCENTS.items():
        text = text.replace(k, v)
    return ' '.join(text.replace('{', '').replace('}', '').replace('~', ' ').split())


def paper_label(entry):
    """
    Short label for a bib entry: 'Toon et al. 1989', 'Madhusudhan & Seager 2009' or 'Guillot 2010'.

    Parameters
    ----------
    entry : bibtexparser.model.Entry
    """
    fields = entry.fields_dict
    year = fields['year'].value if 'year' in fields else ''
    if 'author' not in fields:
        return f'{entry.key} {year}'.strip()
    authors = [a.strip() for a in fields['author'].value.replace('\n', ' ').split(' and ')]
    def family(a):
        return _plain(a.split(',')[0] if ',' in a else a.split()[-1])
    if len(authors) == 1:
        name = family(authors[0])
    elif len(authors) == 2:
        name = f'{family(authors[0])} & {family(authors[1])}'
    else:
        name = f'{family(authors[0])} et al.'
    return f'{name} {year}'.strip()


def _load_references():
    """References() if the reference data is available, else None (tables then show DOIs only)."""
    try:
        return References()
    except Exception:
        return None


def _display_name(func):
    """'picaso.justdoit.inputs.virga' → 'inputs.virga'; 'picaso.fluxes.get_thermal_1d' → 'fluxes.get_thermal_1d'."""
    parts = func.split('.')
    return '.'.join(parts[-2:]) if len(parts) > 3 else '.'.join(parts[1:])


def always_cite_references(refs=None):
    """
    Table rows for the papers cited for every PICASO model: one per integer version of
    the code, from reference_list.json["always_cite"] (empty for older reference data
    that does not have it).

    Parameters
    ----------
    refs : References
        Optional, reuse an already loaded References (reads references.bib)

    Returns
    -------
    list of dict
        rows with section ('PICASO'), feature, function (the version, e.g. 'PICASO 1'), paper, doi, key
    """
    refs = refs if refs is not None else _load_references()
    if refs is None:
        return []
    rows = []
    for version, doi in refs.reflist.get('always_cite', {}).items():
        if version.startswith('_'):
            continue
        key = refs.bib_key(doi)
        rows.append(dict(section='PICASO', feature='PICASO', function=version,
                         paper=paper_label(refs.bib_dict[key]) if key else doi, doi=doi, key=key))
    return rows


def method_references(record, refs=None, always_cite=True):
    """
    Table rows for the cited functions a run used.

    Functions with the same feature and DOIs (e.g. `inputs.virga` and
    `Parameterize.cloud_virga`, which calls it) are listed once.

    Parameters
    ----------
    record : dict or list
        `case.inputs['references']`, or a list of qualified function names
    refs : References
        Optional, reuse an already loaded References (reads references.bib)
    always_cite : bool
        Default True: start with the PICASO papers cited for every model
        (see `always_cite_references`)

    Returns
    -------
    list of dict
        rows with section, feature, function, paper, doi, key
    """
    funcs = run_functions(record) if isinstance(record, dict) else list(record)
    refs = refs if refs is not None else _load_references()
    seen, rows = set(), []
    for func in funcs:
        dois = CITATIONS.get(func)
        if not dois:
            continue
        feature = FEATURES.get(func) or ''
        if (feature, dois) in seen:
            continue
        seen.add((feature, dois))
        for doi in dois:
            key = refs.bib_key(doi) if refs is not None else None
            paper = paper_label(refs.bib_dict[key]) if key else doi
            rows.append(dict(section='Methods', feature=feature, function=_display_name(func),
                             paper=paper, doi=doi, key=key))
    category = lambda r: r['feature'].split(' (')[0]
    order = {c: i for i, c in enumerate(_CATEGORY_ORDER)}
    first = {}
    for i, r in enumerate(rows):
        first.setdefault(category(r), i)
    rows = sorted(rows, key=lambda r: (order.get(category(r), len(order)), first[category(r)]))
    return (always_cite_references(refs) if always_cite else []) + rows


def opacity_references(molecules, refs=None):
    """
    Table rows for the opacity line lists of a set of molecules (kept separate from methods).

    Parameters
    ----------
    molecules : list of str
        e.g. list(full_output['layer']['mixingratios'].keys())
    refs : References
        Optional, reuse an already loaded References

    Returns
    -------
    list of dict
        rows with section, feature, function, paper, doi, key
    """
    refs = refs if refs is not None else References()
    rows = []
    for source, ids in refs.opacity_ids(molecules).items():
        for key in ([ids] if isinstance(ids, str) else ids):
            entry = refs.bib_dict.get(key)
            doi = bare_doi(entry.fields_dict['doi'].value) if (entry is not None and 'doi' in entry.fields_dict) else None
            rows.append(dict(section='Opacities', feature='Opacity line lists', function=source,
                             paper=paper_label(entry) if entry is not None else key, doi=doi, key=key))
    return rows


class ReferenceTable():
    """
    References for a model, shown as a table: which function (or opacity source)
    needs which paper. Displays as an HTML table in notebooks and as text elsewhere.

    Attributes
    ----------
    rows : list of dict
        section ('Methods' or 'Opacities'), feature, function, paper, doi, key
    """
    _COLUMNS = {'PICASO': ('Version', 'Paper', 'DOI'),
                'Methods': ('Feature', 'Function', 'Paper', 'DOI'),
                'Opacities': ('Source', 'Paper', 'DOI')}
    _TITLES = {'PICASO': 'PICASO (cite for every model)', 'Methods': 'Methods used in this model',
               'Opacities': 'Opacity line lists'}

    def __init__(self, rows):
        self.rows = list(rows)

    @property
    def table(self):
        """pandas.DataFrame with one row per (function, paper)."""
        import pandas as pd
        return pd.DataFrame([{'Section': r['section'], 'Feature': r['feature'], 'Function': r['function'],
                              'Paper': r['paper'], 'DOI': r['doi']} for r in self.rows],
                            columns=['Section', 'Feature', 'Function', 'Paper', 'DOI'])

    @property
    def dois(self):
        """Each DOI once, in table order."""
        return list(dict.fromkeys(r['doi'] for r in self.rows if r['doi']))

    def to_bib(self, filename, refs=None):
        """
        Write a .bib file with every paper in the table once.

        Parameters
        ----------
        filename : str
        refs : References
            Optional, reuse an already loaded References

        Returns
        -------
        list of str
            DOIs that have no entry in references.bib (e.g. older reference data);
            cite those from https://doi.org/<doi>
        """
        from bibtexparser import Library
        refs = refs if refs is not None else References()
        keys, missing = [], []
        for r in self.rows:
            key = r['key'] if r['key'] in refs.bib_dict else (refs.bib_key(r['doi']) if r['doi'] else None)
            if key is None:
                if r['doi']: missing.append(r['doi'])
            elif key not in keys:
                keys.append(key)
        create_bib(Library([refs.bib_dict[k] for k in keys]), filename)
        return list(dict.fromkeys(missing))

    @staticmethod
    def _cite_keys(rows):
        """\\citet/\\citep argument for some rows: bib keys, or doi.org links for papers with no bib entry."""
        keys = list(dict.fromkeys(r['key'] for r in rows if r['key']))
        links = list(dict.fromkeys(r['doi'] for r in rows if not r['key'] and r['doi']))
        return keys, links

    def _groups(self, section, by):
        """{row[by]: [rows]} for one section, in table order."""
        out = {}
        for r in self.rows:
            if r['section'] == section:
                out.setdefault(r[by], []).append(r)
        return out

    def to_latex(self):
        """
        LaTeX tables (AASTeX/natbib \\citet) of the methods and of the opacity line
        lists in this table, using the bib keys written by `to_bib`. Papers that have
        no bib entry are given as doi.org links.

        Returns
        -------
        str
        """
        def cites(rows):
            keys, links = self._cite_keys(rows)
            return ', '.join(([f'\\citet{{{",".join(keys)}}}'] if keys else []) +
                             [f'\\url{{https://doi.org/{d}}}' for d in links])
        tables = []
        for section, by, header, caption, label in [
                ('Methods', 'feature', 'Feature', 'PICASO methods used in this work', 'tab:picaso_methods'),
                ('Opacities', 'function', 'Source', 'Line lists used to make PICASO opacities', 'tab:opas')]:
            groups = self._groups(section, by)
            if not groups:
                continue
            # no backslash inside the f-string braces: python < 3.12 does not allow it
            escaped_amp = r'\&'
            body = ''.join(f'{name.replace("&", escaped_amp)} & {cites(rows)} \\\\\n' for name, rows in groups.items())
            tables.append('\\begin{table*}\n\\centering\n\\begin{tabular}{l|l}\n'
                          f'{header} & Reference \\\\\n\\hline\n{body}'
                          f'\\end{{tabular}}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table*}}\n')
        return '\n'.join(tables)

    def acknowledgement(self):
        """
        A short LaTeX paragraph for a paper's methods section: the PICASO version and
        papers, each method with its papers, and a pointer to the opacity table from
        `to_latex` (label tab:opas). Edit it to fit your paper.

        Returns
        -------
        str
        """
        from ._version import __version__
        def citep(rows):
            keys, links = self._cite_keys(rows)
            return ' '.join(([f'\\citep{{{",".join(keys)}}}'] if keys else []) +
                            [f'(\\url{{https://doi.org/{d}}})' for d in links])
        def lower(name):
            #'Reflected light' -> 'reflected light', but keep names and acronyms ('Raman', 'P–T')
            if name.split(' ')[0] in _PROPER_NAMES or len(name) < 2 or not name[1].islower():
                return name
            return name[0].lower() + name[1:]
        version = __version__.split('+')[0]
        picaso = [r for r in self.rows if r['section'] == 'PICASO']
        text = f'We computed our models with PICASO v{version}' + (f' {citep(picaso)}' if picaso else '') + '.'
        methods = self._groups('Methods', 'feature')
        if methods:
            parts = [f'{lower(name)} {citep(rows)}' for name, rows in methods.items()]
            text += ' We used the following methods: ' + (', '.join(parts[:-1]) + ', and ' + parts[-1]
                                                          if len(parts) > 2 else ' and '.join(parts)) + '.'
        if self._groups('Opacities', 'function'):
            text += ' The opacity line lists are listed in Table~\\ref{tab:opas}.'
        return text

    def _sections(self):
        out = {}
        for r in self.rows:
            out.setdefault(r['section'], []).append(r)
        return out

    def __repr__(self):
        if not self.rows:
            return 'No references recorded.'
        lines = []
        for section, rows in self._sections().items():
            cols = ['feature', 'function'] if section == 'Methods' else ['function']
            table, last = [], None
            for r in rows:
                group = tuple(r[c] for c in cols)
                table.append([v if group != last else '' for v in group] + [r['paper'], r['doi'] or '(no DOI)'])
                last = group
            header = list(self._COLUMNS[section])
            widths = [max(len(str(x)) for x in col) for col in zip(header, *table)]
            fmt = lambda row: '  '.join(f'{str(v):<{w}}' for v, w in zip(row, widths)).rstrip()
            title = self._TITLES[section]
            lines += [title, fmt(header), fmt(['-' * w for w in widths])] + [fmt(row) for row in table] + ['']
        return '\n'.join(lines).rstrip()

    def _repr_html_(self):
        import html
        if not self.rows:
            return '<p>No references recorded.</p>'
        style = ('border-collapse:collapse;margin:0.5em 0;text-align:left;')
        cell = 'padding:2px 12px 2px 0;text-align:left;vertical-align:top;'
        out = []
        titles = self._TITLES
        for section, rows in self._sections().items():
            cols = self._COLUMNS[section]
            out.append(f'<p style="margin:0.8em 0 0.2em 0"><b>{titles[section]}</b></p><table style="{style}"><thead><tr>'
                       + ''.join(f'<th style="{cell}border-bottom:1px solid;">{c}</th>' for c in cols) + '</tr></thead><tbody>')
            last = None
            for r in rows:
                group = (r['feature'], r['function'])
                new = group != last
                top = 'border-top:1px solid rgba(128,128,128,0.35);' if (new and last is not None) else ''
                last = group
                link = (f'<a href="https://doi.org/{html.escape(r["doi"])}" target="_blank">{html.escape(r["doi"])}</a>'
                        if r['doi'] else '<i>no DOI</i>')
                if section == 'Methods':
                    first = [f'<b>{html.escape(r["feature"])}</b>' if new else '',
                             f'<code>{html.escape(r["function"])}</code>' if new else '']
                else:
                    first = [f'<b>{html.escape(r["function"])}</b>' if new else '']
                out.append('<tr>' + ''.join(f'<td style="{cell}{top}">{c}</td>' for c in first + [html.escape(r['paper']), link]) + '</tr>')
            out.append('</tbody></table>')
        return ''.join(out)
