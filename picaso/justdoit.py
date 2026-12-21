from .atmsetup import ATMSETUP, convert_to_simple, normalize_exclude_mol, is_gas_species
from .fluxes import get_reflected_3d , get_thermal_1d, get_thermal_3d, get_reflected_SH, get_thermal_SH,get_transit_1d, get_transit_3d, tidal_flux, SIGMA_SB
from .fluxes_noalloc import get_reflected_1d

from .climate import  namedtuple,run_chemeq_climate_workflow,run_diseq_climate_workflow
from .climate_log import ClimateReporter


from .wavelength import get_cld_input_grid
from .sonora import (SONORA_GRIDS, sonora_grid_options, find_sonora_spectrum, read_sonora_spectrum,
                     read_sonora_model, find_sonora_cloud, read_diamondback_pt, read_diamondback_cld, _detect_sonora_grid, _nearest_sonora_model,
                     SONORA_READERS)
from .optics import RetrieveOpacities, RetrieveOpacitiesHDF5, compute_opacity, RetrieveCKs, delta_eddington_numba
from .disco import get_angles_1d, get_angles_3d, get_phase_quadrature, compute_disco, compress_disco, compress_thermal, compute_transit_disco
from .justplotit import numba_cumsum, mean_regrid
from .build_3d_input import regrid_xarray, regrid_transit

try:
    from nimbus import Nimbus
except ImportError:
    Nimbus = None
from virga import justdoit as vj
from scipy.interpolate import UnivariateSpline, interp1d,RegularGridInterpolator
from scipy import special
from numpy import exp, sqrt,log
from numba import jit,njit
from scipy.io import FortranFile
import re
import gzip

import os
import glob
import pickle as pk
import numpy as np
_trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
import pandas as pd
import copy
import functools
import json
import tempfile
import warnings

from synphot.models import Empirical1D
from synphot import SourceSpectrum
import stsynphot as sts

import astropy.units as u
import astropy.constants as c
from astropy.utils.misc import JsonCustomEncoder
import math
import xarray as xr
from joblib import Parallel, delayed, cpu_count
import h5py
from .references import cite, ReferenceTable, method_references, opacity_references, _load_references

# #testing error tracker
# from loguru import logger 
__refdata__ = os.environ.get('picaso_refdata')
from ._version import __version__
from . import paths as _paths

LODDERS2020_C_TO_O = 0.54939759398


def _molecule_has_continuum_support(opacityclass, simple_name, active_simple_names):
    if simple_name == 'H-' and 'H-bf' in opacityclass.avail_continuum:
        return True
    if simple_name == 'H' and 'H-ff' in opacityclass.avail_continuum:
        return True
    if simple_name == 'H2' and 'H2-' in opacityclass.avail_continuum:
        return True
    for other in active_simple_names:
        if simple_name + other in opacityclass.avail_continuum:
            return True
    return False


def _warn_for_exclude_requests(atm, exclude_mol, opacityclass):
    if not exclude_mol:
        return

    active_simple_names = {convert_to_simple(molecule) for molecule in atm.molecules}
    for molecule, requested_types in exclude_mol.items():
        simple_name = convert_to_simple(molecule)

        if requested_types.get('line', False):
            if molecule not in opacityclass.molecules and simple_name not in opacityclass.molecules:
                atm.add_warnings(
                    f"You requested line-opacity exclusion for {molecule}, but the available line opacities are {opacityclass.molecules}."
                )

        if requested_types.get('continuum', False):
            if simple_name not in active_simple_names or not _molecule_has_continuum_support(opacityclass, simple_name, active_simple_names):
                atm.add_warnings(
                    f"You requested continuum-opacity exclusion for {molecule}, but no matching continuum opacity is active in this calculation."
                )

        if requested_types.get('rayleigh', False):
            if simple_name not in opacityclass.rayleigh_molecules:
                atm.add_warnings(
                    f"You requested Rayleigh-opacity exclusion for {molecule}, but the available Rayleigh molecules are {opacityclass.rayleigh_molecules}."
                )

#importing works without the reference data, so that picaso.data can download it;
#opannection and inputs raise a clear error if it is still missing when they are called
if not _paths.refdata_ok(__refdata__):
    warnings.warn(_paths.missing_refdata_message())
else:
    ref_v = json.load(open(os.path.join(__refdata__,'config.json'))).get('version',2.3)
    
    if (__version__ != str(ref_v)) and (str(ref_v) not in __version__): 
        #will not apply warning to changes at the X.X.1 level (e.g., no warning for incompatilitibies for 4.0.1 vs 4.0). This means reference data changes must always assume new tenth decimal increase in version)
        msg = f"Your code version is {__version__} but your reference data version is {ref_v}. For some functionality you may experience Keyword errors. Please download the newest ref version or update your code: https://github.com/natashabatalha/picaso/tree/master/reference"
        warnings.warn(msg)


if _paths.refdata_ok(__refdata__) and not os.path.exists(os.environ.get('PYSYN_CDBS', '')):
    warnings.warn("The stellar grids (PYSYN_CDBS) were not found. Brown dwarf models do not need them; exoplanet models that use star(temp=..., metal=..., logg=...) do. To add them: picaso-data setup --bundle default-planet. If you already have them, set PYSYN_CDBS to the folder that contains grid/ before importing picaso.")

#hello peter

def picaso(bundle,opacityclass, dimension = '1d',calculation='reflected', 
    full_output=False, plot_opacity= False, as_dict=True):
    """
    Currently top level program to run albedo code 
    Parameters 
    ----------
    bundle : dict 
        This input dict is built by loading the input = `justdoit.load_inputs()` 
    opacityclass : class
        Opacity class from `justdoit.opannection`
    dimension : str 
        (Optional) Dimensions of the calculation. Default = '1d'. But '3d' is also accepted. 
        In order to run '3d' calculations, user must build 3d input (see tutorials)
    full_output : bool 
        (Optional) Default = False. Returns atmosphere class, which enables several 
        plotting capabilities. 
    plot_opacity : bool 
        (Optional) Default = False, Creates pop up of the weighted opacity
    as_dict : bool 
        (Optional) Default = True. If true, returns a condensed dictionary to the user. 
        If false, returns the atmosphere class, which can be used for debugging. 
        The class is clunky to navigate so if you are consiering navigating through this, ping one of the 
        developers. 
    Return
    ------
    dictionary with albedos or fluxes or both (depending on what calculation type)
    """
    inputs = bundle.inputs

    wno = opacityclass.wno
    nwno = opacityclass.nwno
    ngauss = opacityclass.ngauss
    gauss_wts = opacityclass.gauss_wts #for opacity

    #check to see if we are running in test mode
    test_mode = inputs['test_mode']

    ############# DEFINE ALL APPROXIMATIONS USED IN CALCULATION #############
    #see class `inputs` attribute `approx`
    #what rt method are we using?? 
    rt_method = inputs['approx']['rt_method'] #either toon or spherical harmonics
    
    #USED by all RT
    stream = inputs['approx']['rt_params']['common']['stream']
    #parameters needed for the two term hg phase function. 
    #Defaults are set in config.json
    f = inputs['approx']['rt_params']['common']['TTHG_params']['fraction']
    frac_a = f[0]
    frac_b = f[1]
    frac_c = f[2]
    constant_back = inputs['approx']['rt_params']['common']['TTHG_params']['constant_back']
    constant_forward = inputs['approx']['rt_params']['common']['TTHG_params']['constant_forward']
    raman_approx =inputs['approx']['rt_params']['common']['raman']
    #record the RT setup so references.run_functions can name the cited functions this run used
    #(one dict write; nothing is recorded inside the RT loops)
    inputs.setdefault('references', {})['|'.join(('spectrum', dimension, calculation, rt_method, str(raman_approx),
        getattr(getattr(opacityclass, 'get_opacities', None), '__name__', '')))] = True
    #define delta eddington approximinations 
    delta_eddington = inputs['approx']['rt_params']['common']['delta_eddington']
    #only reflected light reads the delta-eddington corrected opacities from compute_opacity.
    #toon thermal and transmission use the uncorrected (_OG) ones, and SH thermal builds its own
    #from W0_no_raman (see the thermal block), so skip building the corrected arrays for them:
    #same spectrum, five fewer nlayer x nwave arrays in memory
    delta_eddington_opacity = delta_eddington and ('reflected' in calculation)


    #USED in TOON (if being used)
    single_phase = inputs['approx']['rt_params']['toon']['single_phase']
    toon_coefficients = inputs['approx']['rt_params']['toon']['toon_coefficients']
    multi_phase = inputs['approx']['rt_params']['toon']['multi_phase']

    #USED in SH (if being used)
    single_form = inputs['approx']['rt_params']['SH']['single_form']
    w_single_form = inputs['approx']['rt_params']['SH']['w_single_form']
    w_multi_form = inputs['approx']['rt_params']['SH']['w_multi_form']
    psingle_form = inputs['approx']['rt_params']['SH']['psingle_form']
    w_single_rayleigh = inputs['approx']['rt_params']['SH']['w_single_rayleigh']
    w_multi_rayleigh = inputs['approx']['rt_params']['SH']['w_multi_rayleigh']
    psingle_rayleigh = inputs['approx']['rt_params']['SH']['psingle_rayleigh']
    calculate_fluxes = inputs['approx']['rt_params']['SH']['calculate_fluxes']


    #for patchy clouds
    do_holes = inputs['clouds'].get('do_holes',False)
    if do_holes == True:
        fhole = inputs['clouds']['fhole']
        fthin_cld = inputs['clouds']['fthin_cld']

    #save level fluxes in addition to the top of atmosphere fluxes?
    #default is false
    get_lvl_flux = inputs['approx'].get('get_lvl_flux',False)
    #level fluxes as energies integrated over each wavenumber bin (climate convention)?
    integrated_energy = inputs['approx'].get('integrated_energy',False)


    #pressure assumption
    p_reference =  inputs['approx']['p_reference']

    ############# DEFINE ALL GEOMETRY USED IN CALCULATION #############
    #see class `inputs` attribute `phase_angle`
    

    #phase angle 
    phase_angle = inputs['phase_angle']
    #get geometry
    geom = inputs['disco']

    #options that only the 1d calculation supports
    if dimension == '3d':
        if get_lvl_flux:
            raise Exception('Level fluxes (approx(get_lvl_flux=True)) are only computed for 1d calculations.')
        if geom.get('num_gangle') == 1:
            raise Exception('phase_angle(num_gangle=1) is a single 1d column (for reflected-light energy budgets). '
                'It cannot be used for 3d calculations.')
        if do_holes:
            warnings.warn('Patchy clouds (do_holes) are only computed for 1d calculations; '
                'this 3d calculation uses the full cloud profile.')

    ng, nt = geom['num_gangle'], geom['num_tangle']
    gangle,gweight,tangle,tweight = geom['gangle'], geom['gweight'],geom['tangle'], geom['tweight']
    lat, lon = geom['latitude'], geom['longitude']
    cos_theta = geom['cos_theta']
    ubar0, ubar1 = geom['ubar0'], geom['ubar1']
   # ubar1 = np.array([[-.99999],[-0.5],[0.5],[1.]])
   # ubar0 = np.array([[1/np.sqrt(2)],[1/np.sqrt(2)],[1/np.sqrt(2)],[1/np.sqrt(2)]])
   # ng = 4; nt = 1

    #set star parameters
    radius_star = inputs['star']['radius']

    #need to account for case where there is no star
    if 'nostar' in inputs['star']['database']:
        F0PI = np.zeros(opacityclass.nwno) + 1.0
        stellar_flux = np.zeros(opacityclass.nwno) + 1.0
    else:
        F0PI = inputs['star']['relative_flux']#opacityclass.relative_flux
        stellar_flux = inputs['star']['flux']#opacityclass.unshifted_stellar_spec

    b_top = 0.
    #semi major axis
    sa = inputs['star']['semi_major']

    #begin atm setup
    atm = ATMSETUP(inputs)


    #Add inputs to class 
    atm.surf_reflect = inputs.get('surface_reflect',np.zeros(nwno)) #default no hard surface if it has not been defined
    atm.hard_surface = inputs.get('hard_surface',0)#0=no hard surface, 1=hard surface
    atm.wavenumber = wno
    atm.planet.gravity = inputs['planet']['gravity']
    atm.planet.radius = inputs['planet']['radius']
    atm.planet.mass = inputs['planet']['mass']
    atm.get_lvl_flux=get_lvl_flux

    if dimension == '1d':
        atm.get_profile()
    elif dimension == '3d':
        atm.get_profile_3d()

    #now can get these 
    atm.get_mmw()
    atm.get_density()
    atm.get_altitude(p_reference = p_reference)#will calculate altitude if r and m are given (opposed to just g)
    atm.get_column_density()

    #gets both continuum and needed rayleigh cross sections 
    #relies on continuum molecules are added into the opacity 
    #database. Rayleigh molecules are all in `rayleigh.py` 
    exclude_mol = normalize_exclude_mol(inputs['atmosphere']['exclude_mol'])
    _warn_for_exclude_requests(atm, exclude_mol, opacityclass)

    atm.get_needed_continuum(opacityclass.rayleigh_molecules,
                             opacityclass.avail_continuum,
                             exclude_mol=exclude_mol)

    #get cloud properties, if there are any and put it on current grid 
    atm.get_clouds(wno)

    #Make sure that all molecules are in opacityclass. If not, remove them and add warning
    no_opacities = [i for i in atm.molecules if i not in opacityclass.molecules]
    atm.add_warnings('I found chemistry for these but I do not have computed individual line opacities (not including continuum) for: '+','.join(no_opacities))
    atm.molecules = np.array([ x for x in atm.molecules if x not in no_opacities ])
    
    #opacity assumptions
    get_opacities = opacityclass.get_opacities

    nlevel = atm.c.nlevel
    nlayer = atm.c.nlayer
    

    if dimension == '1d':
        #lastly grab needed opacities for the problem
        get_opacities(atm,exclude_mol=exclude_mol)
        #only need to get opacities for one pt profile

        #There are two sets of dtau,tau,w0,g in the event that the user chooses to use delta-eddington
        #We use HG function for single scattering which gets the forward scattering/back scattering peaks 
        #well. We only really want to use delta-edd for multi scattering legendre polynomials. 

        DTAU, TAU, W0, COSB,ftau_cld, ftau_ray,GCOS2, DTAU_OG, TAU_OG, W0_OG, COSB_OG, W0_no_raman, f_deltaM= compute_opacity(
            atm, opacityclass, ngauss=ngauss, stream=stream, delta_eddington=delta_eddington_opacity,test_mode=test_mode,raman=raman_approx,
            full_output=full_output, plot_opacity=plot_opacity,
            free_opacities=(not do_holes)) #the clear patch below still needs the per-species opacities

        #do we want soem clear patches ? If so, specify the thining through fthin where=0 is a fully clear patch
        if do_holes:
            DTAU_clear, TAU_clear, W0_clear, COSB_clear,ftau_cld_clear, ftau_ray_clear,GCOS2_clear, DTAU_OG_clear, TAU_OG_clear, W0_OG_clear, COSB_OG_clear, \
                W0_no_raman_clear, f_deltaM= compute_opacity(
                atm, opacityclass, ngauss=ngauss, stream=stream, delta_eddington=delta_eddington_opacity,test_mode=test_mode,raman=raman_approx,
                full_output=full_output, plot_opacity=plot_opacity, fthin_cld = fthin_cld, do_holes = True,
                free_opacities=True)
        
        if  'reflected' in calculation:
            xint_at_top = 0 
            #level fluxes are summed over the correlated-k gauss points, so start them once here
            if get_lvl_flux: 
                atm.lvl_output_reflected = dict(flux_minus=0, flux_plus=0, flux_minus_mdpt=0, flux_plus_mdpt=0)
            for ig in range(ngauss): # correlated - loop (which is different from gauss-tchevychev angle)
                nlevel = atm.c.nlevel

                if rt_method == 'SH':
                    (xint, flux_out)  = get_reflected_SH(nlevel, nwno, ng, nt, 
                                    DTAU[:,:,ig], TAU[:,:,ig], W0[:,:,ig], COSB[:,:,ig], 
                                    ftau_cld[:,:,ig], ftau_ray[:,:,ig], f_deltaM[:,:,ig],
                                    DTAU_OG[:,:,ig], TAU_OG[:,:,ig], W0_OG[:,:,ig], COSB_OG[:,:,ig], 
                                    atm.surf_reflect, ubar0, ubar1, cos_theta, F0PI, 
                                    w_single_form, w_multi_form, psingle_form, 
                                    w_single_rayleigh, w_multi_rayleigh, psingle_rayleigh,
                                    frac_a, frac_b, frac_c, constant_back, constant_forward, 
                                    stream, b_top=b_top, single_form=single_form,
                                    get_toa_intensity=1, get_lvl_flux=int(get_lvl_flux)) 
                    flux_minus_all_v, flux_plus_all_v, flux_minus_midpt_all_v, flux_plus_midpt_all_v = flux_out
                #only other rt scheme is toon right now 
                else:
                    xint,lvl_fluxes = get_reflected_1d(nlevel, wno,nwno,ng,nt,
                                    DTAU[:,:,ig], TAU[:,:,ig], W0[:,:,ig], COSB[:,:,ig],
                                    GCOS2[:,:,ig],ftau_cld[:,:,ig],ftau_ray[:,:,ig],
                                    DTAU_OG[:,:,ig], TAU_OG[:,:,ig], W0_OG[:,:,ig], COSB_OG[:,:,ig],
                                    atm.surf_reflect, ubar0,ubar1,cos_theta, F0PI,
                                    single_phase,multi_phase,
                                    frac_a,frac_b,frac_c,constant_back,constant_forward,
                                    get_toa_intensity=1,get_lvl_flux=int(get_lvl_flux),
                                    toon_coefficients=toon_coefficients,b_top=b_top)
                    
                    flux_minus_all_v, flux_plus_all_v, flux_minus_midpt_all_v, flux_plus_midpt_all_v = lvl_fluxes

                    if do_holes == True:
                        xint_clear, out_ref_fluxes_clear = get_reflected_1d(nlevel, wno,nwno,ng,nt,
                                DTAU_clear[:,:,ig], TAU_clear[:,:,ig], W0_clear[:,:,ig], COSB_clear[:,:,ig],
                                GCOS2_clear[:,:,ig],ftau_cld_clear[:,:,ig],ftau_ray_clear[:,:,ig],
                                DTAU_OG_clear[:,:,ig], TAU_OG_clear[:,:,ig], W0_OG_clear[:,:,ig], COSB_OG_clear[:,:,ig],
                                atm.surf_reflect, ubar0,ubar1,cos_theta, F0PI,
                                single_phase,multi_phase,
                                frac_a,frac_b,frac_c,constant_back,constant_forward, 
                                get_toa_intensity=1, get_lvl_flux=int(get_lvl_flux),
                                toon_coefficients=toon_coefficients,b_top=b_top)
                    
                        flux_minus_all_v_clear, flux_plus_all_v_clear, flux_minus_midpt_all_v_clear, flux_plus_midpt_all_v_clear = out_ref_fluxes_clear
                        
                        #weighted average of cloudy and clearsky
                        flux_plus_midpt_all_v = (1.0 - fhole)* flux_plus_midpt_all_v + fhole * flux_plus_midpt_all_v_clear
                        flux_minus_midpt_all_v = (1.0 - fhole)* flux_minus_midpt_all_v + fhole * flux_minus_midpt_all_v_clear
                        flux_plus_all_v = (1.0 - fhole)* flux_plus_all_v + fhole * flux_plus_all_v_clear
                        flux_minus_all_v = (1.0 - fhole)* flux_minus_all_v + fhole * flux_minus_all_v_clear
                        xint = (1.0 - fhole)* xint + fhole * xint_clear

                xint_at_top += xint*gauss_wts[ig]

                if get_lvl_flux: 
                    atm.lvl_output_reflected['flux_minus']+=flux_minus_all_v*gauss_wts[ig]
                    atm.lvl_output_reflected['flux_plus']+=flux_plus_all_v*gauss_wts[ig]
                    atm.lvl_output_reflected['flux_minus_mdpt']+=flux_minus_midpt_all_v*gauss_wts[ig]
                    atm.lvl_output_reflected['flux_plus_mdpt']+=flux_plus_midpt_all_v*gauss_wts[ig]
            if full_output: 
                atm.xint_at_top = xint_at_top

        
        if 'thermal' in calculation:
            if geom['num_gangle'] == 1:
                raise Exception("phase_angle(num_gangle=1) is a single column at mu = 0.5, which is only for "
                    "reflected light: the thermal source function is singular at mu = 0.5. Use phase_angle(0) "
                    "for thermal emission (see the Level_Fluxes tutorial).")
            #use toon method (and tridiagonal matrix solver) to get net cumulative fluxes 
            flux_at_top = 0 

            #the spectrum always uses the monochromatic blackbody. requested level fluxes come from the 
            #same call, unless integrated_energy=True: then they need a second call with the blackbody 
            #integrated over each wavenumber bin (the climate convention). the spectrum never changes
            lvl_in_spectrum_call = get_lvl_flux and (not integrated_energy)
            lvl_in_separate_call = get_lvl_flux and integrated_energy
            if get_lvl_flux: 
                atm.lvl_output_thermal = dict(flux_minus=0, flux_plus=0, flux_minus_mdpt=0, flux_plus_mdpt=0)
            #bin widths, only used by the integrated blackbody
            delta_wno = getattr(opacityclass,'delta_wno', np.concatenate((np.diff(wno),[np.diff(wno)[-1]])))

            if rt_method == 'SH':
                #SH thermal uses delta-M scaled opacities (it follows DISORT), toon thermal does not
                #(it follows the EGP code). scale from W0_no_raman, not W0: raman only applies to
                #scattered starlight, so it must not change thermal emission (as in toon thermal)
                if delta_eddington:
                    DTAU_TH, TAU_TH, W0_TH, COSB_TH, _ = delta_eddington_numba(DTAU_OG, W0_no_raman, COSB_OG, stream)
                else:
                    DTAU_TH, TAU_TH, W0_TH, COSB_TH = DTAU_OG, TAU_OG, W0_no_raman, COSB_OG

            for ig in range(ngauss): # correlated-k - loop (which is different from gauss-tchevychev angle)
                
                #remember all OG values (e.g. no delta eddington correction) go into thermal as well as 
                #the uncorrected raman single scattering 
                if rt_method == 'toon':
                    flux,lvl_fluxes  = get_thermal_1d(nlevel, wno,nwno,ng,nt,atm.level['temperature'],
                                                        DTAU_OG[:,:,ig], W0_no_raman[:,:,ig], COSB_OG[:,:,ig], 
                                                        atm.level['pressure'],ubar1,
                                                        atm.surf_reflect, atm.hard_surface,
                                                        delta_wno, integrated_energy=False, get_lvl_flux=lvl_in_spectrum_call)
                    if do_holes == True:
                        #clearsky case
                        flux_clear,lvl_fluxes_clear = get_thermal_1d(nlevel, wno,nwno,ng,nt,atm.level['temperature'],
                                                    DTAU_OG_clear[:,:,ig], W0_no_raman_clear[:,:,ig], COSB_OG_clear[:,:,ig], 
                                                    atm.level['pressure'],ubar1,
                                                    atm.surf_reflect, atm.hard_surface,
                                                    delta_wno, integrated_energy=False, get_lvl_flux=lvl_in_spectrum_call)
                        flux = (1.0 - fhole)*flux + fhole * flux_clear

                    if lvl_in_separate_call:
                        _,lvl_fluxes  = get_thermal_1d(nlevel, wno,nwno,ng,nt,atm.level['temperature'],
                                                        DTAU_OG[:,:,ig], W0_no_raman[:,:,ig], COSB_OG[:,:,ig], 
                                                        atm.level['pressure'],ubar1,
                                                        atm.surf_reflect, atm.hard_surface,
                                                        delta_wno, integrated_energy=True, get_lvl_flux=True)
                        if do_holes == True:
                            _,lvl_fluxes_clear = get_thermal_1d(nlevel, wno,nwno,ng,nt,atm.level['temperature'],
                                                    DTAU_OG_clear[:,:,ig], W0_no_raman_clear[:,:,ig], COSB_OG_clear[:,:,ig], 
                                                    atm.level['pressure'],ubar1,
                                                    atm.surf_reflect, atm.hard_surface,
                                                    delta_wno, integrated_energy=True, get_lvl_flux=True)

                    if get_lvl_flux:
                        flux_minus_all_i, flux_plus_all_i, flux_minus_midpt_all_i, flux_plus_midpt_all_i = lvl_fluxes
                        if do_holes == True:
                            flux_minus_all_i_clear, flux_plus_all_i_clear, flux_minus_midpt_all_i_clear, flux_plus_midpt_all_i_clear= lvl_fluxes_clear

                            #weighted average of cloudy and clearsky
                            flux_plus_midpt_all_i = (1.0 - fhole)* flux_plus_midpt_all_i + fhole * flux_plus_midpt_all_i_clear
                            flux_minus_midpt_all_i = (1.0 - fhole)* flux_minus_midpt_all_i + fhole * flux_minus_midpt_all_i_clear
                            flux_plus_all_i = (1.0 - fhole)* flux_plus_all_i + fhole * flux_plus_all_i_clear
                            flux_minus_all_i = (1.0 - fhole)* flux_minus_all_i + fhole * flux_minus_all_i_clear


                elif rt_method == 'SH':
                    sh_args = (nlevel, wno, nwno, ng, nt, atm.level['temperature'],
                                DTAU_TH[:,:,ig], TAU_TH[:,:,ig], W0_TH[:,:,ig], COSB_TH[:,:,ig], 
                                DTAU_OG[:,:,ig], TAU_OG[:,:,ig], W0_OG[:,:,ig], 
                                W0_no_raman[:,:,ig], COSB_OG[:,:,ig], 
                                atm.level['pressure'], ubar1, 
                                atm.surf_reflect, stream, atm.hard_surface, delta_wno)
                    flux, lvl_fluxes = get_thermal_SH(*sh_args, integrated_energy=False, get_lvl_flux=lvl_in_spectrum_call)
                    if lvl_in_separate_call:
                        _, lvl_fluxes = get_thermal_SH(*sh_args, integrated_energy=True, get_lvl_flux=True)
                    if get_lvl_flux:
                        flux_minus_all_i, flux_plus_all_i, flux_minus_midpt_all_i, flux_plus_midpt_all_i = lvl_fluxes

                if get_lvl_flux: 
                    #ck-table gauss points 
                    atm.lvl_output_thermal['flux_minus']+=flux_minus_all_i*gauss_wts[ig]
                    atm.lvl_output_thermal['flux_plus']+=flux_plus_all_i*gauss_wts[ig]
                    atm.lvl_output_thermal['flux_minus_mdpt']+=flux_minus_midpt_all_i*gauss_wts[ig]
                    atm.lvl_output_thermal['flux_plus_mdpt']+=flux_plus_midpt_all_i*gauss_wts[ig]
                
                #ck-table gauss points 
                flux_at_top += flux*gauss_wts[ig]
                
                
            #if full output is requested add in flux at top for 3d plots
            if full_output: 
                atm.flux_at_top = flux_at_top

        
        if 'transmission' in calculation:
            rprs2 = 0 
            for ig in range(ngauss): # correlated - loop (which is different from gauss-tchevychev angle)

                rprs2_g = get_transit_1d(atm.level['z'],atm.level['dz'],
                                  nlevel, nwno, radius_star, atm.layer['mmw'], 
                                  atm.c.k_b, atm.c.amu, atm.level['pressure'], 
                                  atm.level['temperature'], atm.layer['colden'],
                                  DTAU_OG[:,:,ig])
                
                if do_holes: 
                    rprs2_g_clear = get_transit_1d(atm.level['z'],atm.level['dz'],
                                  nlevel, nwno, radius_star, atm.layer['mmw'], 
                                  atm.c.k_b, atm.c.amu, atm.level['pressure'], 
                                  atm.level['temperature'], atm.layer['colden'],
                                  DTAU_OG_clear[:,:,ig])
                    rprs2_g = (1.0 - fhole)*rprs2_g + fhole * rprs2_g_clear
                
                rprs2 += rprs2_g*gauss_wts[ig]
    elif dimension == '3d':
        #setup zero array to fill with opacities
        TAU_3d = np.zeros((nlevel, nwno, ng, nt, ngauss))
        DTAU_3d = np.zeros((nlayer, nwno, ng, nt, ngauss))
        W0_3d = np.zeros((nlayer, nwno, ng, nt, ngauss))
        COSB_3d = np.zeros((nlayer, nwno, ng, nt, ngauss))
        GCOS2_3d = np.zeros((nlayer, nwno, ng, nt, ngauss))
        FTAU_CLD_3d = np.zeros((nlayer, nwno, ng, nt, ngauss))
        FTAU_RAY_3d = np.zeros((nlayer, nwno, ng, nt, ngauss))

        #these are the unchanged values from delta-eddington
        TAU_OG_3d = np.zeros((nlevel, nwno, ng, nt, ngauss))
        DTAU_OG_3d = np.zeros((nlayer, nwno, ng, nt, ngauss))
        W0_OG_3d = np.zeros((nlayer, nwno, ng, nt, ngauss))
        COSB_OG_3d = np.zeros((nlayer, nwno, ng, nt, ngauss))
        #this is the single scattering without the raman correction 
        #used for the thermal caclulation
        W0_no_raman_3d = np.zeros((nlayer, nwno, ng, nt, ngauss))

        #pressure and temperature 
        TLEVEL_3d = np.zeros((nlevel, ng, nt))
        PLEVEL_3d = np.zeros((nlevel, ng, nt))

        #if users want to retain all the individual opacity info they can here 
        if full_output:
            TAUGAS_3d = np.zeros((nlayer, nwno, ng, nt, ngauss))
            TAUCLD_3d = np.zeros((nlayer, nwno, ng, nt, ngauss))
            TAURAY_3d = np.zeros((nlayer, nwno, ng, nt, ngauss))  

        #get opacities at each facet
        #sample MPI code 
        #from mpi4py improt MPI
        #comm = MPI.COMM_WORLD
        #rank = comm.Get_rank()
        #size = comm.Get_size()
        #idx = rank-1 
        #gts = [[g,t] for g in range(ng) for t in range(nt)]
        for g in range(ng):
            for t in range(nt): 
                #g,t = gts[idx]
                #edit atm class to only have subsection of 3d stuff 
                atm_1d = copy.deepcopy(atm)

                #diesct just a subsection to get the opacity 
                atm_1d.disect(g,t)

                get_opacities(atm_1d,exclude_mol=exclude_mol)

                dtau, tau, w0, cosb,ftau_cld, ftau_ray, gcos2, DTAU_OG, TAU_OG, W0_OG, COSB_OG, WO_no_raman, f_deltaM = compute_opacity(
                    atm_1d, opacityclass, ngauss=ngauss, stream=stream,delta_eddington=delta_eddington_opacity,
                    test_mode=test_mode,raman=raman_approx, full_output=full_output,
                    free_opacities=True) #every facet reloads its own opacities
                DTAU_3d[:,:,g,t,:] = dtau
                TAU_3d[:,:,g,t,:] = tau
                W0_3d[:,:,g,t,:] = w0 
                COSB_3d[:,:,g,t,:] = cosb
                GCOS2_3d[:,:,g,t,:]= gcos2 
                FTAU_CLD_3d[:,:,g,t,:]= ftau_cld
                FTAU_RAY_3d[:,:,g,t,:]= ftau_ray

                #these are the unchanged values from delta-eddington
                TAU_OG_3d[:,:,g,t,:] = TAU_OG
                DTAU_OG_3d[:,:,g,t,:] = DTAU_OG
                W0_OG_3d[:,:,g,t,:] = W0_OG
                COSB_OG_3d[:,:,g,t,:] = COSB_OG
                W0_no_raman_3d[:,:,g,t,:] = WO_no_raman

                #temp and pressure on 3d grid
                
                TLEVEL_3d[:,g,t] = atm_1d.level['temperature']
                PLEVEL_3d[:,g,t] = atm_1d.level['pressure']

                if full_output:
                    TAUGAS_3d[:,:,g,t,:] = atm_1d.taugas
                    TAUCLD_3d[:,:,g,t,:] = atm_1d.taucld
                    TAURAY_3d[:,:,g,t,:] = atm_1d.tauray

        if full_output:
            atm.taugas = TAUGAS_3d
            atm.taucld = TAUCLD_3d
            atm.tauray = TAURAY_3d

        if  'reflected' in calculation:
            xint_at_top=0
            for ig in range(ngauss): # correlated - loop (which is different from gauss-tchevychev angle)
                #use toon method  to get net cumulative fluxes 
                xint  = get_reflected_3d(nlevel, wno,nwno,ng,nt,
                                                DTAU_3d[:,:,:,:,ig], TAU_3d[:,:,:,:,ig], W0_3d[:,:,:,:,ig], COSB_3d[:,:,:,:,ig],GCOS2_3d[:,:,:,:,ig],
                                                FTAU_CLD_3d[:,:,:,:,ig],FTAU_RAY_3d[:,:,:,:,ig],
                                                DTAU_OG_3d[:,:,:,:,ig], TAU_OG_3d[:,:,:,:,ig], W0_OG_3d[:,:,:,:,ig], COSB_OG_3d[:,:,:,:,ig],
                                                atm.surf_reflect, ubar0,ubar1,cos_theta, F0PI,
                                                single_phase,multi_phase,
                                                frac_a,frac_b,frac_c,constant_back,constant_forward)
                xint_at_top += xint*gauss_wts[ig]

                #if full output is requested add in xint at top for 3d plots
            if full_output: 
                atm.xint_at_top = xint_at_top

        if 'thermal' in calculation:
            flux_at_top=0
            for ig in range(ngauss): # correlated - loop (which is different from gauss-tchevychev angle)
                #remember all OG values (e.g. no delta eddington correction) go into thermal as well as 
                #the uncorrected raman single scattering 
                flux  = get_thermal_3d(nlevel, wno,nwno,ng,nt,TLEVEL_3d,
                                            DTAU_OG_3d[:,:,:,:,ig], W0_no_raman_3d[:,:,:,:,ig], COSB_OG_3d[:,:,:,:,ig], 
                                            PLEVEL_3d,ubar1, atm.surf_reflect, atm.hard_surface)
                flux_at_top += flux*gauss_wts[ig]
            #if full output is requested add in flux at top for 3d plots
            if full_output:
                atm.flux_at_top = flux_at_top

        if 'transmission' in calculation:
            if not geom.get('transit', False):
                raise Exception('3D transmission requires the transit geometry. Please run transit_geometry() before atmosphere_3d()')
            #only full transits are currently supported (no grazing, ingress or egress)
            if not np.isnan(sa):
                b_planet = sa*np.cos(geom['inclination'])
                if b_planet + np.max(atm.level['z']) > radius_star:
                    warnings.warn('The atmosphere does not fully overlap the star at mid-transit (grazing transit). get_transit_3d assumes a full transit so the transit depth will be overestimated.')
            rprs2 = 0
            for ig in range(ngauss): # correlated - loop (which is different from gauss-tchevychev angle)
                rprs2 += get_transit_3d(atm.level['z'], DTAU_OG_3d[:,:,:,:,ig],
                                        geom['theta_edges'], geom['phi_edges'], radius_star)*gauss_wts[ig]

    #set up initial returns
    returns = {}
    returns['wavenumber'] = wno
    #returns['flux'] = flux
    if 'transmission' in calculation:
        #unocculted stellar heterogeneity (transit light source effect), see inputs.tlse()
        tlse = inputs['star'].get('tlse', None) if isinstance(inputs['star'], dict) else None
        if tlse is not None:
            epsilon = tlse['epsilon']
            if len(epsilon) != len(wno):
                epsilon = np.interp(wno, tlse['wno'], epsilon)
            rprs2 = rprs2 * epsilon
        returns['transit_depth'] = rprs2

    #COMPRESS FULL TANGLE-GANGLE FLUX OUTPUT ONTO 1D FLUX GRID

    #for reflected light use compress_disco routine
    #this takes the intensity as a function of tangle/gangle and creates a 1d spectrum
    if  ('reflected' in calculation):
        albedo = compress_disco(nwno, cos_theta, xint_at_top, gweight, tweight,F0PI)
        returns['albedo'] = albedo 

        if get_lvl_flux: 
            #each facet's reflected level fluxes are fluxes for that facet, lit at its own mu0. average 
            #them per unit area over the visible hemisphere: a facet's area on the sphere is its disk 
            #weight divided by mu1. for a single column (phase_angle(0, num_gangle=1), the geometry an 
            #energy budget needs, see the Level_Fluxes tutorial) this is just that column. units follow 
            #F0PI: energy per bin if integrated_energy=True (see star())
            facet_area = (np.asarray(gweight)[:,None]*np.asarray(tweight)[None,:]) / ubar1
            for key, data in atm.lvl_output_reflected.items():
                atm.lvl_output_reflected[key] = np.sum(facet_area[:,:,None,None]*data, axis=(0,1)) / np.sum(facet_area)


        #see equation 18 Batalha+2019 PICASO 
        #NOTE: this is the stellar-flux-weighted albedo at the requested phase. It assumes a
        #phase integral q=1 and is NOT the true Bond albedo. Use inputs.bond_albedo() for
        #A_B = int A_g q F_star / int F_star (issue #358)
        returns['flux_weighted_geometric_albedo'] = _flux_weighted_albedo(wno, albedo, stellar_flux)

        if ((not np.isnan(sa ) and (not np.isnan(atm.planet.radius))) ):
            returns['fpfs_reflected'] = albedo*(atm.planet.radius/sa)**2.0
        else: 
            returns['fpfs_reflected'] =[]
            if np.isnan(sa ):
                returns['fpfs_reflected'] += ['Semi-major axis not supplied. If you want fpfs, add it to `star` function. ']
            if np.isnan(atm.planet.radius): 
                returns['fpfs_reflected'] += ['Planet Radius not supplied. If you want fpfs, add it to `gravity` function with a mass.']

    #for thermal light use the compress thermal routine
    #this takes the intensity as a functin of tangle/gangle and creates a 1d spectrum
    if ('thermal' in calculation):
        thermal = compress_thermal(nwno,flux_at_top, gweight, tweight)
        returns['thermal'] = thermal
        returns['thermal_unit'] = 'erg/s/(cm^2)/(cm)'#'erg/s/(cm^2)/(cm^(-1))'
        returns['effective_temperature'] = (_trapz(x=1/wno[::-1], y=thermal[::-1])/SIGMA_SB)**0.25

        if full_output: 
            atm.thermal_flux_planet = thermal

        if get_lvl_flux: 
            for i in atm.lvl_output_thermal.keys():
                delta_wno = getattr(opacityclass,'delta_wno', np.concatenate((np.diff(opacityclass.wno),[np.diff(opacityclass.wno)[-1]])))
                disk_integrated_lvl_flux = compress_thermal(nwno,atm.lvl_output_thermal[i], gweight, tweight)  
                if integrated_energy:
                    #the blackbody was integrated over each wavenumber bin (per cm-1), so multiplying 
                    #by the bin width gives the energy in each bin (erg/cm2/s)
                    atm.lvl_output_thermal[i] = disk_integrated_lvl_flux*delta_wno 
                else:
                    #monochromatic, in the same units as the thermal spectrum
                    atm.lvl_output_thermal[i] = disk_integrated_lvl_flux

        #only need to return relative flux if not a browndwarf calculation
        if radius_star == 'nostar': 
            returns['fpfs_thermal'] = ['No star mode for Brown Dwarfs was used']
        elif ((not np.isnan(atm.planet.radius)) & (not np.isnan(radius_star))) :
            fpfs_thermal = thermal/(stellar_flux)*(atm.planet.radius/radius_star)**2.0
            returns['fpfs_thermal'] = fpfs_thermal
        else:
            returns['fpfs_thermal'] =[]
            if np.isnan(atm.planet.radius): 
                returns['fpfs_thermal'] += ['Planet Radius not supplied. If you want fpfs, add it to `gravity` function with radius.']
            if np.isnan(radius_star): 
                returns['fpfs_thermal'] += ['Stellar Radius not supplied. If you want fpfs, add it to `stellar` function.']


    #return total if users have calculated both thermal and reflected 
    if (('fpfs_reflected' in list(returns.keys())) & ('fpfs_thermal' in list(returns.keys()))): 
        if ((not isinstance(returns['fpfs_reflected'],list)) & (not isinstance(returns['fpfs_thermal'],list))) :
            returns['fpfs_total'] = returns['fpfs_thermal'] + returns['fpfs_reflected']

    if full_output: 
        if as_dict:
            returns['full_output'] = atm.as_dict()
            if radius_star != 'nostar':returns['full_output']['star']['flux'] = stellar_flux
        else:
            returns['full_output'] = atm

    #if output_dir != None:
    #    filename = output_dir
    #    pk.dump({'pressure': atm.level['pressure'], 'temperature': atm.level['temperature'], 
    #        'nlevel':nlevel, 'wno':wno, 'nwno':nwno, 'ng':ng, 'nt':nt, 
    #        'dtau':DTAU, 'tau':TAU, 'w0':W0, 'cosb':COSB, 'gcos2':GCOS2,'ftcld':ftau_cld,'ftray': ftau_ray,
    #        'dtau_og':DTAU_OG, 'tau_og':TAU_OG, 'w0_og':W0_OG, 'cosb_og':COSB_OG, 
    #        'surf_reflect':atm.surf_reflect, 'ubar0':ubar0, 'ubar1':ubar1, 'costheta':cos_theta, 'F0PI':F0PI, 
    #        'single_phase':single_phase, 'multi_phase':multi_phase, 
    #        'frac_a':frac_a, 'frac_b':frac_b, 'frac_c':frac_c, 'constant_back':constant_back, 
    #        'constant_forward':constant_forward, 'dim':dimension, 'stream':stream,
    #        #'xint_at_top': xint_at_top, 'albedo': albedo, 'flux': flux_out, 'xint': intensity,
    #        'b_top': b_top, 'gweight': gweight, 'tweight': tweight, 'gangle': gangle, 'tangle': tangle}, 
    #        open(filename,'wb'), protocol=2)
    return returns

def _finditem(obj, key):
    if key in obj: return obj[key]
    for k, v in obj.items():
        if isinstance(v,dict):
            item = _finditem(v, key)
            if item is not None:
                return item
def standard_metadata(): 
    return {
    'author':'optional',
    'contact':'optional', 
    'code':'optional', 
    'doi':'optional', 
    'planet_params':{
        'rp':'usually taken from picaso',
        'mp':'usually taken from picaso',
        'mh':'optional',
        'cto':'optional',
        'heat_redis':'optional',
        'p_reference':'usually taken from picaso',
        'tint':'optional'
    },
    'stellar_params':{
         'logg':'usually taken from picaso', 
         'feh': 'usually taken from picaso', 
         'steff':'usually taken from picaso', 
         'rs': 'usually taken from picaso', 
         'ms': 'optional', 
         'database':'usually taken from picaso',
    },
    'orbit_params':{
        'sma':'usually taken from picaso', 
    }
}
def check_units(unit):
    try: 
        return u.Unit(unit)
    except ValueError: 
        #check if real unit
        return None
    
def merge_xarrays(ds1, ds2): 
    """
    This function merges two identical xarrays whose only difference is the wavelength axis. This is supposed to 
    help merge xarrays whose only difference was that they were computed with two different opacity files. 
    It will take all the extra variables and attributes from ds1 (input1). So please ensure ds1 and ds2 have identical 
    inputs.

    Parameters
    ----------
    ds1 : xarray 
        picaso jdi.output_xarray 1 
    ds2 : xarray  
        picaso jdi.output_xarray 2 

    Returns
    -------
    xarray
        concatenated along wavelength dimension, sorted by wavelength, merged all ds1 extra variables and attributes 
    """
    pressure_only_vars = [
        var_name
        for var_name, variable in ds1.data_vars.items()
        if 'wavelength' not in variable.dims
    ]
    
    # Drop all pressure-only variables to isolate wavelength-dependent data (like 'emission')
    ds1_wavel_only = ds1.drop_vars(pressure_only_vars)
    ds2_wavel_only = ds2.drop_vars(pressure_only_vars)
    
    # Concatenate the 'wavelength' data.
    ds_combined_wavel = xr.concat([ds1_wavel_only, ds2_wavel_only], dim='wavelength')
    
    # Optional: Sort the wavelengths
    ds_combined_wavel_sorted = ds_combined_wavel.sortby('wavelength')
    
    ds_pressure_only = ds1[pressure_only_vars]
    
    ds_final = xr.merge([ds_combined_wavel_sorted, ds_pressure_only])

    return ds_final
    
def output_xarray(df, picaso_class, add_output={}, savefile=None, get_method_references=False, get_opa_references=False): 
    """
    This function converts all picaso output to xarray which is easy to save 
    It is recommended for reuse and reproducibility of models. the returned 
    xarray can be used with input_xarray to rerun models. See Preservation notebook. 
    
    Parameters
    ----------
    df : dict 
        This is the output of your spectrum and must include "full_output=True"
        For example, df = case.spectrum(opa, full_output=True)
        It can also be the output of your climate run. For example, out=case.climate(..., with_spec=True)
        If running climate you must run with_spec=True OR add output of case.spectrum to your output dictionary
        by doing (for example): 
        >> out = case.climate(..., withSpec=False)
        >> #add any post processing steps you desire (e.g. case.atmosphere or case.clouds)
        >> df = case.spectrum(opa, calculation='thermal')
        >> out['spectrum_output'] = df
    picaso_class : picaso.inputs
        This is the original class that you made to do your run. 
        For example, case=jdi.inputs();followed by case.atmosphere(), case.clouds(), etc
    add_output : dict
        These are any additional outputs you want included in your xarray metadata 
        This dictionary has a very specific struture if you want it to work correctly. 
        To see the structure you can run justdoit.standard_metadata() which will 
        return an empty dictionary that you can fill. 
    savefile : str 
        Optional, if string it will save a xarray file for you 
    get_method_references : bool
        Optional, default False. If True, saves the papers for the methods this model used
        (e.g. Toon et al. 1989 for get_reflected_1d, Batalha et al. 2026 for virga) in
        ds.attrs['method_references']. Show them with justdoit.display_references(ds)
    get_opa_references : bool
        Optional, default False. If True, saves the line-list papers for the molecules in
        this model in ds.attrs['opacity_references']. Show them with justdoit.display_references(ds)
    
    Returns
    -------
    xarray.Dataset
        this xarray dataset can be easily passed to justdoit.input_xarray to run a spectrum 
    
    Todo
    ----
    - figure out why pandas index are being returned for pressure and wavelenth 
    - fix clouds wavenumber_layer which doesnt seem like it would work 
    - add clima inputs : teff (or tint), number of convective zones
    - cvs_locs array should be more clear
    """ 
    attrs = {}
    if not isinstance(_finditem(df, 'full_output'), type(None)): 
        #print("Found full_output!")
        full_output = _finditem(df, 'full_output')
        molecules_included = full_output['weights']
    else: 
        raise Exception("full_output is required. Either you need to run spectrum(opa, full_output=True), climate(..., with_spec=True), or create and add info to spectrum_output")

    if not isinstance(_finditem(df, 'wavenumber'), type(None)):
        wavenumber = _finditem(df, 'wavenumber')
    else: 
        raise Exception("wavenumber is required to be in df somewhere")
        
        
    #if they put in climate data, add it to xarray and create meta data
    if not isinstance(_finditem(df, 'dtdp'), type(None)): 
        attrs['climate_params'] = {}
    
    #is df_atmo ran with climate calculations or hi-res spectrum
    if not isinstance(_finditem(df, 'ptchem_df'), type(None)):
        df_atmo = _finditem(df,'ptchem_df')
    else:
        df_atmo = picaso_class.inputs['atmosphere']['profile']

    #start with simple layer T
    data_vars=dict(temperature = (["pressure"], 
                                  df_atmo['temperature'],
                                  {'units': 'Kelvin'}))

    #add climate data
    if not isinstance(_finditem(df, 'dtdp'), type(None)): 
        dtdp = _finditem(df,'dtdp')
        data_vars['dtdp'] = (["pressure_layer"], dtdp, {'units': 'K/bar'})
   
    if not isinstance(_finditem(df, 'cvz_locs'), type(None)): #for metadata (converged) and other(all_profiles/nlevel)
        cvz_locs = _finditem(df, 'cvz_locs')
        attrs['climate_params']['cvs_locs'] = cvz_locs
        
    if not isinstance(_finditem(df, 'converged'), type(None)):
        converged = _finditem(df,'converged')
        attrs['climate_params']['converged'] = converged
        
    if not isinstance(_finditem(df , 'all_profiles'), type(None)):
        all_profiles = _finditem(df , 'all_profiles')
        nlevel = len(df_atmo['pressure'])
        for i in range((int(len(all_profiles)/nlevel))): 
            #after each nlevel amount (ex: 91), restart guess count
            index_start=nlevel*i
            index_finish=nlevel*(i+1)
            data_vars['guess '+str(i+1)]= (["pressure"], all_profiles[index_start:index_finish],{'units': 'Kelvin'})
            
    #spectral data 
    if not isinstance(_finditem(df, 'thermal'), type(None)):
        thermal = _finditem(df,'thermal')
        data_vars['flux_emission'] = (["wavelength"], thermal,{'units': 'erg/cm**2/s/cm'}) 
    if not isinstance(_finditem(df, 'transit_depth'), type(None)):
        transit_depth = _finditem(df, 'transit_depth')
        data_vars['transit_depth'] = (["wavelength"], transit_depth,{'units': 'R_jup**2/R_jup**2'}) 
    if not isinstance(_finditem(df, 'temp_brightness'), type(None)): 
        temp_brightness = _finditem(df, 'temp_brightness')
        data_vars['temp_brightness'] = (["wavelength"], temp_brightness,{'units': 'Kelvin'})
    if not isinstance(_finditem(df, 'fpfs_thermal'), type(None)):
        fpfs_thermal= _finditem(df, 'fpfs_thermal')
        if isinstance(fpfs_thermal, np.ndarray):
            data_vars['fpfs_emission'] = (["wavelength"], fpfs_thermal,{'units': 'erg/cm**2/s/cm/(erg/cm**2/s/cm)'})
    if not isinstance(_finditem(df, 'albedo'), type(None)): 
        albedo=_finditem(df, 'albedo')
        data_vars['albedo'] = (["wavelength"], albedo,{'units': 'none'})
    if not isinstance(_finditem(df, 'fpfs_reflected'), type(None)): 
        fpfs_reflected=_finditem(df, 'fpfs_reflected')
        if isinstance(fpfs_reflected, np.ndarray): 
            data_vars['fpfs_reflected'] = (["wavelength"], fpfs_reflected,{'units': 'erg/cm**2/s/cm/(erg/cm**2/s/cm)'})


    #atmospheric data data 
    for ikey in molecules_included:
        data_vars[ikey] = (["pressure"], df_atmo[ikey].values,{'units': 'v/v'})
        
    if 'kz' in df_atmo: 
        data_vars['kzz'] = (["pressure"], df_atmo['kz'].values,{'units': 'cm**2/s'})
      
    #clouds if they exist 
    if 'clouds' in picaso_class.inputs: 
        if not isinstance(picaso_class.inputs['clouds']['profile'],type(None)):
            for ikey,lbl in zip( ['opd', 'w0', 'g0'], ['opd','ssa','asy']):
                array = np.reshape(picaso_class.inputs['clouds']['profile'][ikey].values, 
                       (picaso_class.nlevel-1, 
                        len(picaso_class.inputs['clouds']['wavenumber'])))

                data_vars[lbl]=(['pressure_layer','wavenumber_layer'],array,{'units': 'unitless'})
    
    #basic info
    for ikey in ['author','code','doi','contact']:
        if add_output.get(ikey,'optional') != 'optional':
            attrs[ikey] = add_output[ikey]
            
    #planet params 
    planet_params = add_output.get('planet_params',{})
    attrs['planet_params'] = {}
    
    if not isinstance(_finditem(df, 'effective_temperature'), type(None)):
        effective_temp = _finditem(df, 'effective_temperature')
        attrs['planet_params']['effective_temp'] = effective_temp

    #find gravity in picaso
    gravity = picaso_class.inputs['planet'].get('gravity',np.nan)
    if np.isfinite(gravity): 
        gravity = gravity * check_units(picaso_class.inputs['planet']['gravity_unit'])
    #otherwise find gravity from user input
    else: 
        gravity = planet_params.get('gravity', np.nan) 
    
    mp = picaso_class.inputs['planet'].get('mass',np.nan)
    if np.isfinite(mp):
        mp = mp * check_units(picaso_class.inputs['planet']['mass_unit'])
    else: 
        mp = planet_params.get('mp',np.nan) 
        
    rp = picaso_class.inputs['planet'].get('radius',np.nan)
    if np.isfinite(rp):
        rp = rp * check_units(picaso_class.inputs['planet']['radius_unit'])
    else: 
        rp = planet_params.get('rp',np.nan) 
        
    #add required RP/MP and/or gravity. MP and RP are kept whenever they are known: input_xarray
    #prefers them, and the radius is needed for altitude-dependent gravity and fp/fs
    has_mp_rp = (((not np.isnan(mp)) & (not np.isnan(rp))) & (((not isinstance(mp,str)) & (not isinstance(rp,str)))))
    if has_mp_rp:
        attrs['planet_params']['mp'] = mp
        attrs['planet_params']['rp'] = rp
        assert isinstance(attrs['planet_params']['mp'],u.quantity.Quantity ), "User supplied mp in planet_params must be an astropy unit: e.g. 1*u.Unit('M_jup')"
        assert isinstance(attrs['planet_params']['rp'],u.quantity.Quantity ), "User supplied rp in planet_params must be an astropy unit: e.g. 1*u.Unit('R_jup')"
    if (not np.isnan(gravity)):
        attrs['planet_params']['gravity'] = gravity
        assert isinstance(attrs['planet_params']['gravity'],u.quantity.Quantity ), "User supplied gravity in planet_params must be an astropy unit: e.g. 1*u.Unit('m/s**2')"
    if (not has_mp_rp) and np.isnan(gravity):
        print('Mass and Radius, or gravity not provided in add_output, and wasn not found in picaso class')
    
    #add anything else the user had in planet params
    for ikey in planet_params.keys(): 
        if ikey not in ['rp','mp','logg','gravity']:
            if planet_params[ikey]!='optional':attrs['planet_params'][ikey] = planet_params[ikey]

    #find gravity in picaso
    p_reference = picaso_class.inputs['approx'].get('p_reference',np.nan)
    if np.isfinite(p_reference): 
        p_reference = p_reference * u.Unit('bar')
    #otherwise find gravity from user input
    else: 
        p_reference = planet_params.get('p_reference', np.nan) 
    if not np.isnan(p_reference): attrs['planet_params']['p_reference'] = p_reference
        

    attrs['planet_params'] = json.dumps(attrs['planet_params'],cls=JsonCustomEncoder)


    if 'nostar' not in picaso_class.inputs['star']['database']:
        #stellar params 
        stellar_params = add_output.get('stellar_params',{})
        attrs['stellar_params'] = {}
        user_spectrum = picaso_class.inputs['star'].get('user_spectrum')
        if user_spectrum is not None:
            #star came from a user file: the spectrum itself goes in the xarray so it can be rerun anywhere
            attrs['stellar_params']['filename'] = os.path.basename(str(picaso_class.inputs['star']['filename']))
            data_vars['stellar_flux'] = (["stellar_wavelength"], user_spectrum['flux'],
                                         {'units': str(picaso_class.inputs['star']['f_unit'])})
            stellar_coords = dict(stellar_wavelength=(["stellar_wavelength"], user_spectrum['wave'],
                                         {'units': str(picaso_class.inputs['star']['w_unit'])}))
        else:
            #must be supplied in picaso
            attrs['stellar_params']['database'] = stellar_params.get('database', picaso_class.inputs['star'].get('database',None)) 
            attrs['stellar_params']['steff'] = stellar_params.get('steff', picaso_class.inputs['star'].get('temp',None)) 
            attrs['stellar_params']['feh'] = stellar_params.get('feh', picaso_class.inputs['star'].get('metal',None)) 
            attrs['stellar_params']['logg'] = stellar_params.get('logg', picaso_class.inputs['star'].get('logg',None))
            #unocculted stellar heterogeneity applied to the transit depth (inputs.tlse())
            tlse = picaso_class.inputs['star'].get('tlse', None)
            if tlse is not None:
                for ikey in ['fhet', 'thet', 'tphot']:
                    attrs['stellar_params'][ikey] = tlse[ikey]
        #optional could be nan
        rs = picaso_class.inputs['star'].get('radius',np.nan)
        if np.isfinite(rs):
            rs = rs * check_units(picaso_class.inputs['star']['radius_unit'])
        else: 
            rs = stellar_params.get('rs',np.nan)
            
        if not np.isnan(rs):
            attrs['stellar_params']['rs'] = rs
            assert isinstance(attrs['stellar_params']['rs'],u.quantity.Quantity ), "User supplied rs in stellar_params must be an astropy unit: e.g. 1*u.Unit('R_sun')"
        
        #perform stellar params checks
        for ikey in attrs['stellar_params'].keys():
            assert not isinstance(attrs['stellar_params'][ikey],type(None)), f"We couldnt find these stellar parameters in add_output or the picaso class {attrs['stellar_params']}" 
        for ikey in stellar_params.keys(): 
            if ikey not in ['database','steff','feh','logg','rs','filename']:
                if stellar_params[ikey]!='optional':attrs['stellar_params'][ikey] = stellar_params[ikey]
                
        #orbit params
        orbit_params = add_output.get('orbit_params',{})
        sma = picaso_class.inputs['star'].get('semi_major',np.nan)
        if np.isfinite(sma):
            sma = sma * check_units(picaso_class.inputs['star']['semi_major_unit'])
        else: 
            sma = orbit_params.get('sma',np.nan)        
        
        if not np.isnan(sma): 
            attrs['orbit_params'] = {}
            attrs['orbit_params']['sma'] = sma
            assert isinstance(attrs['orbit_params']['sma'],u.quantity.Quantity ), "User supplied rs in orbit_params must be an astropy unit: e.g. 1*u.Unit('AU')"
            
            for ikey in orbit_params.keys(): 
                if ikey not in ['sma']:
                    if orbit_params[ikey]!='optional':attrs['orbit_params'][ikey] = orbit_params[ikey] 
                    
            attrs['orbit_params'] = json.dumps(attrs['orbit_params'],cls=JsonCustomEncoder)
            

               
        if 'stellar_params' in attrs.keys(): attrs['stellar_params'] = json.dumps(attrs['stellar_params'],cls=JsonCustomEncoder)
    if 'climate_params' in attrs.keys(): attrs['climate_params'] = json.dumps(attrs['climate_params'],cls=JsonCustomEncoder)
        
        
    #add anything else requested by the user
    for ikey in add_output.keys(): 
        if ikey not in attrs.keys(): 
            if add_output[ikey]!="optional":attrs[ikey] = add_output[ikey]
    
    
    coords=dict(
            pressure=(["pressure"], np.array(df_atmo['pressure'].values),{'units': 'bar'}),#required*
            wavelength=(["wavelength"], np.array(1e4/wavenumber),{'units': 'micron'})
        )
    if 'stellar_flux' in data_vars: coords.update(stellar_coords)
    if 'opd' in data_vars.keys():
        coords['wavenumber_layer'] = (["wavenumber_layer"], picaso_class.inputs['clouds']['wavenumber'],{'units': 'cm**(-1)'})
        coords['pressure_layer'] = (["pressure_layer"], full_output['layer']['pressure'] ,{'units': full_output['layer']['pressure_unit']})
    if 'dtdp' in data_vars.keys():
        coords['pressure_layer'] = (["pressure_layer"], full_output['layer']['pressure'] ,{'units': full_output['layer']['pressure_unit']})

    #references: saved as JSON rows so the file is self-contained (see display_references)
    if get_method_references or get_opa_references:
        refs = _load_references()
        if get_method_references:
            attrs['method_references'] = json.dumps(method_references(picaso_class.inputs.get('references', {}), refs=refs))
        if get_opa_references:
            attrs['opacity_references'] = json.dumps(opacity_references(list(full_output['layer']['mixingratios'].keys()), refs=refs))

    # put data into a dataset where each
    ds = xr.Dataset(
        data_vars=data_vars,
        coords=coords,
        attrs=attrs
    )
    
    if isinstance(savefile, str): ds.to_netcdf(savefile)

    return ds

def display_references(model, show='all'):
    """
    Show the papers to cite for a model: which function (or opacity source) needs which paper.

    In a notebook this displays as a table grouped by feature (e.g. "Reflected light",
    "Clouds (Virga)"), with each DOI as a link. It can also write a .bib file.

    Parameters
    ----------
    model : xarray.Dataset or justdoit.inputs
        - an xarray from output_xarray(df, case, get_method_references=True, get_opa_references=True)
          (also one read back from a saved file with xr.load_dataset)
        - or the inputs class you ran (case), for the methods it has used so far
    show : str
        'all' (default), 'methods' (the PICASO papers cited for every model, plus the
        methods) or 'opacities'

    Returns
    -------
    references.ReferenceTable
        displays as a table; also has .table (pandas.DataFrame), .dois and .to_bib(filename)

    Examples
    --------
    >>> ds = jdi.output_xarray(df, case, get_method_references=True, get_opa_references=True)
    >>> refs = jdi.display_references(ds)
    >>> refs                         #table in a notebook
    >>> refs.to_bib('picaso_refs.bib')
    """
    if show not in ('all', 'methods', 'opacities'):
        raise ValueError(f"show must be 'all', 'methods' or 'opacities', not {show!r}")
    if isinstance(model, xr.Dataset):
        rows = []
        for attr in ('method_references', 'opacity_references'):
            if attr in model.attrs:
                rows += json.loads(model.attrs[attr])
        if len(rows) == 0:
            raise ValueError('No references are saved in this xarray. Make it with '
                'output_xarray(df, case, get_method_references=True, get_opa_references=True)')
    elif isinstance(model, inputs):
        rows = method_references(model.inputs.get('references', {}))
    else:
        raise TypeError('model must be an xarray.Dataset from output_xarray or a justdoit.inputs class')
    if show != 'all':
        rows = [r for r in rows if r['section'] in {'methods': ('PICASO', 'Methods'), 'opacities': ('Opacities',)}[show]]
    return ReferenceTable(rows)

def input_xarray(xr_usr, opacity,calculation='planet',approx_kwargs={}):
    """
    This takes an input based on these standards and runs: 
    -gravity
    -phase_angle
    -star
    -approx (p_reference=10)
    -atmosphere
    -clouds (if there are any)

    Parameters
    ----------
    xr_usr : xarray
        xarray based on ERS formatting requirements 
    opacity : justdoit.opannection
        opacity connection
    approx_kwargs : dict 
        any key words to pass to the approx class 
    calculation : str 
        'planet' or 'browndwarf'

    Example
    -------
    case = jdi.input_xarray(xr_user)
    case.spectrum(opacity,calculation='transit_depth')
    """
    planet_params = eval(xr_usr.attrs['planet_params'])

    case = inputs(calculation = calculation)
    case.phase_angle(0) #radians

    p_reference_xarray = _finditem(planet_params,'p_reference')
    p_reference = approx_kwargs.get('p_reference',10)

    if (not isinstance(p_reference_xarray, type(None))): 
        p_bar = p_reference_xarray['value']*u.Unit(p_reference_xarray['unit'])
        p_bar = p_bar.to('bar').value
        approx_kwargs['p_reference']=p_bar
    elif (not isinstance(p_reference, type(None))): 
        #is it common to want to change the reference pressure
        approx_kwargs['p_reference']=p_reference
        
    else: 
        raise Exception("p_reference couldnt be found in the xarray, nor was it supplied to this function inputs. Please rerun function with p_reference=10 (or another number in bars).")

    case.approx(**approx_kwargs)

    #define gravity
    
    if 'brown' not in calculation:
        stellar_params = eval(xr_usr.attrs['stellar_params'])
        orbit_params = eval(xr_usr.attrs.get('orbit_params',"""{}"""))
        steff = _finditem(stellar_params,'steff')
        feh = _finditem(stellar_params,'feh')
        logg = _finditem(stellar_params,'logg')
        database = 'phoenix' if type(_finditem(stellar_params,'database')) == type(None) else _finditem(stellar_params,'database')
        ms = _finditem(stellar_params,'ms')
        rs = _finditem(stellar_params,'rs')
        semi_major_dict = _finditem(orbit_params,'sma')
        if isinstance(semi_major_dict,type(None)):
            semi_major = None
            semi_major_unit = None
        elif isinstance(semi_major_dict,float):
            semi_major=semi_major_dict
            semi_major_unit=u.AU           
        else: 
            semi_major=semi_major_dict['value']
            semi_major_unit=u.Unit(semi_major_dict['unit'])
        star_kwargs = dict(radius=None if rs is None else rs['value'],
                           radius_unit=None if rs is None else u.Unit(rs['unit']),
                           semi_major=semi_major, semi_major_unit=semi_major_unit)
        if 'stellar_flux' in xr_usr.data_vars:
            #star came from a user file, which output_xarray stored in the xarray
            with tempfile.TemporaryDirectory() as tmp:
                star_file = os.path.join(tmp, 'star.txt')
                np.savetxt(star_file, np.column_stack([xr_usr['stellar_wavelength'].values,
                                                       xr_usr['stellar_flux'].values]))
                case.star(opacity, filename=star_file,
                          w_unit=xr_usr['stellar_wavelength'].attrs['units'],
                          f_unit=xr_usr['stellar_flux'].attrs['units'], **star_kwargs)
            case.inputs['star']['filename'] = _finditem(stellar_params,'filename')
        else:
            case.star(opacity, steff,feh,logg, database=database, **star_kwargs)
            #unocculted stellar heterogeneity (inputs.tlse()), if the model used it
            fhet = _finditem(stellar_params,'fhet')
            if fhet is not None:
                case.tlse(opacity, fhet=fhet, thet=_finditem(stellar_params,'thet'),
                          tphot=_finditem(stellar_params,'tphot'))

    mp = _finditem(planet_params,'mp')
    rp = _finditem(planet_params,'rp')
    gravity = _finditem(planet_params,'gravity')
    logg = _finditem(planet_params,'logg')

    if ((not isinstance(mp, type(None))) & (not isinstance(rp, type(None)))):
        case.gravity(mass = mp['value'], mass_unit=u.Unit(mp['unit']),
                    radius=rp['value'], radius_unit=u.Unit(rp['unit']))
    elif (not isinstance(gravity, type(None))): 
        case.gravity(gravity = gravity['value'], gravity_unit=u.Unit(gravity['unit']))    
    elif (not isinstance(logg, type(None))): 
        case.gravity(gravity = 10**logg['value'], gravity_unit=u.Unit(logg['unit']))

    else: 
        print('Mass and Radius or gravity not provided in xarray, user needs to run gravity function')


    df = {'pressure':xr_usr.coords['pressure'].values}
    for i in [i for i in xr_usr.data_vars.keys() if 'transit' not in i]:
        if i not in ['opd','ssa','asy']:
            #only get single coord pressure stuff
            if (len(xr_usr.data_vars[i].values.shape)==1 &
                        ('pressure' in xr_usr.data_vars[i].coords)):
                df[i]=xr_usr.data_vars[i].values
        
    case.atmosphere(df=pd.DataFrame(df))

    if 'opd' in xr_usr.data_vars.keys():
        df_cld = vj.picaso_format(xr_usr['opd'].values, 
                xr_usr['ssa'].values, 
                xr_usr['asy'].values)

        case.clouds(df=df_cld)

    return case

def get_contribution(bundle, opacityclass, at_tau=1, dimension='1d'):
    """
    Currently top level program to run albedo code 

    Parameters 
    ----------
    bundle : dict 
        This input dict is built by loading the input = `justdoit.load_inputs()` 
    opacityclass : class
        Opacity class from `justdoit.opannection`
    at_tau : float 
        (Optional) Default = 1, This is to compute the pressure level at which cumulative opacity reaches 
        at_tau. Usually users want to know when the cumulative opacity reaches a tau of 1. 
    dimension : str 
        (Optional) Default = '1d'. Currently only 1d is supported. 

    Return
    ------
    taus_by_species : dict
        Each dictionary entry is a nlayer x nwave that represents the 
        per layer optical depth for that molecule. If you do not see 
        a molecule that you have added as input, check to make sure it is
        propertly formatted (e.g. Sodium must be Na not NA, Titanium Oxide must be TiO not TIO)
    cumsum_taus : dict
        Each dictionary entry is a nlevel x nwave that represents the cumulative summed opacity
        for that molecule. If you do not see a molecule that you have added as input, check to make sure it is
        propertly formatted (e.g. Sodium must be Na not NA, Titanium Oxide must be TiO not TIO)
    at_pressure_array : dict 
        Each dictionary entry is a nwave array that represents the 
        pressure level where the cumulative opacity reaches the value specieid by the user through `at_tau`.
        If you do not see a molecule that you have added as input, check to make sure it is
        a molecule that you have added as input, check to make sure it is
        propertly formatted (e.g. Sodium must be Na not NA, Titanium Oxide must be TiO not TIO)
        
    """
    inputs = bundle.inputs

    wno = opacityclass.wno
    nwno = opacityclass.nwno
    ngauss = opacityclass.ngauss
    gauss_wts = opacityclass.gauss_wts #for opacity

    #check to see if we are running in test mode
    test_mode = inputs['test_mode']

    ############# DEFINE ALL APPROXIMATIONS USED IN CALCULATION #############
    #see class `inputs` attribute `approx`
    #what rt method are we using?? 
    rt_method = inputs['approx']['rt_method'] #either toon or spherical harmonics
    
    #USED by all RT
    stream = inputs['approx']['rt_params']['common']['stream']
    #parameters needed for the two term hg phase function. 
    #Defaults are set in config.json
    f = inputs['approx']['rt_params']['common']['TTHG_params']['fraction']
    frac_a = f[0]
    frac_b = f[1]
    frac_c = f[2]
    constant_back = inputs['approx']['rt_params']['common']['TTHG_params']['constant_back']
    constant_forward = inputs['approx']['rt_params']['common']['TTHG_params']['constant_forward']
    raman_approx =inputs['approx']['rt_params']['common']['raman']
    #define delta eddington approximinations 
    delta_eddington = inputs['approx']['rt_params']['common']['delta_eddington']


    #USED in TOON (if being used)
    single_phase = inputs['approx']['rt_params']['toon']['single_phase']
    toon_coefficients = inputs['approx']['rt_params']['toon']['toon_coefficients']
    multi_phase = inputs['approx']['rt_params']['toon']['multi_phase']

    #USED in SH (if being used)
    single_form = inputs['approx']['rt_params']['SH']['single_form']
    w_single_form = inputs['approx']['rt_params']['SH']['w_single_form']
    w_multi_form = inputs['approx']['rt_params']['SH']['w_multi_form']
    psingle_form = inputs['approx']['rt_params']['SH']['psingle_form']
    w_single_rayleigh = inputs['approx']['rt_params']['SH']['w_single_rayleigh']
    w_multi_rayleigh = inputs['approx']['rt_params']['SH']['w_multi_rayleigh']
    psingle_rayleigh = inputs['approx']['rt_params']['SH']['psingle_rayleigh']
    calculate_fluxes = inputs['approx']['rt_params']['SH']['calculate_fluxes']


    #for patchy clouds
    do_holes = inputs['clouds'].get('do_holes',False)
    if do_holes == True:
        print('in justdoit picaso turning on patchy clouds')
        fhole = inputs['clouds']['fhole']
        fthin_cld = inputs['clouds']['fthin_cld']

    #save level fluxes in addition to the top of atmosphere fluxes?
    #default is false
    get_lvl_flux = inputs['approx'].get('get_lvl_flux',False)


    #pressure assumption
    p_reference =  inputs['approx']['p_reference']

    ############# DEFINE ALL GEOMETRY USED IN CALCULATION #############
    #see class `inputs` attribute `phase_angle`
    

    #phase angle 
    phase_angle = inputs['phase_angle']
    #get geometry
    geom = inputs['disco']

    ng, nt = geom['num_gangle'], geom['num_tangle']
    gangle,gweight,tangle,tweight = geom['gangle'], geom['gweight'],geom['tangle'], geom['tweight']
    lat, lon = geom['latitude'], geom['longitude']
    cos_theta = geom['cos_theta']
    ubar0, ubar1 = geom['ubar0'], geom['ubar1']
   # ubar1 = np.array([[-.99999],[-0.5],[0.5],[1.]])
   # ubar0 = np.array([[1/np.sqrt(2)],[1/np.sqrt(2)],[1/np.sqrt(2)],[1/np.sqrt(2)]])
   # ng = 4; nt = 1

    #set star parameters
    radius_star = inputs['star']['radius']

    #need to account for case where there is no star
    if 'nostar' in inputs['star']['database']:
        F0PI = np.zeros(opacityclass.nwno) + 1.0
    else:
        F0PI = inputs['star']['relative_flux']#opacityclass.relative_flux

    b_top = 0.
    #semi major axis
    sa = inputs['star']['semi_major']

    #begin atm setup
    atm = ATMSETUP(inputs)


    #Add inputs to class 
    atm.surf_reflect = inputs.get('surface_reflect',0) #default no hard surface if it has not been defined
    atm.hard_surface = inputs.get('hard_surface',0)#0=no hard surface, 1=hard surface
    atm.wavenumber = wno
    atm.planet.gravity = inputs['planet']['gravity']
    atm.planet.radius = inputs['planet']['radius']
    atm.planet.mass = inputs['planet']['mass']
    atm.get_lvl_flux=get_lvl_flux

    if dimension == '1d':
        atm.get_profile()
    elif dimension == '3d':
        atm.get_profile_3d()

    #now can get these 
    atm.get_mmw()
    atm.get_density()
    atm.get_altitude(p_reference = p_reference)#will calculate altitude if r and m are given (opposed to just g)
    atm.get_column_density()

    #gets both continuum and needed rayleigh cross sections 
    #relies on continuum molecules are added into the opacity 
    #database. Rayleigh molecules are all in `rayleigh.py` 
    exclude_mol = normalize_exclude_mol(inputs['atmosphere']['exclude_mol'])
    _warn_for_exclude_requests(atm, exclude_mol, opacityclass)

    atm.get_needed_continuum(opacityclass.rayleigh_molecules,
                             opacityclass.avail_continuum,
                             exclude_mol=exclude_mol)

    #get cloud properties, if there are any and put it on current grid 
    atm.get_clouds(wno)

    #Make sure that all molecules are in opacityclass. If not, remove them and add warning
    no_opacities = [i for i in atm.molecules if i not in opacityclass.molecules]
    atm.add_warnings('No computed opacities for: '+','.join(no_opacities))
    atm.molecules = np.array([ x for x in atm.molecules if x not in no_opacities ])
    
    #opacity assumptions
    get_opacities = opacityclass.get_opacities

    nlevel = atm.c.nlevel
    nlayer = atm.c.nlayer
    
    #lastly grab needed opacities for the problem
    get_opacities(atm, exclude_mol=exclude_mol)
    #only need to get opacities for one pt profile

    #There are two sets of dtau,tau,w0,g in the event that the user chooses to use delta-eddington
    #We use HG function for single scattering which gets the forward scattering/back scattering peaks 
    #well. We only really want to use delta-edd for multi scattering legendre polynomials. 
    taus_by_species= compute_opacity(atm, opacityclass, ngauss=ngauss,  stream=stream,raman=raman_approx, return_mode=True)

    cumsum_taus = {}
    for i in taus_by_species.keys(): 
        shape = taus_by_species[i].shape
        taugas = np.zeros((shape[0]+1, shape[1]))
        taugas[1:,:]=numba_cumsum(taus_by_species[i])
        cumsum_taus[i] = taugas

    pressure = atm.level['pressure']/atm.c.pconv

    at_pressure_array = {}
    for i in taus_by_species.keys(): 
        at_pressure_array[i] = find_press(at_tau, cumsum_taus[i], shape[1], pressure)

    return {'taus_per_layer':taus_by_species, 
            'cumsum_taus':cumsum_taus, 
            'tau_p_surface':at_pressure_array}

@njit()
def find_press(at_tau, a, b, c):
    at_press = []
    for iw in range(b): 
        at_press.append(np.interp([at_tau],a[:,iw],c)[0])
    return at_press

@cite('10.3847/1538-4357/ae0583', feature='Clouds (Virga, Aggregates)')
def virga_aggregates():
    """
    Citation for virga's fractal aggregate particles. Does nothing: `inputs.virga` records it
    when called with ``aggregates=True``, so the aggregates paper shows up in `display_references`.
    """

@cite('10.1088/0004-637X/724/1/189', feature='Bond albedo')
def _phase_integral(phases, albedo_by_phase, geometric_albedo=None, weights=None):
    """
    Spherical albedo and phase integral from albedo spectra at several phase angles.

    Uses Cahoy et al. 2010 (ApJ 724, 189). PICASO's ``albedo`` at phase alpha is
    A(alpha) = A_g Phi(alpha) (Eq. 3), so the spherical albedo (Eqs. 4-5) is

        A_s = q A_g = 2 int_0^pi A(alpha) sin(alpha) d(alpha)

    A_s is integrated directly, without dividing by A_g first, so wavelengths where
    A_g = 0 (e.g. saturated line cores) give a finite A_s. The phase integral
    q = A_s / A_g is returned as NaN there.

    Parameters
    ----------
    phases : array
        Phase angles in radians, shape (nphase,).
    albedo_by_phase : array
        Albedo spectra at each phase, shape (nphase, nwno).
    geometric_albedo : array
        (Optional) Default = None. Albedo at zero phase, shape (nwno,). If None, the row of
        ``albedo_by_phase`` at phase 0 is used.
    weights : array
        (Optional) Default = None. Quadrature weights from `disco.get_phase_quadrature`. If None, the
        trapezoid rule in phase angle is used; the grid should then run from 0 to close
        to pi (e.g. 179 deg; the integrand goes to zero at pi).

    Returns
    -------
    array
        Spherical albedo A_s(wavenumber), shape (nwno,).
    array
        Phase integral q(wavenumber), shape (nwno,). NaN where A_g <= 0.

    Examples
    --------
    >>phases, weights = get_phase_quadrature(12)
    >>spherical_albedo, q = _phase_integral(phases, albedo_by_phase, geometric_albedo=a_g, weights=weights)
    """
    phases = np.asarray(phases, dtype=float)
    albedo_by_phase = np.atleast_2d(np.asarray(albedo_by_phase, dtype=float))
    if albedo_by_phase.shape[0] != phases.size:
        raise Exception('albedo_by_phase must have shape (nphase, nwno) with nphase = len(phases)')

    #spherical albedo, Cahoy et al. 2010 Eqs. 4-5: A_s = 2 int A(alpha) sin(alpha) dalpha
    if weights is None:
        #trapezoid rule needs phases in increasing order
        phase_order = np.argsort(phases)
        sorted_phases = phases[phase_order]
        integrand = albedo_by_phase[phase_order] * np.sin(sorted_phases)[:, None]
        spherical_albedo = 2.0 * _trapz(integrand, x=sorted_phases, axis=0)
    else:
        #Gauss-Legendre in cos(alpha): sin(alpha) and the factor of 2 are in the weights
        weights = np.asarray(weights, dtype=float)
        if weights.size != phases.size:
            raise Exception('weights must have the same length as phases')
        spherical_albedo = np.sum(weights[:, None] * albedo_by_phase, axis=0)

    #geometric albedo is the albedo at zero phase (Cahoy et al. 2010 Eq. 2)
    if geometric_albedo is None:
        zero_phase_index = np.where(np.isclose(phases, 0.0))[0]
        if zero_phase_index.size == 0:
            raise Exception('geometric_albedo was not supplied and phases does not include 0')
        geometric_albedo = albedo_by_phase[zero_phase_index[0]]
    geometric_albedo = np.asarray(geometric_albedo, dtype=float)

    #phase integral q = A_s / A_g (Cahoy et al. 2010 Eq. 5), undefined where A_g = 0
    phase_integral_spectrum = np.full_like(spherical_albedo, np.nan)
    has_geometric_albedo = geometric_albedo > 0
    phase_integral_spectrum[has_geometric_albedo] = (spherical_albedo[has_geometric_albedo]
                                                     / geometric_albedo[has_geometric_albedo])
    return spherical_albedo, phase_integral_spectrum

@cite('10.3847/1538-4357/ab1b51', '10.1088/0004-637X/724/1/189', feature='Bond albedo')
def _flux_weighted_albedo(wno, albedo, stellar_flux):
    """
    Stellar-flux-weighted average of an albedo spectrum (eq. 18 of Batalha et al. 2019;
    Cahoy et al. 2010 Eq. 6),

        <A> = int A F_star d(lambda) / int F_star d(lambda),

    integrated over the wavelength range of the opacity database only.

    Passing the spherical albedo gives the Bond albedo A_B. Passing the albedo at one
    phase (what `spectrum` does) gives ``flux_weighted_geometric_albedo``, which is
    only equal to A_B if the phase integral q = 1.

    Parameters
    ----------
    wno : array
        Wavenumber grid in cm-1.
    albedo : array
        Albedo on ``wno``, e.g. the spherical albedo from `_phase_integral`.
    stellar_flux : array
        Stellar flux on ``wno``. Units cancel.

    Returns
    -------
    float
        Flux-weighted albedo.

    Examples
    --------
    >>a_b = _flux_weighted_albedo(wno, spherical_albedo, case.inputs['star']['flux'])
    """
    #integrate in wavelength (1/wno)
    wavelength_cm = 1 / np.asarray(wno, dtype=float)
    #zero out any non-finite values so they do not propagate into the average
    flux_weighted = np.nan_to_num(np.asarray(albedo) * stellar_flux,
                                  nan=0.0, posinf=0.0, neginf=0.0)
    return (_trapz(x=wavelength_cm, y=flux_weighted)
            / _trapz(x=wavelength_cm, y=stellar_flux))

def _source_spectrum_to_wno(spec):
    """(wavenumber [cm-1], flux [erg/cm3/s]) of a synphot SourceSpectrum, increasing in wavenumber."""
    wno = 1e4/(spec.waveset).to(u.um).value[::-1]
    flux = spec(spec.waveset, flux_unit=u.Unit('erg*cm^(-3)*s^(-1)')).value[::-1]
    return wno, flux

@functools.lru_cache(maxsize=16)
def _grid_stellar_spectrum(database, temp, metal, logg):
    """
    (wavenumber [cm-1], flux [erg/cm3/s]) of a stellar grid model (stsynphot), increasing in wavenumber.
    Used by inputs.star() and inputs.tlse().

    Results are cached (functools.lru_cache): calling again with the same (database, temp, metal, logg)
    returns the stored arrays instead of re-reading and interpolating the grid files. Up to 16 spectra
    are kept, the least recently used is dropped first. This matters in retrievals, where star() and
    tlse() run for every likelihood call but most stellar parameters are fixed. The returned arrays are
    shared by every caller, so they are read-only: copy them before changing them in place.
    """
    if database is None: database = 'phoenix'
    if not os.path.isdir(os.path.join(os.environ.get('PYSYN_CDBS', ''), 'grid', database)):
        raise FileNotFoundError(_paths.missing_stellar_message(database))
    wno, flux = _source_spectrum_to_wno(sts.grid_to_spec(database, temp, metal, logg))
    wno.flags.writeable = False
    flux.flags.writeable = False
    return wno, flux

def _bin_stellar_spectrum(wno_star, flux_star, wno):
    """Stellar spectrum binned (mean) onto `wno`, interpolated where the spectrum is too coarse to bin."""
    flux_interp = np.interp(wno, wno_star, flux_star)
    _x, flux_bin = mean_regrid(wno_star, flux_star, newx=wno)
    #where the star wasn't high enough resolution replace no bins with interpolated values
    nobins = np.isnan(flux_bin)
    flux_bin[nobins] = flux_interp[nobins]
    return flux_bin

def opannection(
    wave_range=None, 
    filename_db=None, 
    resample=1, 
    method='resampled',
    ck_db=None, 
    raman_db=None, 
    preload_gases='all',
    query_method='nearest',
    verbose=False,
):
    """
    Sets up database connection to opacities. 

    Parameters
    ----------
    wave_range : list of float 
        Subset of wavelength range for which to run models for 
        Default : None, which pulls entire grid 
    filename_db : str 
        Path to a resampled SQLite or version 2 HDF5 database. Pass an
        explicit ``.h5`` or ``.hdf5`` path for HDF5. By default PICASO
        searches the configured reference directory for a SQLite file.
    raman_db : str 
        Filename of raman opacity cross section 
        Default is none which pulls opacity file that comes with distribution 
    resample : int 
        Default=1 (no resampling) PROCEED WITH CAUTION!!!!!This will resample your opacites. 
        This effectively takes opacity[::BINS] depending on what the 
        sampling requested is. Consult your local theorist before 
        using this. 
    method : str 
        By default method='resampled'
        Other options include: ['preweighted','resortrebin']
    query_method : str
        Only used when ``method='resampled'``. Controls how molecular opacities
        are fetched from the resampled database.
        Options are:
        - ``'nearest'``: nearest-neighbor selection in PT space
        - ``'linear'``: interpolate log opacity in log pressure and inverse temperature

        Version 2 resampled HDF5 files also interpolate log continuum coefficients
        in inverse temperature in linear mode. HDF5 queries outside the grid
        use the closest boundary. SQLite retains nearest continuum lookup.
    ck_db : str 
        Can be: 
        - (required if method is preweighted) ASCII dir of ck file
        - (required if method is preweighted) HDF5 filename 
        - (optional) path to HDF5 directory, if none specified then assumed default in climate_INPUTS/ktable_by_molecule folder
    preload_gases : str
        Gases that you want to have mixed on the fly, you can specify them here. Default is 'all'
    verbose : bool 
        Error message to warn users about resampling. Can be turned off by supplying 
        verbose=False
    """
    _paths.require_refdata()
    inputs = json.load(open(os.path.join(__refdata__,'config.json')))

    if ((method == 'resampled') & isinstance(ck_db,type(None))):
        #set raman database 
        if isinstance(raman_db,type(None)): raman_db = os.path.join(__refdata__, inputs['opacities']['files']['raman'])
        
        #get default file if it was supplied
        if isinstance(filename_db,type(None)): 
            filename_db = glob.glob(os.path.join(__refdata__, inputs['opacities']['files']['opacity']))
            if len(filename_db)>0:
                #if there are mroe than one give user warning message
                if len(filename_db)>1:
                    if verbose: print('Found more than one opacity database. Choosing the first one.')
                filename_db = filename_db[0]
                if not os.path.isfile(filename_db):
                    raise Exception(f'The default opacity file does not exist: {filename_db}. In order to have a default database please download one of the opacity files from Zenodo and place into this folder with the name opacities.db: https://zenodo.org/record/6928501#.Y2w4C-zMI8Y if you dont want a single default file then you just need to point to the opacity db using the keyword filename_db.')
            else: 
                raise Exception("Could not find anything with the naming scheme opacities*.db in the opacities folder. Please use the get_data function to download an opacity file.")
        #if a name is supplied check that it exists 
        elif not isinstance(filename_db,type(None) ): 
            if not os.path.isfile(filename_db):
                raise Exception('The opacity file you have entered does not exist: '  + filename_db)

        #if resampling was entered just warn users
        if resample != 1:
            if verbose:print("YOU ARE REQUESTING RESAMPLING!! This could degrade the precision of your spectral calculations so should be used with caution. If you are unsure check out this tutorial: https://natashabatalha.github.io/picaso/notebooks/10_ResamplingOpacities.html")

        if os.fspath(filename_db).lower().endswith(('.h5', '.hdf5')):
            opacityclass = RetrieveOpacitiesHDF5(
                db_filename=filename_db,
                raman_data=raman_db,
                wave_range=wave_range, 
                resample=resample,
                query_method=query_method
            )
        else:
            opacityclass = RetrieveOpacities(
                db_filename=filename_db,
                raman_data=raman_db,
                wave_range=wave_range, 
                resample=resample,
                query_method=query_method
            )  
        if verbose: print("verbose=True; Molecule set=",opacityclass.molecules) 
    elif ((method == 'resampled') & isinstance(ck_db,str)):
        raise Exception("ck_db was supplied but method is set to resampled. Change kwarg method='preweighted' to use the preweighted ck tables")
    elif method == 'preweighted':

        #get default continuum if nothing was specified
        if isinstance(filename_db,type(None)): 
            filename_db = os.path.join(__refdata__, inputs['opacities']['files']['ktable_continuum'])
        
        if not os.path.exists(ck_db):
            if ck_db[-1] == '/':ck_db = ck_db[0:-1]
            if os.path.isfile(ck_db+'.tar.gz'): 
                raise Exception('The CK filename that you have selected appears still be .tar.gz. Please unpack and rerun')
            else: 
                raise Exception('The CK filename that you have selected does not exist. Please make sure you have downloaded and unpacked the right CK file.')
            
        opacityclass=RetrieveCKs(
                    ck_db, 
                    filename_db, 
                    method='preweighted')

    elif method == 'resortrebin':
        #get default continuum if nothing was specified
        if isinstance(filename_db,type(None)): 
            #NEB TODO: we really ony need one continuum file, the rest can be interpolated down to the 196 grid. 
            filename_db = os.path.join(__refdata__, inputs['opacities']['files']['ktable_resortrebin'])

        #now we can load the ktables for those gases defined
        if isinstance(ck_db ,type(None) ):
            ck_db  = os.path.join(__refdata__,  inputs['opacities']['files']['ktable_by_molecule'])

        #if preload gases is 'all' then get everything in the ck_db dir    
        if isinstance(preload_gases,str):
            if preload_gases=='all':
                check_hdf5=glob.glob(os.path.join(ck_db ,'*.hdf5'))
                check_npy=glob.glob(os.path.join(ck_db,'*.npy'))
                if len(check_hdf5)>0:
                    preload_gases = [i.split('/')[-1].split('_')[0] for i in check_hdf5]
                elif len(check_npy)>0:
                    preload_gases = [i.split('/')[-1].split('_')[0] for i in check_npy]
                else:
                    raise Exception(f'No .npy or .hdf5 molecule files were found in {ck_db}')
            else: 
                preload_gases = [preload_gases]
        opacityclass=RetrieveCKs(
                    ck_db, 
                    filename_db, 
                    method='resortrebin',
                    preload_gases=preload_gases)
    else: 
        raise Exception("The only available opacity methods are: resortrebin, preweighted, and resampled")
    return opacityclass

class inputs():
    """Class to setup planet to run

    Parameters
    ----------
    calculation: str 
        (Optional) Controls planet or brown dwarf calculation. Default = 'planet'. Other option is "browndwarf".
    climate : bool 
        (Optional) If true, this do a thorough iterative calculation to compute 
        a temperature pressure profile.


    Attributes
    ----------
    phase_angle() : set phase angle
    gravity() : set gravity
    star() : set stellar spec
    atmosphere() : set atmosphere composition and PT
    clouds() : set cloud profile
    approx()  : set approximation
    spectrum() : create spectrum
    """
    def __init__(self, calculation='planet', climate=False):

        _paths.require_refdata()
        self.inputs = json.load(open(os.path.join(__refdata__,'config.json')))
        #cited functions used to build and run this model, see references.run_functions
        self.inputs['references'] = {}

        if 'brown' in calculation:
            self.setup_nostar()
        
        if climate: 
            self.setup_climate()

    def phase_angle(self, phase=0,num_gangle=10, num_tangle=1,symmetry=False, 
        phase_grid=None, calculation=None):
        """Define phase angle and number of gauss and tchebychev angles to compute. 
        Controls all geometry of the calculation. Computes latitude and longitudes. 
        Computes cos theta and incoming and outgoing angles. Adds everything to class. 

        Please see geometry notebook for a deep dive into how these angles are incorporated 
        into the calculation.

        Typical numbers:
        - 1D Thermal: num_gangle = 10, num_tangle=1
        - 1D Reflected light with zero phase : num_gangle = 10, num_tangle=1
        - 1D Reflected light with non zero phase : num_gangle = 8, num_tangle=8
        - 3D Thermal or Reflected : angles will depend on 3D features interested in resolving.
        
        Parameters
        ----------
        phase : float,int
            Phase angle in radians 
        num_gangle : int 
            Number of Gauss angles to integrate over facets (Default is 10). This 
            is defined as angles over the full sphere. So 10 as the default compute the RT 
            with 5 points on the west hemisphere and 5 points on the west. 
            Higher numbers will slow down code. 
            num_gangle=1 (with num_tangle=1 and phase=0) is a special case: a single plane-parallel 
            column lit and viewed at mu = 0.5, the dayside average. The climate code uses it for 
            starlight, so use it for reflected-light level fluxes in an energy budget (see the 
            Level_Fluxes tutorial). It is not a disk integration and cannot be used for thermal emission. 
        num_tangle : int 
            Number of Tchebyshev angles to integrate over facets (Default is 1, which automatically 
            assumes symmetry). 
            Must be even if considering symmetry. 
        symmetry : bool 
            Default is False. Note, if num_tangle=1 you are automatically considering symmetry.
            This will only compute the unique incoming angles so that the calculation 
            isn't doing repetetive models. E.g. if num_tangles=10, num_gangles=10. Instead of running a 10x10=100
            FT calculations, it will only run 5x5 = 25 (or a quarter of the sphere).
        phase_grid : array 
            This is ONLY for computing phase curves and ONLY can be used 
        calculation : str 
            Used for phase curve calculation. Needs to be specified in order 
            to determine integrable angles correctly.
        """
        #phase curve requested?? 
        if not isinstance(phase_grid,type(None)):
            if isinstance(calculation, type(None)):
                raise Exception("Phase curve calculation activated because phase_grid is supplied. However, 'calculation' needs to be specified to either 'reflected' or 'thermal'")
            self.phase_curve_geometry(calculation, phase_grid, num_gangle=num_gangle, num_tangle=num_tangle)
            return #no need to continue if compute a phase curve

        if (phase > 2*np.pi) or (phase<0): raise Exception('Oops! you input a phase angle greater than 2*pi or less than 0. Please make sure your inputs are in radian units: 0<phase<2pi')
        if ((num_tangle==1) or (num_gangle==1)): 
            #this is here so that we can compare to older models 
            #this model only works for full phase calculations

            if phase!=0: raise Exception("""The default PICASO disk integration 
                is to use num_tangle=1 and num_gangle>1. This method is faster because 
                it makes use of symmetry and only computs one fourth of the sphere. 
                However, it looks like you would like to compute non-zero phase functions. 
                In this case, we can no longer utilize symmetry in our disk integration. Therefore, 
                please resubmit phase_angle with num_tange>10 and num_gangle>10.""")
            if num_gangle==1:
                if num_tangle!=1: raise Exception("num_gangle=1 is a single plane-parallel column and needs num_tangle=1")
                #a single plane-parallel column, lit and viewed at mu = 0.5 (the dayside average). this is 
                #the geometry the climate code uses for starlight, so it is the one to use for reflected 
                #level fluxes in an energy budget. it is not a disk integration, and it cannot be used for 
                #thermal emission (the Toon source function terms are singular at mu = 0.5)
                self.inputs['phase_angle'] = phase
                self.inputs['disco'] = dict(num_gangle=1, num_tangle=1,
                    gangle=np.array([0.5]), gweight=np.array([0.5]), tangle=np.array([0.]), tweight=np.array([1.]),
                    latitude=np.array([0.]), longitude=np.array([0.]), cos_theta=1.0,
                    ubar0=np.array([[0.5]]), ubar1=np.array([[0.5]]))
                return

            num_gangle = int(num_gangle/2) #utilizing symmetry

            #currently only supported values
            possible_values = np.array([5,6,7,8])
            idx = (np.abs(possible_values - num_gangle)).argmin() 
            num_gangle = possible_values[idx]


            gangle, gweight, tangle, tweight = get_angles_1d(num_gangle) 
            ng = len(gangle)
            nt = len(tangle)

            ubar0, ubar1, cos_theta,lat,lon = compute_disco(ng, nt, gangle, tangle, phase)

            geom = {}
            #build dictionary
            geom['num_gangle'], geom['num_tangle'] = ng, nt 
            geom['gangle'], geom['gweight'],geom['tangle'], geom['tweight'] = gangle,gweight,tangle,tweight
            geom['latitude'], geom['longitude']  = lat, lon 
            geom['cos_theta'] = 1.0 
            geom['ubar0'], geom['ubar1'] = ubar0, ubar1 
            self.inputs['phase_angle'] = phase
            self.inputs['disco'] = geom
        else: 

            #this is the new unhardcoded way except 
            self.inputs['phase_angle'] = phase
            
            ng = int(num_gangle)
            nt = int(num_tangle)

            gangle,gweight,tangle,tweight = get_angles_3d(ng, nt) 

            unique_geom = {}
            full_geom = {}

            #planet disk is divided into gaussian and chebyshev angles and weights for perfoming the 
            #intensity as a function of planetary phase angle 
            ubar0, ubar1, cos_theta,lat,lon = compute_disco(ng, nt, gangle, tangle, phase)

            #build dictionary
            full_geom['num_gangle'] = ng
            full_geom['num_tangle'] = nt 
            full_geom['gangle'], full_geom['gweight'],full_geom['tangle'], full_geom['tweight'] = gangle,gweight,tangle,tweight
            full_geom['latitude'], full_geom['longitude']  = lat, lon 
            full_geom['cos_theta'] = cos_theta 
            full_geom['ubar0'], full_geom['ubar1'] = ubar0, ubar1 

            #if running symmetric calculations
            if symmetry:
                if (phase!=0): 
                    raise Exception('If phase is non zero then you cannot utilize symmetry to \
                        reduce computation speed.')
                if (((num_gangle==2) | (num_tangle==2)) and symmetry):
                    raise Exception('Youve selected num_tangle or num_gangle of 2 \
                        however for symmetry to be utilized we need at LEAST two points \
                        on either side of the symmetric axis (e.g. num angles >=4 or 1).\
                        Conducting a help(phase_angle) will tell you \
                        Typical num_tangle and num_gangles to use')
                if ((np.mod(num_tangle,2) !=0 ) and (num_tangle !=1 )):
                    raise Exception('Youve selected an odd num_tangle that isnt 1 \
                        however for symmetry to be utilized we need at LEAST two points \
                        on either side of the symmetric axis (e.g. num angles >=4 or 1).\
                        Conducting a help(phase_angle) will tell you \
                        Typical num_tangle and num_gangles to use')
                if ((np.mod(num_gangle,2) !=0 ) and (num_gangle !=1 )):
                    raise Exception('Youve selected an odd num_gangle that isnt 1 \
                        however for symmetry to be utilized we need at LEAST two points \
                        on either side of the symmetric axis (e.g. num angles >=4 or 1).\
                        Conducting a help(phase_angle) will tell you \
                        Typical num_tangle and num_gangles to use')

                unique_geom['symmetry'] = 'true'
                nt_uni = len(np.unique((tweight*1e6).astype(int))) #unique to 1ppm  
                unique_geom['num_tangle'] = nt_uni
                ng_uni = len(np.unique((gweight*1e6).astype(int)))  #unique to 1ppm 
                unique_geom['num_gangle'] = ng_uni
                unique_geom['ubar1'] = ubar1[0:ng_uni, 0:nt_uni]
                unique_geom['ubar0'] = ubar0[0:ng_uni, 0:nt_uni]
                unique_geom['latitude'] = lat[0:nt_uni]
                unique_geom['longitude'] = lon[0:ng_uni] 
                #adjust weights since we will have to multiply everything by 2 
                adjust_gweight = num_tangle/nt_uni
                adjust_tweight = num_gangle/ng_uni
                unique_geom['gangle'], unique_geom['gweight'] = gangle[0:ng_uni] ,adjust_gweight*gweight[0:ng_uni]
                unique_geom['tangle'], unique_geom['tweight'] = tangle[0:nt_uni],adjust_tweight*tweight[0:nt_uni]
                unique_geom['cos_theta'] = cos_theta 
                #add this to disco
                self.inputs['disco'] = unique_geom
                self.inputs['disco']['full_geometry'] = full_geom
            else:
                full_geom['symmetry'] = 'false'
                self.inputs['disco'] = full_geom

    def transit_geometry(self, num_zenith=10, num_sector=8, inclination=np.pi/2,
        zenith_edges=None, sector_edges=None):
        """
        Defines the geometry for a 3D transmission calculation (evaluated at mid-transit).
        Use this instead of `phase_angle` before running `atmosphere_3d`, `clouds_3d` and
        `spectrum(opa, calculation='transmission', dimension='3d')`.

        The atmosphere is divided into columns defined by a zenith slice (angle from the
        terminator plane, from -pi/2 on the dayside to pi/2 on the nightside) and an
        azimuthal sector (angle in the terminator plane, measured from the north pole).
        See MacDonald & Lewis (2022) Figure 2.

        Parameters
        ----------
        num_zenith : int
            Number of zenith slices from the dayside to the nightside. Must be even so
            that the terminator plane is a slice boundary. Default=10, uniformly spaced
        num_sector : int
            Number of azimuthal sectors around the terminator. Default=8, uniformly spaced
        inclination : float
            Orbital inclination in radians (Default = pi/2, edge on). This tilts the
            terminator with respect to the planet's equator by pi/2-inclination.
        zenith_edges : array
            (Optional) Supply your own zenith slice boundaries (radians), increasing from
            -pi/2 to pi/2 and including 0. Useful for resolving a narrow day-night transition.
            Overrides num_zenith.
        sector_edges : array
            (Optional) Supply your own azimuthal sector boundaries (radians), increasing
            and spanning 2pi. Overrides num_sector.
        """
        if isinstance(zenith_edges, type(None)):
            if np.mod(num_zenith, 2) != 0:
                raise Exception('num_zenith must be even so that the terminator plane is a slice boundary')
            zenith_edges = np.linspace(-np.pi/2, np.pi/2, num_zenith+1)
        zenith_edges = np.array(zenith_edges, dtype=float)
        if ((not np.isclose(zenith_edges[0], -np.pi/2)) or (not np.isclose(zenith_edges[-1], np.pi/2))
            or (np.min(np.abs(zenith_edges)) > 1e-10) or np.any(np.diff(zenith_edges) <= 0)):
            raise Exception('zenith_edges must increase from -pi/2 to pi/2 and include 0')

        if isinstance(sector_edges, type(None)):
            sector_edges = np.linspace(-np.pi, np.pi, num_sector+1)
        sector_edges = np.array(sector_edges, dtype=float)
        if ((not np.isclose(sector_edges[-1]-sector_edges[0], 2*np.pi)) or np.any(np.diff(sector_edges) <= 0)):
            raise Exception('sector_edges must increase and span 2pi')

        theta = 0.5*(zenith_edges[1:] + zenith_edges[:-1])
        phi = 0.5*(sector_edges[1:] + sector_edges[:-1])
        ng, nt = len(theta), len(phi)

        lat2d, lon2d = compute_transit_disco(theta, phi, inclination)

        #zenith slices take the place of gauss angles, and azimuthal sectors
        #take the place of tchebychev angles so the 3d machinery is unchanged
        geom = {}
        geom['transit'] = True
        geom['calculation'] = 'transmission'
        geom['symmetry'] = 'false'
        geom['num_gangle'], geom['num_tangle'] = ng, nt
        geom['gangle'], geom['gweight'] = theta, np.diff(zenith_edges)
        geom['tangle'], geom['tweight'] = phi, np.diff(sector_edges)
        #these are the column labels used to read the regridded 3d input (see regrid_transit)
        geom['longitude'], geom['latitude'] = theta, phi
        #these are the true planet latitude/longitude of each column
        geom['transit_latitude'], geom['transit_longitude'] = lat2d, lon2d
        geom['theta_edges'], geom['phi_edges'] = zenith_edges, sector_edges
        geom['inclination'] = inclination
        geom['cos_theta'] = 1.0
        geom['ubar0'], geom['ubar1'] = np.ones((ng, nt)), np.ones((ng, nt))

        self.inputs['phase_angle'] = 0
        self.inputs['disco'] = geom

    def phase_curve_geometry(self, calculation, phase_grid, num_gangle=10, num_tangle=10): 
        """
        Geometry setup for phase curve calculation. This computes all the 
        necessary 

        Parameters 
        ----------
        calculation : str 
            'reflected' or 'thermal'
        phase_grid : float 
            phase angle grid to compute phase curve in radians
        num_gangle : int 
            number of gauss angles, equivalent to longitude 
        num_tangle : int 
            number of tchebychev angles, equivalent to latitude 
        """
        if min(phase_grid)<0:raise Exception('Input minimum of phase grid less than 0. Input phase_grid such that there are only values between 0-2pi')
        if max(phase_grid)>np.pi*2:raise Exception('Input maximum of phase grid is greater than 2pi. Input phase_grid such that there are only values between 0-2pi')
        self.inputs['phase_angle'] = phase_grid
        
        ng = int(num_gangle)
        nt = int(num_tangle)

        gangle,gweight,tangle,tweight = get_angles_3d(ng, nt) 
        def compute_angles(phase):
            out = {}
            #planet disk is divided into gaussian and chebyshev angles and weights for perfoming the 
            #intensity as a function of planetary phase angle 
            ubar0, ubar1, cos_theta,lat,lon = compute_disco(ng, nt, gangle, tangle, phase)

            #build dictionary
            out['num_gangle'] = ng
            out['num_tangle'] = nt 
            out['gangle'], out['gweight'],out['tangle'], out['tweight'] = gangle,gweight,tangle,tweight
            out['latitude'], out['longitude']  = lat, lon 
            out['cos_theta'] = cos_theta 
            out['ubar0'], out['ubar1'] = ubar0, ubar1 
            out['symmetry'] = 'false'
            return out 

        full_geom = {}
        for iphase in self.inputs['phase_angle'] :  
            if calculation == 'thermal': 
                #this may seem odd but for thermal emission, flux 
                #emits at all angles. 
                #so for all phases we need the same integrable geometry
                full_geom[iphase] = compute_angles(0)
            elif calculation == 'reflected': 
                full_geom[iphase] = compute_angles(iphase)
            else: 
                raise Exception('Phase curve setup only works for calculation=thermal or reflected')


        self.inputs['disco'] = full_geom
        self.inputs['disco']['calculation'] = calculation
    
    def gravity(self, gravity=None, gravity_unit=None, 
        radius=None, radius_unit=None, mass = None, mass_unit=None):
        """
        Get gravity based on mass and radius, or gravity inputs 

        Parameters
        ----------
        gravity : float 
            (Optional) Gravity of planet 
        gravity_unit : astropy.unit
            (Optional) Unit of Gravity
        radius : float 
            (Optional) radius of planet MUST be specified for thermal emission!
        radius_unit : astropy.unit
            (Optional) Unit of radius
        mass : float 
            (Optional) mass of planet 
        mass_unit : astropy.unit
            (Optional) Unit of mass 
        """
        if (mass is not None) and (radius is not None):
            m = (mass*mass_unit).to(u.g)
            r = (radius*radius_unit).to(u.cm)
            g = (c.G.cgs * m /  (r**2)).value
            self.inputs['planet']['radius'] = r.value
            self.inputs['planet']['radius_unit'] = 'cm'
            self.inputs['planet']['mass'] = m.value
            self.inputs['planet']['mass_unit'] = 'g'
            self.inputs['planet']['gravity'] = g
            self.inputs['planet']['gravity_unit'] = 'cm/(s**2)'
        elif gravity is not None:
            g = (gravity*gravity_unit).to('cm/(s**2)')
            g = g.value
            self.inputs['planet']['gravity'] = g
            self.inputs['planet']['gravity_unit'] = 'cm/(s**2)'
            self.inputs['planet']['radius'] = np.nan
            self.inputs['planet']['radius_unit'] = 'Radius not specified'
            self.inputs['planet']['mass'] = np.nan
            self.inputs['planet']['mass_unit'] = 'Mass not specified'
        else: 
            raise Exception('Need to specify gravity or radius and mass + additional units')
    
    def setup_climate(self):
        """
        Turns off planet specific things, so program can run as usual
        """
        self.inputs['calculation'] ='climate'
        #climate needs the level fluxes, as energies integrated over each wavenumber bin
        self.inputs['approx']['get_lvl_flux'] = True
        self.inputs['approx']['integrated_energy'] = True

        self.inputs['approx']['rt_params']['common']['raman'] = 2 #turning off raman scattering
        #auto turn on zero phase for now there is no use giving users a choice in disk gauss angle 
        self.phase_angle(0,num_gangle=10,num_tangle=1) #auto turn on zero phase

        #set didier raw data -- NEED TO CHECK WHAT THIS IS
        #t_table=np.loadtxt(os.path.join(__refdata__,'climate_INPUTS/tlog'),usecols=[0],unpack=True)
        #p_table=np.loadtxt(os.path.join(__refdata__,'climate_INPUTS/plog'),usecols=[0],unpack=True)

        #grad=np.zeros(shape=(53,26))
        #cp = np.zeros(shape=(53,26))
        
        #grad_inp, i_inp, j_inp = np.loadtxt(os.path.join(__refdata__,'climate_INPUTS/GRAD_FOR_PY_Y28'),usecols=[0,1,2],unpack=True)
        #for i in range(len(grad_inp)):
        #    grad[int(i_inp[i]-1),int(j_inp[i]-1)]=grad_inp[i]
        
        cp_grad = json.load(open(os.path.join(__refdata__,'climate_INPUTS','specific_heat_p_adiabat_grad.json')))

        #log10 base temperature Kelvin 
        self.inputs['climate']['t_table'] = np.array(cp_grad['temperature'])
        #log10 base pressure bars 
        self.inputs['climate']['p_table'] = np.array(cp_grad['pressure'])
        #\nabla_ad = d ln T/ d ln P |_S (at constant entropy)
        self.inputs['climate']['grad'] = np.array(cp_grad['adiabat_grad'])
        #log Cp (erg/g/K);Specific heat at constant pressure for the same H/He 
        self.inputs['climate']['cp'] = np.array(cp_grad['specific_heat'])


    

    def setup_nostar(self):
        """
        Turns off planet specific things, so program can run as usual
        """
        self.inputs['approx']['rt_params']['common']['raman'] = 2 #turning off raman scattering
        self.inputs['star']['database'] = 'nostar'
        self.inputs['star']['temp'] = 'nostar'
        self.inputs['star']['logg'] = 'nostar'
        self.inputs['star']['metal'] = 'nostar'
        self.inputs['star']['radius'] = 'nostar'
        self.inputs['star']['radius_unit'] = 'nostar' 
        self.inputs['star']['flux'] = 'nostar' 
        self.inputs['star']['wno'] = 'nostar' 
        self.inputs['star']['semi_major'] = 'nostar' 
        self.inputs['star']['semi_major_unit'] = 'nostar' 

    def star(self,opannection,temp=None, metal=None, logg=None ,radius = None, radius_unit=None,
        semi_major=None, semi_major_unit = None, #deq = False, 
        database='phoenix',filename=None, w_unit=None, f_unit=None):
        """
        Get the stellar spectrum using stsynphot and interpolate onto a much finer grid than the 
        planet grid. 

        Parameters
        ----------
        opannection : class picaso.RetrieveOpacities
            This is the opacity class and it's needed to get the correct wave info and raman scattering cross sections
        temp : float 
            (Optional) Teff of the stellar model if using the stellar database feature. 
            Not needed for filename option. 
        metal : float 
            (Optional) Metallicity of the stellar model if using the stellar database feature. 
            Not needed for filename option. 
        logg : float 
            (Optional) Logg cgs of the stellar model if using the stellar database feature. 
            Not needed for filename option. 
        radius : float 
            (Optional) Radius of the star. Only needed as input if you want relative flux units (Fp/Fs)
        radius_unit : astropy.unit
            (Optional) Any astropy unit (e.g. `radius_unit=astropy.unit.Unit("R_sun")`)
        semi_major : float 
            (Optional) Semi major axis of the planet. Only needed to compute fp/fs for albedo calculations. 
        semi_major_unit : astropy.unit 
            (Optional) Any astropy unit (e.g. `radius_unit=astropy.unit.Unit("au")`)
        database : str 
            (Optional) The stsynphot grid to pull the stellar spectrum from, which must be in
            $PYSYN_CDBS/grid. Default is 'phoenix' (downloaded by picaso-data setup --bundle default-planet).
            Another common choice is 'ck04models' (Castelli & Kurucz 2004). None also means 'phoenix'.
        filename : str 
            (Optional) Upload your own stellar spectrum. File format = two column white space (wave, flux). 
            Must specify w_unit and f_unit 
        w_unit : str 
            (Optional) Astropy Unit 
        f_unit : str 
            (Optional) Astrpy Unit 
        """
        #most people will just upload their thing from a database
        if (not isinstance(radius, type(None))):
            r = (radius*radius_unit).to(u.cm).value
            radius_unit='cm'
        else :
            r = np.nan
            radius_unit = "Radius not supplied"

        #add semi major axis if supplied 
        if (not isinstance(semi_major, type(None))):
            semi_major = (semi_major*semi_major_unit).to(u.cm).value
            semi_major_unit='cm'
        else :
            if 'climate' in self.inputs['calculation']:raise Exception('star function requires semi_major and semi_major_input when running climate')
            semi_major = np.nan
            semi_major_unit = "Semi Major axis not supplied"        

        #upload from file  
        if (not isinstance(filename,type(None))):
            star = np.genfromtxt(filename, dtype=(float, float), names='w, f')
            flux = star['f']
            wave = star['w']
            user_spectrum = dict(wave=wave, flux=flux)
            ST_SS = SourceSpectrum(Empirical1D, points=wave*u.Unit(w_unit), lookup_table=flux*u.Unit(f_unit))
            wno_star, flux_star = _source_spectrum_to_wno(ST_SS)
        elif ((not isinstance(temp, type(None))) & (not isinstance(metal, type(None))) & (not isinstance(logg, type(None)))):
            if database is None: database = 'phoenix'
            user_spectrum = None
            #cached and read-only, see _grid_stellar_spectrum
            wno_star, flux_star = _grid_stellar_spectrum(database, float(temp), float(metal), float(logg))
        else: 
            raise Exception("Must enter 1) filename,w_unit & f_unit OR 2)temp, metal & logg ")
        
        # energies integrated over each wavenumber bin? (always True for climate, see approx)
        integrated_energy = self.inputs['approx'].get('integrated_energy', False)

        wno_planet = opannection.wno

        #this adds stellar shifts 'self.raman_stellar_shifts' to the opacity class
        #the cross sections are computed later 
        if self.inputs['approx']['rt_params']['common']['raman'] == 0: 
            max_shift = np.max(wno_planet)+6000 #this 6000 is just the max raman shift we could have 
            min_shift = np.min(wno_planet) -2000 #it is just to make sure we cut off the right wave ranges
            #do a fail safe to make sure that star is on a fine enough grid for planet case 
            fine_wno_star = np.linspace(min_shift, max_shift, len(wno_planet)*5)
            fine_flux_star = np.interp(fine_wno_star,wno_star, flux_star)
            
            opannection.compute_stellar_shits(fine_wno_star, fine_flux_star)
            bin_flux_star = opannection.unshifted_stellar_spec
            unit_flux =  'ergs cm^{-2} s^{-1} cm^{-1}'

        #integrated energies need the stellar flux integrated over each bin (energy per bin), 
        #whatever the raman setting is. the raman shifts above are ratios, so they are unaffected
        if integrated_energy:
            if not ((not np.isnan(semi_major)) & (not np.isnan(r))): 
                raise Exception ('semi_major and r parameters are not provided but are needed to compute relative fluxes for climate calculations or when integrated_energy is requested')

            # Ensure valid values for interpolation
            mask_valid = flux_star > 1e-30  
            if not np.all(mask_valid):
                wno_star, flux_star = wno_star[mask_valid], flux_star[mask_valid]

            # Log-space interpolation
            interpolator = interp1d(np.log10(wno_star), np.log10(flux_star), kind='linear',
                                    fill_value='extrapolate', bounds_error=False)
            fine_flux_star = 10**interpolator(np.log10(wno_planet))
            
            # Compute binned flux using trapezoidal integration
            fine_flux_star = np.array([_trapz(fine_flux_star[(wno_planet >= wno_planet[i]) &
                                                        (wno_planet <= wno_planet[i+1])],
                                        x=-1/wno_planet[(wno_planet >= wno_planet[i]) &
                                                        (wno_planet <= wno_planet[i+1])])
                                if i < len(wno_planet) - 1 else 0 for i in range(len(wno_planet))])

            # Linear extrapolation for the last point
            if len(wno_planet) > 2:
                slope = (fine_flux_star[-2] - fine_flux_star[-3]) / (wno_planet[-2] - wno_planet[-3])
                fine_flux_star[-1] = fine_flux_star[-2] + slope * (wno_planet[-1] - wno_planet[-2])

            # Handle NaNs and zeros
            mask = np.logical_or(np.isnan(fine_flux_star), fine_flux_star == 0)
            if np.sum(mask) > 20:
                print(f"Having to replace {len(fine_wno_star[mask])} zeros or nans in stellar spectra")
                non_zero_indices = np.where(~mask)[0]
                fine_flux_star[mask] = np.interp(wno_planet[mask], wno_planet[non_zero_indices], fine_flux_star[non_zero_indices])
            

            opannection.unshifted_stellar_spec = fine_flux_star  
            bin_flux_star = fine_flux_star          
            unit_flux =  'ergs cm^{-2} s^{-1}'
        elif self.inputs['approx']['rt_params']['common']['raman'] != 0:
            bin_flux_star = _bin_stellar_spectrum(wno_star, flux_star, wno_planet)
            opannection.unshifted_stellar_spec =bin_flux_star
            unit_flux =  'ergs cm^{-2} s^{-1} cm^{-1}'
        
        
        #only compute relative flux if stellar radius and semi major axis are provided
        if ((not np.isnan(semi_major)) & (not np.isnan(r))): 
            opannection.relative_flux = bin_flux_star * (r/semi_major)**2
        else: 
            opannection.relative_flux = bin_flux_star*0 + 1 #no semi major supplied and so no relative flux exists 

        self.inputs['star']['database'] = database
        self.inputs['star']['temp'] = temp
        self.inputs['star']['logg'] = logg
        self.inputs['star']['metal'] = metal
        self.inputs['star']['radius'] = r 
        self.inputs['star']['radius_unit'] = radius_unit 
        self.inputs['star']['flux'] = bin_flux_star
        self.inputs['star']['flux_unit'] =unit_flux
        self.inputs['star']['relative_flux'] =opannection.relative_flux
        self.inputs['star']['relative_flux_unit'] = f'(Rs/Sa)^2 * {unit_flux}'
        self.inputs['star']['wno'] = wno_planet
        self.inputs['star']['semi_major'] = semi_major 
        self.inputs['star']['semi_major_unit'] = semi_major_unit    
        self.inputs['star']['filename'] = filename
        self.inputs['star']['w_unit'] = w_unit
        self.inputs['star']['f_unit'] = f_unit 
        self.inputs['star']['user_spectrum'] = user_spectrum
        #a new star invalidates any stellar heterogeneity set up for the previous one (see tlse())
        self.inputs['star']['tlse'] = None

    @cite('10.3847/1538-4357/aaa08c', feature='Stellar heterogeneity (TLSE)')
    def tlse(self, opannection, fhet=0.0, thet=None, tphot=None):
        """
        Accounts for unocculted stellar heterogeneities (spots or faculae) through the
        transit light source effect (TLSE) of Rackham et al. 2018 (ApJ 853, 122).
        Must be called after `star()`, and only works with stellar grid models
        (`star(temp=, metal=, logg=)`), not a user supplied stellar spectrum.

        A single heterogeneity component at temperature `thet` covers a fraction
        `fhet` of the visible stellar disk, and the rest of the disk (including the
        transit chord) is photosphere at temperature `tphot`. The observed transit
        depth is then the true transit depth times (Rackham et al. 2018 Eqn. 2)

            epsilon = 1 / (1 - fhet * (1 - S_het / S_phot))

        where S_het and S_phot are the stellar grid spectra at `thet` and `tphot` (with
        the metallicity, logg and database given to `star()`). This is the
        (fhet, Thet, Tphot) parameterization used in e.g. Moran et al. 2023 (doi:10.3847/2041-8213/accb9c).
        `thet` < `tphot` describes spots and `thet` > `tphot` faculae.

        This only changes transit depth calculations: reflected light and thermal
        emission are unaffected. fhet=0 (or thet=tphot) gives epsilon=1, i.e. no heterogeneity.

        Parameters
        ----------
        opannection : class picaso.RetrieveOpacities
            Opacity class, needed for the wavenumber grid
        fhet : float
            Fraction (0-1) of the visible stellar disk covered by the heterogeneity. Default 0 (no heterogeneity).
        thet : float
            (Optional) Temperature (K) of the heterogeneity. Default = tphot
        tphot : float
            (Optional) Temperature (K) of the stellar photosphere. Default = the `temp` given to `star()`
        """
        star = self.inputs['star']
        if star.get('flux', None) is None or isinstance(star.get('flux'), str):
            raise Exception('Run star() with a stellar grid model (temp, metal, logg) before tlse()')
        if star.get('filename', None) is not None:
            raise Exception('tlse() needs stellar grid models (star(temp=, metal=, logg=)), '
                            'it cannot be used with a user supplied stellar spectrum (star(filename=))')
        if not (0 <= fhet < 1):
            raise ValueError(f'fhet must be between 0 and 1 (exclusive of 1), got {fhet}')

        tphot = star['temp'] if tphot is None else tphot
        thet = tphot if thet is None else thet
        wno = opannection.wno

        if (fhet == 0) or (thet == tphot):
            epsilon = np.ones(len(wno))
        else:
            database, metal, logg = star['database'], star['metal'], star['logg']
            s_phot = _bin_stellar_spectrum(*_grid_stellar_spectrum(database, float(tphot), float(metal), float(logg)), wno)
            s_het = _bin_stellar_spectrum(*_grid_stellar_spectrum(database, float(thet), float(metal), float(logg)), wno)
            epsilon = 1.0 / (1.0 - fhet * (1.0 - s_het / s_phot))

        self.inputs['star']['tlse'] = {'fhet': fhet, 'thet': thet, 'tphot': tphot,
                                       'wno': wno, 'epsilon': epsilon}
        #recorded whenever tlse() runs (even fhet=0), consistent with driver.references()
        self.inputs.setdefault('references', {})['picaso.justdoit.inputs.tlse'] = True


    def atmosphere(self, df=None, filename=None, exclude_mol=None,
        mh=None, cto_absolute=None, cto_relative=None, chem_method=None,
        #for now the next line is only climate params 
        quench=False,no_ph3=False,cold_trap=False,vol_rainout=False,
        #these only used for photochem climate 
        photochem_init_args=None,
        **pd_kwargs):
        """
        Builds a dataframe and makes sure that minimum necessary parameters have been suplied.
        Sets number of layers in model.  

        Parameters
        ----------
        df : pandas.DataFrame or dict
            (Optional) Dataframe with volume mixing ratios and pressure, temperature profile. 
            Must contain pressure (bars) at least one molecule
        filename : str 
            (Optional) Filename with pressure, temperature and volume mixing ratios.
            Must contain pressure at least one molecule
        exclude_mol : str, list of str, or dict
            (Optional) Opacity-only exclusion control used for exploratory
            spectroscopy and climate calculations (e.g. to see how much a
            molecule heats or cools the atmosphere). This does NOT change chemistry,
            mean molecular weight, density, or other non-opacity atmospheric properties.
            Line exclusion in climate runs requires separable opacities
            (e.g. method='resortrebin'), not premixed ck tables.
            Supported forms are:
            - ``'H2O'`` or ``['H2O', 'CO2']`` to exclude all opacity types
              associated with each molecule
            - ``{'H2O': ['line', 'continuum'], 'CO2': ['all']}`` to exclude
              only selected opacity classes
            Valid opacity types are ``line``, ``continuum``, ``rayleigh``, and
            ``all``.
        mh : float 
            Metallicity relative to Solar 
        cto_relative : float 
            Carbon-to-Oxygen Ratio relative to Solar (Solar value is determined by `chem_method`)
        cto_absolute : float
            Carbon-to-Oxygen Ratio in absolute terms (e.g. 0.55)
        chem_method : str 
            Current options: 
            - 'visscher' : uses the 2121 chemical equilibrium tables computed by Channon Visscher via the function `chemeq_visscher`
                if 'visscher' needs to input: mh and cto 
            - 'visscher_1060' : uses the chemical equilibrium tables computed by Channon Visscher on the 1060 grid via the function `chemeq_visscher`
                if 'visscher' needs to input: mh and cto 
            - 'photochem' : users photochem model by Nick Wogan
                if 'photochem' user needs to input photochem_init_args and photochem_TOA_pressure
            - 'on-the-fly' : Computes equilibrium chemistry on-the-fly with the equilibrium solver in `Photochem`.
        quench : bool 
            Climate only, default = False: no quencing
        no_ph3 : bool 
            Climate only chem hack, default=False: True removes any PH3 from the atmosphere 
        cold_trap : bool 
            Climate only chem hack, default=False: Force H2O and NH3 abundances to be cold trapped after condensation.
        vol_rainint : bool ;
            Climate only chem hack, default=False: will rainout volatiles like H2O, CH4 and NH3 in diseq runs as in equilibrium model when applicable
        photochem_init_args : dict
            Dictionary containing initialization arguments for photochem. Should contain the following keys
            - "mechanism_file" : str
                Path to the file describing the reaction mechanism
            - "stellar_flux_file" : str
                Path to the file describing the stellar UV flux.
            - "planet_mass" : float
                Planet mass in grams
            - "planet_radius" : float
                Planet radius in cm
            - "nz" : int, optional
                The number of layers in the photochemical model, by default 100
            - "P_ref" : float, optional
                Pressure level corresponding to the planet_radius, by default 1e6 dynes/cm^2
            - "thermo_file" : str, optional
                Optionally include a dedicated thermodynamic file.
            - "TOA_pressure" : float
            Pressure at the top of the atmosphere for photochem, by default 1e-7 bar. Unit must be in dynes/cm^2
        verbose : bool 
            (Optional) prints out warnings. Default set to True
        pd_kwargs : kwargs 
            Key word arguments for pd.read_csv to read in supplied atmosphere file 
        """        
        
        #if a dataframe was input lets check it out and set nlevels
        if not isinstance(df, type(None)):
            if ((not isinstance(df, dict )) & (not isinstance(df, pd.core.frame.DataFrame ))): 
                raise Exception("df must be pandas DataFrame or dictionary")
            else:
                self.nlevel=df.shape[0] 
        #if a filename was input lets read it and set nlevels
        elif not isinstance(filename, type(None)):
            df = pd.read_csv(filename, **pd_kwargs)
            self.nlevel=df.shape[0] 
        
        #if we already have a dataframe in here let's just define df as is assume the user wants to modify chem with only a PT
        elif isinstance(self.inputs['atmosphere']['profile'] ,pd.core.frame.DataFrame ): 
            df = self.inputs['atmosphere']['profile']
        else:
            if 'climate' in self.inputs['calculation']:
                raise("Could not find a starting dataframe in inputs['atmosphere']['profile']. You are running a climate model so this dataframe is usually initialized in inputs_climate() function that needs a temp_guess and pressure_guess. You can also use the function add_PT() or set it yourself manually. ")
            else:
                raise Exception("Could not find a starting dataframe in inputs['atmosphere']['profile'] and no df or filename were specified")

        #if we dont have pressure in the dataframe its a full stop. 
        if 'pressure' not in df.keys(): 
            raise Exception("Check column names. `pressure` must be included. For climate runs set your initial guess in `inputs_climate` before running atmosphere class to set the chemistry")
        
        #if we dont have temperature that might be okay.. this means its a climate model and we dont have a T
        if ('temperature' not in df.keys()):
            #if its not a climate calculation, then full stop
            if 'climate' not in self.inputs['calculation']:
                raise Exception("`temperature` not specified as a column/key name")

        self.inputs['atmosphere']['exclude_mol'] = normalize_exclude_mol(exclude_mol)

        #sort by pressure to make sure 0 index is low pressure, last index is high pressure
        self.inputs['atmosphere']['profile'] = df.sort_values('pressure').reset_index(drop=True)

        #lastly check to see if the atmosphere is non-H2 dominant. 
        #if it is, let's turn off Raman scattering for the user. 
        if df.shape[1]>2:
            if (("H2" not in df.keys()) and (self.inputs['approx']['rt_params']['common']['raman'] != 2)):
                self.inputs['approx']['rt_params']['common']['raman'] = 2
            elif (("H2" in df.keys()) and (self.inputs['approx']['rt_params']['common']['raman'] != 2)): 
                if df['H2'].min() < 0.7: 
                    self.inputs['approx']['rt_params']['common']['raman'] = 2

        if chem_method is not None:
            if not isinstance(chem_method, str):
                raise Exception('chem_method must be of type str')
            if mh is None:
                raise Exception("Specify mh when chem_method is set")
            if cto_relative is None and cto_absolute is None:
                raise Exception("Specify cto_relative or cto_absolute when chem_method is set")
            if cto_relative is not None and cto_absolute is not None:
                raise Exception("Specify cto_relative or cto_absolute. Do not specify both.")
            if chem_method not in ['visscher_1060', 'visscher', 'visscher_2121','on-the-fly', 'photochem']:
                raise Exception(f"A chem option {chem_method} is not valid.") 
            
            if chem_method in ['visscher', 'visscher_2121','on-the-fly', 'photochem']:
                solar_cto = LODDERS2020_C_TO_O
            elif chem_method == 'visscher_1060':
                solar_cto = 0.458

            if cto_absolute is None:
                warnings.warn(
                    "The input `cto_relative` was converted to an absolute C/O ratio "
                    f"assuming a Solar C/O = {solar_cto:.3f}"
                )
                cto_absolute = cto_relative*solar_cto
            elif cto_relative is None:
                cto_relative = cto_absolute/solar_cto
   
            if chem_method == 'photochem':
                if photochem_init_args is None:
                    raise Exception("Specify photochem_init_args when chem_method is set to 'photochem'.")
                self.inputs['atmosphere']['photochem_init_args'] = photochem_init_args
            else:
                if photochem_init_args is not None:
                    raise Exception("photochem_init_args were provided but chem_method is not set to 'photochem'.")

            self.inputs['atmosphere']['mh'] = mh
            self.inputs['atmosphere']['cto_relative'] = cto_relative
            self.inputs['atmosphere']['cto_absolute'] = cto_absolute # might be None, if chem_method != 'visscher'
            self.inputs['approx']['chem_method'] = chem_method

            self.chemistry_handler()
        else:
            # If chem_method is None, none of these optional inputs should be specified.
            if mh is not None:
                raise Exception("mh was provided but chem_method is None; please specify a chemistry method.")
            if cto_relative is not None or cto_absolute is not None:
                raise Exception(
                    "cto_relative or cto_absolute were provided but chem_method is None; " \
                    "please specify a chemistry method."
                    )
            if photochem_init_args is not None:
                raise Exception("photochem_init_args were provided but chem_method is None; please specify a chemistry method.")

        #SET ATMOSPHERE APPROXIMATIONS 
        #if this is not a climate calculation and one of the parameters is True, then braek the code 
        #TODO: allow users to run these approx for forward models.
        if (self.inputs['calculation'] != 'climate'):
            if np.any([ quench,  no_ph3,  cold_trap,  vol_rainout]):
                raise Exception (f"'quench','no_ph3','cold_trap','vol_rainout' are a climate kwargs and climate calculation is not specified so this will not do anything to the user input chemistry. Please set to false to not avoid confusion. In a later update we could create a portal to these kwargs for the forward modeling.")
        
        #if we've made it this far lets just save the approximation params in chem_params
        self.inputs['approx']['chem_params']=self.inputs['approx'].get('chem_params',{})
        for ikey,ibool in zip(['quench','no_ph3','cold_trap','vol_rainout'],
                              [ quench,  no_ph3,  cold_trap,  vol_rainout]):
            self.inputs['approx']['chem_params'][ikey]=ibool

    def chemistry_handler(self, chemistry_table=None):
        """
        This function sets the chemistry table that we want to use, whether it is the 1060, 2121 and if we want to 
        do photohchemistry.

        Parameters
        ----------
        chemistry_table : str
            Chemistry table type
        """

        # Are we running chemistry or just setting inputs?
        # if the user has supplied a T and P we will just assume they want to run chemistry
        atmosphere_profile = self.inputs['atmosphere']['profile']
        if 'temperature' in atmosphere_profile and 'pressure' in atmosphere_profile:
            run = True
        else: 
            run = False

        # If custom chemistry_table is input, then we do interpolation and return
        if chemistry_table is not None:
            self.inputs['approx']['chem_method'] = 'chemistry_table'
            if run: self.chem_interp(chemistry_table)
            return

        # If no custom chemistry_table, then we will do chemistry based on "chem_method"
        chem_method = self.inputs['approx'].get('chem_method')
        chem_method_str = str(chem_method)

        # Check for validity
        if chem_method_str not in ['visscher_1060', 'visscher', 'on-the-fly', 'photochem']:
            raise Exception(
                f"A chem option {chem_method_str} is not valid. Likely you specified method='resortrebin'"
                " in opannection but did not run `atmosphere()` function after inputs_climate."
                ) 
        
        # Initialize photochem if needed
        if chem_method_str == 'photochem' and 'pc' not in self.inputs['climate']:
            self.photochem_init()

        # Return if we are not running
        if not run:
            return

        # Run chemistry
        mh = self.inputs['atmosphere'].get('mh')
        cto_relative = self.inputs['atmosphere'].get('cto_relative')
        cto_absolute = self.inputs['atmosphere'].get('cto_absolute')
        if chem_method_str == 'visscher_1060':            
            self.chemeq_visscher_1060(cto_relative, np.log10(mh))   
        elif ((chem_method_str == 'visscher') or (chem_method_str == 'visscher_2121')):  
            self.chemeq_visscher_2121(cto_absolute, np.log10(mh)) 
        elif chem_method_str == 'on-the-fly' or chem_method_str == 'photochem':
            # chem_method of "photochem" still needs equilibrium chemistry.
            self.chemeq_on_the_fly(cto_absolute, np.log10(mh))

    def volatile_rainout(self,quench_levels,species_to_consider = ['H2O', 'CH4','NH3']):
        """
        Enforces rainout along pvap. So far these are only H2O, CH4 and NH3, since these are the only major species 
        that are in the abundance tables and would be expected to rainout.

        Parameters
        ----------
        quench_levels :
            Layer in the atmosphere where each of the species is quenched.
        species_to_consider : list of str
            Default is ['H2O', 'CH4','NH3']
        """
        
        quench_molecules = np.concatenate([i.split('-') for i in quench_levels.keys()])
        quench_by_molecule={}
        
        #Q TO JM: Do we only want to loop through the three below 
        
        species_to_adjust = [i for i in species_to_consider if i in self.inputs['atmosphere']['profile'].keys()]

        #species_to_adjust = [i for i in cld_species if i in self.inputs['atmosphere']['profile'].keys()]
        #species_to_adjust = [i for i in species_to_adjust if i in consider_only_these]
        

        #only consider the three above for now
        
        
        for iq in quench_levels.keys():
            for imol in species_to_adjust: 
                if imol in iq: 
                    if quench_levels[iq] < self.nlevel:
                        quench_by_molecule[imol]=quench_levels[iq]
                    else: #this case is if we extended the atmosphere for a deep quench level, the most bottom level abundance is the quench level
                        quench_by_molecule[imol]=self.nlevel-1

        H2 = self.inputs['atmosphere']['profile']['H2'].values
        for imol in species_to_adjust: 
            old = self.inputs['atmosphere']['profile'].loc[:,imol].values 
            #skip anything we dont have a quench level for
            if imol not in quench_molecules: continue 

            get_pvap = getattr(vj.pvaps,imol,0)
            
            #only proceed if we actually have a saturation vapor pressure curve
            if get_pvap !=0:
                #get the quench abundance so we have a point of comparison
                quench_abundance=self.inputs['atmosphere']['profile'].loc[quench_by_molecule[imol],imol]
                #for above layers to the quench point at depth 
                for i in range(0,quench_by_molecule[imol]+1): 
                    #get the pvap abundance at this temperature 
                    pvap_abundance = get_pvap(self.inputs['atmosphere']['profile'].loc[i,'temperature'])*1e-6
                    #compare and reset the profile abundance 
                    if pvap_abundance < quench_abundance:
                        self.inputs['atmosphere']['profile'].loc[i,imol] = pvap_abundance
            
            new = self.inputs['atmosphere']['profile'].loc[:,imol].values 
            diff = old - new 
            H2 = H2 + diff 

        #reset H2 accordingly
        self.inputs['atmosphere']['profile'].loc[:,'H2'] = H2

    def cold_trap(self,species_to_consider = ['H2O','CH4','NH3']): 
        """
        Enforces cold trapping along the chemeq grid for any species included in the cld_species set. Currently only set
        for H2O, CH4 and NH3. 
        """
        #only adjust species that actually have chem computed 
        
        species_to_adjust = [i for i in species_to_consider if i in self.inputs['atmosphere']['profile'].keys()]
        H2 = self.inputs['atmosphere']['profile']['H2'].values
        for mol in species_to_adjust:
            #can generalize later for other mh and mmw but for now, good enough to gauge where to start coldtrapping
            cond_p, cond_t = vj.condensation_t(mol, 1, 2.2, pressure = self.inputs['atmosphere']['profile']['pressure'])            
            try:
                cond_layer = np.where(cond_t > self.inputs['atmosphere']['profile']['temperature'])[0][-1]
            except IndexError:
                    continue
            
            # need to ignore the bottom 10% of layers to avoid the changes in deep atmosphere to properly identify condensation layer
            #JM cutoff = int(0.1 * self.nlevel)  # Dynamically ignore bottom 10% of layers
            # relevant_layers = inverted[:self.nlevel - cutoff]
            # grad = np.abs(np.gradient(relevant_layers))  # Compute abundance gradient

            # unique_vals, counts = np.unique(inverted, return_counts=True)
            # mode_value = unique_vals[np.argmax(counts)]
            # threshold = mode_value * 0.01 # Define a threshold for significant drop (adjustable)

            # Find the first layer where the abundance starts to fall off
            # cond_idx = np.where(grad > threshold)[0]
            #JMcond_layer = self.nlevel - cutoff #- cond_idx[0]
            old = self.inputs['atmosphere']['profile'].loc[:,mol].values 
            for i in range(cond_layer-1, 0, -1): 
                if self.inputs['atmosphere']['profile'].loc[i,mol] < self.inputs['atmosphere']['profile'].loc[i-1,mol]:
                    self.inputs['atmosphere']['profile'].loc[i-1,mol] = self.inputs['atmosphere']['profile'].loc[i,mol]
            new = self.inputs['atmosphere']['profile'].loc[:,mol].values 
            diff = old - new 
            H2 = H2 + diff 
        
        #reset H2 accordingly
        self.inputs['atmosphere']['profile'].loc[:,'H2'] = H2

    def premix_atmosphere(self, opa=None, quench_levels=None, verbose=True):
        """
        Builds a dataframe and makes sure that minimum necessary parameters have been suplied.
        Sets number of layers in model.  
        Parameters
        ----------
        opa : class 
            Opacity class from opannection : RetrieveCks() 
        quench_levels : dict
            Dictionary with the quench levels for each molecule.
        """

        #get a chemistry table from opa if the user supplied it and it exists
        chemistry_table = getattr(opa, 'full_abunds', None)

        #now chemistry options can be enforced basically doing chemical equilibrium / photochem / only chemeq included
        self.chemistry_handler(chemistry_table=chemistry_table)

        #if a quench level dictionary is provided 
        if self.inputs['approx']['chem_params']['quench'] and isinstance(quench_levels,dict):
            if verbose: print('Quench=True; Adjusting quench chemistry')
            if len(quench_levels.keys())==0: 
                if verbose: print('Quench=True; But nothing has quenched. Might suggest increasing kzz if it is too low or switching to chemical equilibrium if deq chemistry is not needed.')
            else:
                self.adjust_quench_chemistry(quench_levels,chemistry_table)
       
        # volatile rainout 
        if self.inputs['approx']['chem_params']['vol_rainout'] and isinstance(quench_levels,dict): 
            if verbose: print(f'vol_rainout=True; Adjusting volatile rainout')
            if len(quench_levels.keys())==0: 
                if verbose: print('Quench=True; But nothing has quenched. Might suggest increasing kzz if it is too low or switching to chemical equilibrium if deq chemistry is not needed.')
            else: 
                self.volatile_rainout(quench_levels)

        # cold trap the condensibles 
        if self.inputs['approx']['chem_params']['cold_trap']: 
            if verbose: print(f'cold_trap=True; Adjusting cold trap')
            self.cold_trap()

        #zero out ph3 if hack requested
        if self.inputs['approx']['chem_params']['no_ph3']: 
            #check to see if its there, and zero out if it is 
            if verbose: print('no_ph3=True; Goodbye PH3!')
            if 'PH3' in self.inputs['atmosphere']['profile'].keys(): 
                self.inputs['atmosphere']['profile']['PH3'] = 0
    
    def premix_atmosphere_photochem(self,quench_levels=None, verbose=True):
        """
        This function runs the photochemistry model, and updates the chemical abundance profiles.

        Parameters
        ----------
        quench_levels : dict
            Dictionary with the quench levels for each molecule.
        verbose : bool
            If True, prints out the progress of the photochemistry model.
        """
        if verbose: print('Running photochem')
        #start by getting chemeq if it has been requested 
        self.chemistry_handler()
        #adjust quenching if we have levels to give us a better inital guess 
        if quench_levels!=None: self.adjust_quench_chemistry(quench_levels)
        
        #set photochem to run 
        pc = self.inputs['climate']['pc']
        #gets whatever kzz is specified either constant or self consistent
        kz = self.find_kzz()

        # Create a photochemistry dict if needed
        if 'photochemistry' not in self.inputs:
            self.inputs['photochemistry'] = {'initial_guess': None}
        # Grab the initial guess
        df_comp_guess = self.inputs['photochemistry'].get('initial_guess', None)     
        # Run photochemistry  
        df = pc.run_for_picaso(
                        self.inputs['atmosphere']['profile'], 
                        np.log10(float(self.inputs['atmosphere']['mh'])), 
                        float(self.inputs['atmosphere']['cto_relative']), 
                        kz, 
                        df_comp_guess=df_comp_guess
                    )
        # Save new DataFrame as an initial guess
        self.inputs['photochemistry']['initial_guess'] = df.copy()
        #reset kz to picaso dataframe to keep track of it
        #neb trying to commect this out as i htink this is not needed anymore 
        #df['kz']=kz
        self.inputs['atmosphere']['profile']  = df 
    
    def find_kzz(self):
        """
        Returns in this order: 
        1) self.inputs['atmosphere']['kzz']['constant_kzz']
        OR
        2) self.inputs['atmosphere']['kzz']['sc_kzz'] 
        OR 
        3) self.inputs['atmosphere']['profile']['kz'] 
        OR 
        None
        """
        kzz_dict = self.inputs['atmosphere'].get('kzz',self.inputs['atmosphere']['profile'])
        kz = kzz_dict.get('constant_kzz', kzz_dict.get('sc_kzz', kzz_dict.get('kz',None)))
        return np.array(kz)
    
    @cite('10.1088/0004-637X/797/1/41', '10.3847/2515-5172/add407', feature='Disequilibrium chemistry (quenching)')
    def adjust_quench_chemistry(self, quench_levels,chemistry_table=None):
        """
        Adjusts the abundances of quenched species in the chemistry profile based on the provided quench levels.
        CO2 is defaulted to do the Zahnle and Marley (2014) kinetic fix outlined in Wogan et al. 2025 research note. 

        Parameters
        ----------
        quench_levels : dict
            Dictionary with the quench levels for each molecule.
        """
        self.inputs.setdefault('references', {})['picaso.justdoit.inputs.adjust_quench_chemistry'] = True
        extend_deeper = False
        kinetic_CO2=True #since our old way was an "error" it seems like we should include htis as an option to be false
        
        df_atmo_og  = self.inputs['atmosphere']['profile']
        
        #kzz could be in a variety of different places.
        #creates a function to make sure correct kzz (sc or constant or from profile or None )
        #this is just needed for the case where things get extended to deeper layers
        kz = self.find_kzz()


        temperature = df_atmo_og['temperature'].values
        pressure = df_atmo_og['pressure'].values

        # Check if any quench level is deeper than the available pressure grid, if so, extend the pressure grid
        nlevel = len(temperature)
        if any(quench_levels[key] >= nlevel for key in quench_levels):
            extend_deeper = True
            print('Extending atmosphere profile deeper to accommodate deep quench levels.')

            # calculate dtdp to accurately extend profile
            for j in range(nlevel -1):
                dtdp=np.zeros(shape=(nlevel-1))
                dtdp[j] = (log( temperature[j]) - log( temperature[j+1]))/(log(pressure[j]) - log(pressure[j+1]))

            # extend the pressure by 10 layers to 1e6 bars (deep enough for even the coldest cases)
            extended_pressure = np.logspace(np.log10(pressure[-1]+100),6,10)
            pressure = np.append(pressure, extended_pressure)
            for i in np.arange(nlevel, nlevel+10):
                new_temp = np.exp(np.log(temperature[i-1]) - dtdp[-1] * (np.log(pressure[i-1]) - np.log(pressure[i])))
                temperature = np.append(temperature, new_temp)
            nlevel = len(temperature)

            # create new df to have the right shape to be used
            self.inputs['atmosphere']['profile'] = pd.DataFrame({'pressure': pressure, 'temperature': temperature})#, 'kz': kz})
            df_atmo_og = self.inputs['atmosphere']['profile']

            # redo the chemistry to make sure new extended layers have to correct abundances
            if chemistry_table is not None:
                self.chemistry_handler(chemistry_table=chemistry_table)
            else:
                self.chemistry_handler()

        #what order will we quench things 
        quench_sequence  = ['PH3','CO-CH4-H2O','CO2','NH3-N2','HCN']

        # start with the molecules in the quench sequence 
        # anything we quench let's take away/add to H2 
        H2 = df_atmo_og['H2'].values
        for iquench in quench_sequence:
            #only proceed a quench level was actually defined
            if iquench in quench_levels.keys():
                #this defines the exactl quench layer 
                quench_level = quench_levels[iquench]
                
                #now individually loop through the sequence if there are multiple molecules included 
                for imol in iquench.split('-'):
                    
                    #if the molecule is in the set
                    if imol in df_atmo_og.keys():
                        #get the abundance at the quench point
                        quench_abundance = df_atmo_og.loc[quench_level,imol]
                        #Everything above the quench point gets set to the quench abundance 
                        old = df_atmo_og.loc[:,imol].values 
                        df_atmo_og.loc[0:quench_level+1,imol] = quench_abundance
                        new = df_atmo_og.loc[:,imol].values 
                        diff = old - new 
                        #adjust H2 accordingly 
                        H2 = H2 + diff 

        # include new option for CO2 in equilibrium with CO, H2O, H2 from equation 43 in Zahnle and Marley (2014)
        if ((kinetic_CO2 == True) and ('CO2' in quench_levels.keys())):
            #ADD LINK TO NICK W. AAS NOTE HERE 
            K = 18.3*np.exp(-2376/self.inputs['atmosphere']['profile']['temperature'] - (932/self.inputs['atmosphere']['profile']['temperature'])**2)
            fCO2 = (self.inputs['atmosphere']['profile']['CO']*self.inputs['atmosphere']['profile']['H2O'])/(K*self.inputs['atmosphere']['profile']['H2'])            
            # apply the new quench starting from original CO2 quench point
            fCO2[:quench_levels['CO2']] = fCO2[quench_levels['CO2']]
            #set new value and adjust H2 again 
            old = df_atmo_og.loc[:,'CO2'].values
            df_atmo_og.loc[:,'CO2'] = fCO2[:]
            new = df_atmo_og.loc[:,'CO2'].values 
            diff = old - new 
            #adjust H2 accordingly 
            H2 = H2 + diff 
        
        #reset H2 accordingly
        df_atmo_og.loc[:,'H2'] = H2
        #set new atmosphere 
        if extend_deeper == True: #drop last 10 layers if we extended deeper
            self.inputs['atmosphere']['profile'] = df_atmo_og.iloc[:-10]
            ## this is just adding whatever kz used here back to atmosphere profile but I dont think this has to be done
            #if kz is not None:
            #    self.inputs['atmosphere']['profile']['kz'] = kz
        else:
            self.inputs['atmosphere']['profile'] = df_atmo_og

    #MAKE THIS THE DEFUALT FOR NOW FOR BACK COMAPTIBILITY
    
    def sonora(self, sonora_path, teff, chem=None, grid=None, log_mh=0.0, cto_relative=1.0,
               logkzz=None, fsed=None, add_clouds=True, verbose=True):
        """
        Sets the atmosphere (and, for Diamondback, the clouds) from the Sonora grid model 
        nearest to the requested parameters. Gravity is not an input because it is taken from self. 
        Download the grids with ``picaso.data.get_data('sonora_grids', ...)``:

            - Bobcat (Marley et al. 2021): ``'bobcat'``, profile.tar on [Zenodo](https://zenodo.org/records/1309035)
            - Diamondback (Morley et al. 2024): ``'diamondback'`` (.pt profiles + .cld cloud files), [Zenodo](https://zenodo.org/records/12735103)
            - Elf Owl (Mukherjee et al. 2024; v2 CO2 fix from the Wogan et al. research note): ``'elfowl-*'``, [Zenodo](https://zenodo.org/records/15150865)
            - Flame Skimmer (Mang et al. 2026): ``'flameskimmer-*'``, [Zenodo](https://zenodo.org/records/20030439)

        Use ``sonora_grid_options(sonora_path)`` to see which models are on disk. 

        Parameters
        ----------
        sonora_path : str   
            Directory with the unpacked grid files (subdirectories are searched for all grids but Bobcat), 
            or the directory that holds one folder per grid (e.g., $picaso_refdata/sonora_grids, with grid=)
        teff : float 
            Effective temperature (K). Does not have to be exact (nearest neighbor)
        chem : str 
            Chemistry to use. Default None is 'low' for Bobcat and 'model' for the other grids. 
            'model' : the abundances saved in the grid file (not available for Bobcat)
            'low' : the Channon solar-composition grid (only solar M/H and C/O)
            'grid' : Visscher 2121 chemical equilibrium at the M/H and C/O of the selected model
        grid : str 
            'bobcat', 'diamondback', 'elfowl' or 'flameskimmer'. Default None detects it from the files in sonora_path
        log_mh : float 
            log10 metallicity relative to solar (Diamondback, Elf Owl, Flame Skimmer). Default 0
        cto_relative : float 
            C/O relative to solar (0.458) (Diamondback, Elf Owl, Flame Skimmer). Default 1
        logkzz : float 
            log10 Kzz in cgs (Elf Owl, Flame Skimmer). For Flame Skimmer None selects the chemical 
            equilibrium models ('' or 'eq' also work). Elf Owl only has disequilibrium models, so it must be given. 
        fsed : float 
            Diamondback sedimentation efficiency (1, 2, 3, 4 or 8). Default None ('' or 'nc' also work) selects the cloud-free models
        add_clouds : bool 
            Diamondback only: also add the cloud optical properties from the matching .cld file. Default True 
        verbose : bool 
            Print the selected model when it is not an exact match. Default True 
        """
        #blank strings (e.g., from a TOML file) mean "not set"
        chem, grid, logkzz, fsed = [None if (i is None) or (str(i).strip().lower() in ('', 'none')) else i 
                                    for i in (chem, grid, logkzz, fsed)]
        if (logkzz is not None) and str(logkzz).lower() == 'eq': logkzz = None
        if (fsed is not None) and str(fsed).lower() == 'nc': fsed = None
        logkzz = None if logkzz is None else float(logkzz)
        fsed = None if fsed is None else float(fsed)
        if grid is None:
            grid = _detect_sonora_grid(sonora_path)
        grid = grid.lower().replace(' ','').replace('_','')
        if grid not in SONORA_GRIDS:
            raise ValueError(f"grid must be one of {SONORA_GRIDS}, not {grid}")
        #sonora_path can also be the directory that holds one folder per grid (e.g., $picaso_refdata/sonora_grids)
        if os.path.isdir(os.path.join(sonora_path, grid)):
            sonora_path = os.path.join(sonora_path, grid)
        if grid != 'bobcat':
            return self._sonora_modern(sonora_path, grid, teff, chem=chem, log_mh=log_mh,
                    cto_relative=cto_relative, logkzz=logkzz, fsed=fsed, add_clouds=add_clouds, verbose=verbose)
        if chem is None: chem = 'low'
        if chem == 'model':
            raise ValueError("Bobcat profile files only contain the pressure-temperature profile. Use chem='low' or chem='grid'.")
        try: 
            g = self.inputs['planet']['gravity']/100 #m/s2 for sonora
        except AttributeError : 
            raise Exception('Oops! Looks like gravity has not been set. Can you please \
                run the gravity function to set gravity')

        flist = os.listdir(os.path.join(sonora_path))
        #ignore hidden drive files 
        flist = [i for i in flist if '._' != i[0:2]]


        if ('cmp.gz' in str(flist)):

            flist = [i.split('/')[-1] for i in flist if 'gz' in i]
            ts = [i.split('g')[0][1:] for i in flist if 'gz' in i]
            gs = [i.split('g')[1].split('nc')[0] for i in flist]

            pairs = [[ind, float(i),float(j)] for ind, i, j in zip(range(len(ts)), ts, gs)]
            coordinate = [teff, g]

            get_ind = min(pairs, key=lambda c: math.hypot(c[1]- coordinate[0], c[2]-coordinate[1]))[0]

            build_filename = 't'+ts[get_ind]+'g'+gs[get_ind]+'nc_m0.0.cmp.gz'
            if build_filename not in flist: 
                raise Exception(f"The Sonora file you are looking for {build_filename} does not exist in your specified directory {sonora_path}. Please check that it is in there.")
            ptchem = pd.read_csv(os.path.join(sonora_path,build_filename),sep=r'\s+',compression='gzip')
            ptchem = ptchem.rename(columns={'P(BARS)':'pressure',
                                            'TEMP':'temperature',
                                            'HE':'He'})
            self.nlevel = ptchem.shape[0]

            self.inputs['atmosphere']['profile'] = ptchem.loc[:,['pressure','temperature']]
        elif ('.dat' in str(flist)):
            flist = [i.split('/')[-1] for i in flist if 'dat' in i]
            ts = [i.split('g')[0][1:] for i in flist if 'dat' in i]
            gs = [i.split('g')[1].split('nc')[0] for i in flist]
            pairs = [[ind, float(i),float(j)] for ind, i, j in zip(range(len(ts)), ts, gs)]
            coordinate = [teff, g]

            get_ind = min(pairs, key=lambda c: math.hypot(c[1]- coordinate[0], c[2]-coordinate[1]))[0]
            end_file = 'nc'+flist[0].split('nc')[-1]
            build_filename = 't'+ts[get_ind]+'g'+gs[get_ind]+end_file
            pressure_bobcat,temp_bobcat = np.loadtxt(os.path.join(sonora_path,build_filename),usecols=[1,2],unpack=True, skiprows = 1)
            self.add_pt(temp_bobcat, pressure_bobcat)

        else: 
            raise Exception('Oops! Looks like the sonora path you specified does not contain any files that end in .cmp.gz or .dat. Please either: 1) untar the profile.tar file here https://zenodo.org/record/1309035#.Xo5GbZNKjGJ and point to this file path as your input. There should be around 390 files that end in cmp.gz. No need to unzip then individually. OR, 2) Alternatively you can download the structures files from the Bobcat grid located on zenodo https://zenodo.org/record/5063476#.YwPkduzMI-Q')

        if chem == 'low':
            self.channon_grid_low(filename=os.path.join(__refdata__,'chemistry','visscher_abunds_m+0.0_co1.0' ))
        elif chem=='grid':
            #solar C/O and M/H 
            #keeping the absolute c/o value here as 0.458 since this function 
            #reads in bobcat specifically 
            self.chemeq_visscher_2121(cto_absolute=0.458,log_mh=0.0)
        self.inputs.setdefault('references', {})['picaso.sonora.read_bobcat_model'] = True
        self.inputs['atmosphere']['sonora_filename'] = build_filename

    def _sonora_modern(self, sonora_path, grid, teff, chem=None, log_mh=0.0, cto_relative=1.0,
                       logkzz=None, fsed=None, add_clouds=True, verbose=True):
        """Diamondback, Elf Owl and Flame Skimmer branch of `sonora`"""
        try: 
            g = self.inputs['planet']['gravity']/100 #m/s2 for sonora
        except (AttributeError, TypeError, KeyError): 
            raise Exception('Oops! Looks like gravity has not been set. Can you please run the gravity function to set gravity')
        if chem is None: chem = 'model'

        options = sonora_grid_options(sonora_path, grid=grid)
        row = _nearest_sonora_model(options, grid, teff=teff, grav=g, log_mh=log_mh,
                    cto_relative=cto_relative, logkzz=logkzz, fsed=fsed, verbose=verbose)
        filename = row['filename']

        df = read_sonora_model(filename)

        if chem == 'model':
            self.atmosphere(df=df)
        else:
            self.add_pt(df['temperature'].values, df['pressure'].values)
            if chem == 'low':
                self.channon_grid_low(filename=os.path.join(__refdata__,'chemistry','visscher_abunds_m+0.0_co1.0' ))
            elif chem == 'grid':
                self.chemeq_visscher_2121(cto_absolute=0.458*row['cto_relative'], log_mh=row['log_mh'])
            else: 
                raise ValueError(f"chem must be 'model', 'low' or 'grid', not {chem}")

        if (grid == 'diamondback') and add_clouds and (not np.isnan(row['fsed'])):
            cld_file = find_sonora_cloud(filename, sonora_path)
            if cld_file is None:
                raise Exception(f"Could not find the Diamondback cloud file for {os.path.basename(filename)} in {sonora_path}. "
                    "Download cloud_optical_properties.zip with picaso.data.get_data('sonora_grids','diamondback') "
                    "or set add_clouds=False for the cloudy profile without cloud opacity.")
            self.clouds(df=read_diamondback_cld(cld_file))

        self.inputs.setdefault('references', {})[f'picaso.sonora.{SONORA_READERS[grid].__name__}'] = True
        if (grid == 'diamondback') and add_clouds and (not np.isnan(row['fsed'])):
            self.inputs['references']['picaso.sonora.read_diamondback_cld'] = True
        self.inputs['atmosphere']['sonora_filename'] = os.path.basename(filename)
        self.inputs['atmosphere']['sonora_params'] = {k:float(row[k]) for k in options.columns if k != 'filename'}

    @cite('10.3847/PSJ/ae0e1c', feature='Chemical equilibrium (Photochem, on the fly)')
    def chemeq_on_the_fly(self, cto_absolute, log_mh, method='sonora-approx', chemeq_solver_init_args={}):
        """
        Compute chemical equilibrium abundances for the current pressure–temperature
        profile using the `photochem.EquilibriumChemistry` solver and attach the
        resulting gas-phase mixing ratios to ``inputs['atmosphere']['profile']``.

        Parameters
        ----------
        cto_absolute : float
            Absolute carbon-to-oxygen ratio. Converted internally to a
            solar-relative C/O ratio before passing to the equilibrium solver.
        log_mh : float
            Base-10 logarithm of the metallicity relative to solar. This value,
            together with ``cto_absolute``, defines the elemental composition used
            in the equilibrium calculation.
        method : str or None, optional
            Equilibrium chemistry approach to use. Default ``'sonora-approx'`` loads the
            Sonora thermo data shipped with the reference data and caches the
            solver in ``inputs['climate']['chemeq_solver']`` for reuse. Set to
            ``None`` to build an ``EquilibriumChemistry`` instance with custom
            arguments supplied via ``chemeq_solver_init_args``. Any other value
            raises an exception.
        chemeq_solver_init_args : dict, optional
            Keyword arguments forwarded to ``EquilibriumChemistry`` when
            ``method`` is ``None`` (e.g., custom thermodynamic files or solver
            options). Ignored when using the built-in Sonora grid.

        Notes
        -----
        - Requires ``inputs['atmosphere']['profile']`` to already contain
          ``pressure`` (bar) and ``temperature`` (K) columns.
        - The solver instance is cached on ``inputs['climate']['chemeq_solver']``
          and reinitialized only when ``method`` changes.
        - Only gas abundances returned by the solver are currently written back to
          the profile; condensate information is discarded.
        """
        self.inputs.setdefault('references', {})['picaso.justdoit.inputs.chemeq_on_the_fly'] = True

        # Initialize if needed
        # NEB edit -- if climate is not initialized then we do not need to save this initialization
        if 'climate' not in self.inputs['calculation']:
            climate_dict = {}
            save_photoclass=False
        else: 
            climate_dict = self.inputs['climate']
            save_photoclass=True

        initialize = False
        if 'chemeq_solver' not in climate_dict:
            initialize = True
        else:
            if method != climate_dict['chemeq_solver'].method:
                initialize = True
        
        if initialize:
            from .photochem import EquilibriumChemistry
            if method == 'sonora-approx':
                thermofile = os.path.join(__refdata__,'chemistry','thermo_data','thermo-sonora-component.yaml')
                solver = EquilibriumChemistry(thermofile=thermofile, method=method)
            elif method == None:
                solver = EquilibriumChemistry(**chemeq_solver_init_args)
            else:
                raise Exception('`method` can be one of the following: "sonora-approx" or None')
            if save_photoclass: 
                climate_dict['chemeq_solver'] = solver
        else: 
            solver = climate_dict.get('chemeq_solver',None)
            
            if isinstance(solver,type(None)):
                raise Exception('Oops: dev mistake -- NEB made the assumption that chemeq_on_the_fly initialization only happens for climate calculations but this assumptions is wrong and needs to be fixed. ')
        
        # Unpack P, T
        P = self.inputs['atmosphere']['profile']['pressure'].to_numpy()
        T = self.inputs['atmosphere']['profile']['temperature'].to_numpy()

        # Convert to a relative C/O
        cto_relative = cto_absolute/LODDERS2020_C_TO_O

        # Solve for equilibrium
        gases, condensates = solver.equilibrate_atmosphere(P, T, log_mh, cto_relative)
        
        # Update the abundances
        for key in gases:
            self.inputs['atmosphere']['profile'][key] = gases[key]

    @cite('10.3847/1538-4357/ac141d', '10.3847/1538-4357/ae47ff', feature='Chemical equilibrium (Visscher tables)')
    def chemeq_visscher_2121(self, cto_absolute, log_mh, feh_tolerance=0.1, co_tolerance=0.05):#, interp_window = 11, interp_poly=2):
        """
        Author of Data: Channon Visscher

        SONORAPY 2020 CHEMISTRY GRIDS README
        ***BETA VERSION*** Spring 2024
        Channon Visscher


        PYTHON IMPLEMENTATION OF THE SONORA CHEMICAL EQUILIBRIUM ABUNDANCE GRIDS


        Based upon easyCHEM Python package of NASA CEA code, written Elise Lei and Paul Mollière
        See https://easychem.readthedocs.io/en/latest/index.html


        This version prints the "2020" grid, which includes all grid points calculated in prior grids
        2020 data points:
        * 20 pressures, from 1e-06 to to 3e03 bar 
        * 101 temperatures, from 75 K to 6000 K


        ****************************************************************************************
        GRID NOTES
        * the full equilibrium calculation includes numerous additional species; the species
        reported here are a selected output of abundances requested for opacity calculations
        * unless calculated, gas abundances at low temperatures set to 1e-50
        * graphite condensation is included in the calculations; 
        the graphite stability field is also indicated in the contour plots
        * consideration of ion chemistry over all temperatures included
        * PH3 is adopted as the stable low-T P-bearing gas (i.e., JANAF P4O6 data); this can 
        be switched by replacing 'P4O6(JANAF)' with 'P4O6(Gurvich)' in the species list
        * This version may be considered a "minimum working example" to test for consistency
        with previous NASA CEA calculations used in SONORA equilibrium chemistry grids
        
        ****************************************************************************************
        METALLICITY VARIATIONS AND THE CARBON-TO-OXYGEN RATIO


        The C/O ratio is calculated as follows:
        1) all abundances are read-in from abundance database
        2) all elements heavier than helium multiplied by metallicity factor (10^feh)
        where feh is the metallicity in dex (i.e. feh = 1.0 is 10x solar
        3) the C/O factor is defined relative to solar (i.e. co_factor = 1 is bulk solar ratio)
        4) the new C/O ratio adjusted by keeping C + O = constant and adjusting the carbon-to-oxygen
        ratio by the co_factor


        This approach keeps the heavy-element-to-hydrogen ratio (Z/X) constant for a given [Fe/H]


        FE/H: -1.0 -0.7 -0.5 -0.3  0.0  0.5  1.0  1.3  1.7  2.0
        C/O x:
        0.25    X    0    0    0    X    0    X    0    0    0     
        0.5     X    0    0    0    X    0    X    0    0    0     
        1.0     X    0    0    0    S    0    X    0    0    0     
        1.5     X    0    0    0    X    0    X    0    0    0     
        2.0     X    0    0    0    X    0    X    0    0    0     
        2.5     X    0    0    0    X    0    X    0    0    0 




        SOLAR METALLICITY DENOTED BY 'S' ABOVE


        METALLICITY AND C/O RATIO INDICATED BY FILENAME


        output_fehxxx_coyyy.txt


        where
        xxx = feh value in dex (e.g., 0.0 for solar)
        yyy = if "x", co_factor value (e.g., 1.0 for 1x solar C/O)
        yyy = bulk c/o ratio (e.g. 0.549 for solar) - python grids

        Parameters
        ----------
        cto_absolute : float
            carbon to oxygen ratio absolute units.
            Will find the nearest grid value (grid spans 0.14 to 1.10)
            Solar = 0.55
        log_mh : float
            metallicity (relative to solar)
            Will find the nearest grid value (grid spans -2.0 to 2.0)
            Solar = 0
        feh_tolerance : float
            (Optional) How far (in dex) log_mh is allowed to fall outside the edges of the grid
            before an exception is raised. Default = 0.1
        co_tolerance : float
            (Optional) How far cto_absolute is allowed to fall outside the edges of the grid
            before an exception is raised. Default = 0.05
        """
        self.inputs.setdefault('references', {})['picaso.justdoit.inputs.chemeq_visscher_2121'] = True
        target_feh=log_mh
        target_co=cto_absolute
        directory = os.path.join(__refdata__,'chemistry','visscher_grid_2121') 

        if not os.path.isdir(directory):
            raise FileNotFoundError(f"Directory not found: {directory}")

        # Regex to capture feh and co values from the filename.
        # This pattern robustly matches various float representations like:
        # -0.3, 0.55, .5, -.5, 5, -5, 5., -5., +0.7
        # Breakdown of float_pattern:
        #   [-+]?       : Optional sign (+ or -).
        #   (?:         : Start of a non-capturing group for OR logic.
        #     \d+\.?\d* : Matches numbers like "5", "5.", "5.0" (one or more digits,
        #                 optionally followed by a decimal point and zero or more digits).
        #     |         : OR
        #     \.\d+     : Matches numbers like ".5" (a decimal point followed by one or more digits).
        #   )           : End of the non-capturing group.
        float_pattern_segment = r"[-+]?(?:\d+\.?\d*|\.\d+)"
        # Construct the full filename pattern
        # Need to escape the '.' in '.txt' for regex
        filename_pattern_str = f"sonora_2121grid_feh({float_pattern_segment})_co({float_pattern_segment})\\.txt"
        file_pattern_regex = re.compile(filename_pattern_str)

        candidate_files = []

        for filename in os.listdir(directory):
            match = file_pattern_regex.match(filename)
            if match:
                try:
                    feh_val_str, co_val_str = match.groups()
                    file_feh = float(feh_val_str)
                    file_co = float(co_val_str)
                    candidate_files.append({
                        "filename": filename,
                        "feh": file_feh,
                        "co": file_co
                    })
                except ValueError as e:
                    # This might occur if the regex matches a string that float() cannot parse,
                    # though the float_pattern_segment is designed to be compatible with float().
                    raise Exception(f"Warning: Could not convert extracted feh/co from filename '{filename}' to float. "
                        f"Extracted: feh='{feh_val_str}', co='{co_val_str}'. Error: {e}")
                    continue # Skip this file

        if not candidate_files:
            raise Exception(f"No files matching the pattern '{filename_pattern_str}' found in directory '{directory}'.")

        #make sure we are not too far outside the grid before picking a nearest neighbor
        grid_fehs = [i["feh"] for i in candidate_files]
        grid_cos = [i["co"] for i in candidate_files]
        if ((target_feh < min(grid_fehs) - feh_tolerance) or (target_feh > max(grid_fehs) + feh_tolerance)):
            raise Exception(f"log_mh={target_feh} is outside the bounds of the visscher 2121 chemistry grid "
                f"({min(grid_fehs)} to {max(grid_fehs)}, with a tolerance of {feh_tolerance} dex). "
                "Choose a metallicity within the grid or use a different chem_method (e.g. on-the-fly or photochem).")
        if ((target_co < min(grid_cos) - co_tolerance) or (target_co > max(grid_cos) + co_tolerance)):
            raise Exception(f"cto_absolute={target_co} is outside the bounds of the visscher 2121 chemistry grid "
                f"({min(grid_cos)} to {max(grid_cos)}, with a tolerance of {co_tolerance}). "
                "Choose a C/O within the grid or use a different chem_method (e.g. on-the-fly or photochem).")

        closest_file_info = None
        min_distance = float('inf')

        for file_info in candidate_files:
            diff_feh = file_info["feh"] - target_feh
            diff_co = file_info["co"] - target_co

            distance = math.sqrt(diff_feh**2 + diff_co**2)

            if distance < min_distance:
                min_distance = distance
                closest_file_info = file_info
            elif distance == min_distance:
                # Tie-breaking logic:
                # If overall distances are equal, prefer the file whose 'feh' value
                # is closer to the target 'feh'.
                # If 'feh' differences are also equal, prefer the one whose 'co' value
                # is closer to the target 'co'.
                # If still a tie, the one encountered first (dependent on os.listdir order) is kept.
                if closest_file_info: # Ensure closest_file_info is not None
                    current_abs_diff_feh = abs(closest_file_info["feh"] - target_feh)
                    new_abs_diff_feh = abs(diff_feh) # This is abs(file_info["feh"] - target_feh)

                    if new_abs_diff_feh < current_abs_diff_feh:
                        closest_file_info = file_info
                    elif new_abs_diff_feh == current_abs_diff_feh:
                        current_abs_diff_co = abs(closest_file_info["co"] - target_co)
                        new_abs_diff_co = abs(diff_co) # This is abs(file_info["co"] - target_co)
                        if new_abs_diff_co < current_abs_diff_co:
                            closest_file_info = file_info

        if closest_file_info is None:
            # This case should ideally not be reached if candidate_files is populated.
            # It implies an issue if all candidates somehow resulted in non-comparable distances.
            raise Exception("Error: Could not determine the closest chemistry file despite having candidates. This is unexpected.")

        # Prepare pandas read_csv arguments
        full_file_path = os.path.join(directory, closest_file_info["filename"])

        try:
            header = pd.read_csv(full_file_path).keys()[0]
            cols = header.replace('T(K)','temperature').replace('P(bar)','pressure').split()
            a = pd.read_csv(full_file_path,sep=r'\s+',skiprows=1,header=None, names=cols)
            a['pressure']=10**a['pressure']

        except FileNotFoundError:
            # This specific error should be rare here given the file was just listed by os.listdir,
            # but it's good practice to handle it.
            raise Exception(f"Critical Error: The file '{full_file_path}' was listed but could not be found for reading.")
        except pd.errors.EmptyDataError:
            raise Exception(f"Warning: The file '{full_file_path}' is empty.")
        except Exception as e:
            raise Exception(f"Error reading file '{full_file_path}' using pandas")

        self.chem_interp(a)

    @cite('10.3847/1538-4357/ac141d', feature='Chemical equilibrium (Visscher tables)')
    def chemeq_visscher_1060(self, c_o, log_mh):#, interp_window = 11, interp_poly=2):
        """
        Author of Data: Channon Visscher

        Find nearest neighbor from visscher grid
        JUNE 2015
        MODELS BASED ON 1060-POINT MARLEY GRID
        GRAPHITE ACTIVITY ADDED IN TEXT FILES (AFTER OCS)
        "ABUNDANCE" INDICATES CONDENSATION CONDITION (O OR 1)
        CURRENT GRID

        FE/H: 0.0, 0.5, 1.0, 1.5, 1.7, 2.0

        C/O: 0.5X, 1.0X, 1.5X, 2.0X, 2.5X

        The *solar* carbon-to-oxygen ratio is calculated from Lodders (2010):
        
        CARBON = 7.19E6 ATOMS
        OXYGEN = 1.57E7 ATOMS
        
        This gives a "solar" C/O ratio of 0.458
         
        The C/O ratio adjusted by keeping C + O = constant and adjusting the carbon-to-oxygen ratio by a factor relative to the solar value (i.e., a factor of "1" means 1x the solar value, i.e. a C/O ratio of 0.458).
         
        This approach keeps the heavy-element-to-hydrogen ratio (Z/X) constant for a given [Fe/H]
         
        These abundances are then multiplied by the metallicity factor (10**[Fe/H]) along with every other element in the model.
        
        Parameters
        ----------
        co : int 
            carbon to oxygen ratio relative to solar.
            Solar = 1
        log_mh : int 
            metallicity (relative to solar)
            Will find the nearest value to 0.0, 0.5, 1.0, 1.5, 1.7, 2.0
            Solar = 0
        """
        self.inputs.setdefault('references', {})['picaso.justdoit.inputs.chemeq_visscher_1060'] = True
        #allowable cos 
        cos = np.array([0.25,0.5,1.0,1.5,2.0,2.5])
        #allowable fehs
        fehs = np.array([-0.3, 0.0,0.3,0.5,0.7,1.0,1.5,1.7,2.0])

        if log_mh > max(fehs):
            raise Exception('Choose a log metallicity less than 2.0')
        if log_mh < min(fehs):
            raise Exception('Choose a log metallicity greater than -0.3')
        if c_o > max(cos):
            raise Exception('Choose a C/O less than 2.5xSolar')
        if c_o < min(cos):
            raise Exception('Choose a C/O greater than 0.25xSolar')

        grid_co = cos[np.argmin(np.abs(cos-c_o))]
        grid_feh = fehs[np.argmin(np.abs(fehs-log_mh))]
        str_co = str(grid_co).replace('.','')
        str_fe = str(grid_feh).replace('.','').replace('-','m')

        filename = os.path.join(__refdata__,'chemistry','visscher_grid_1060',
            f'2015_06_1060grid_feh_{str_fe}_co_{str_co}.txt').replace('_m0','m0')

        header = pd.read_csv(filename).keys()[0]
        cols = header.replace('T (K)','temperature').replace('P (bar)','pressure').split()
        a = pd.read_csv(filename,sep=r'\s+',skiprows=1,header=None, names=cols)
        a['pressure']=10**a['pressure']


        self.chem_interp(a)

    def chemeq_visscher(self, c_o, log_mh):
        msg='chemeq_visscher() function now points an older version of the visscher table (1060 vs. 2121). The newer version was published in PICASO4 (Mang et al. 2026). In 2121, C/O is now specified as an absolute quantity, rather than a relative to solar quantity. Because of this big change we will use PICASO 4 to warn users but continue pointing this function to the 1060 version. In PICASO 5 we will fully move the chemeq_visscher function (and future versions there of) to utilize absolute C/O quantities. We recommend switching to using chemeq_visscher_2121() as you will see throughout our tutorials. In the future we will point chemeq_visscher simply to chemeq_visscher_2121 and input variable c_o will become c_o_absolute'
        warnings.warn(msg)
        self.chemeq_visscher_1060(c_o, log_mh)

    def channon_grid_low(self, filename = None):
        """
        Interpolate from visscher grid
        """
        if isinstance(filename, type(None)):filename= os.path.join(__refdata__,'chemistry','visscher_abunds_m+0.0_co1.0')
        a = pd.read_csv(filename)
        a = a.iloc[:,1:]
        self.chem_interp(a)

    def chem_interp(self, chem_grid):
        """
        Interpolates chemistry based on dataframe input of either 1460 or 1060 grid
        This particular function needs to have all molecules as columns as well as 
        pressure and temperature. Only gas-phase species (see atmsetup.is_gas_species) are
        interpolated, renormalized to sum to 1 and written to the atmosphere profile; any other
        column (e.g. a row index, kz, or condensates like C-gr) is ignored.
        """
        #from user input
        plevel = self.inputs['atmosphere']['profile']['pressure'].values
        tlevel =self.inputs['atmosphere']['profile']['temperature'].values
        t_inv = 1/tlevel
        p_log = np.log10(plevel)

        nc_p = chem_grid.groupby('temperature').size().values
        pressures = chem_grid['pressure'].unique()
        temps = chem_grid['temperature'].unique()
        #only gas mixing ratios are interpolated, renormalized and written to the profile
        not_gas = [i for i in chem_grid.columns if i not in ['pressure','temperature'] and not is_gas_species(i)]
        #the preweighted tables store a row index and the visscher grids list condensates (C-gr, graphite)
        unexpected = [i for i in not_gas if not (i in ['index', 'graphite'] or str(i).endswith('-gr'))]
        if unexpected:
            warnings.warn(f"chem_interp ignored columns that are not gas mixing ratios: {unexpected}")
        log_abunds = np.log10(chem_grid.drop(['pressure','temperature']+not_gas,axis=1))
        species = log_abunds.keys()

        #make sure to interp on log and inv array
        p_log_grid = np.unique(pressures)
        p_log_grid =np.log10(p_log_grid[p_log_grid>0])
        t_inv_grid = 1/np.array(temps)

        #Now for the temp point on either side of our atmo grid
        #first the lower interp temp
        t_low_ind = []
        for i in t_inv:
            find = np.where(t_inv_grid>i)[0]
            if len(find)==0:
                #IF T GOES BELOW THE GRID
                t_low_ind +=[0]
            else:    
                t_low_ind += [find[-1]]
        t_low_ind = np.array(t_low_ind)
        #IF T goes above the grid
        t_low_ind[t_low_ind==(len(t_inv_grid)-1)]=len(t_inv_grid)-2
        #get upper interp temp
        t_hi_ind = t_low_ind + 1 

        #now get associated temps
        t_inv_low =  np.array([t_inv_grid[i] for i in t_low_ind])
        t_inv_hi = np.array([t_inv_grid[i] for i in t_hi_ind])


        #We want the pressure points on either side of our atmo grid point
        #first the lower interp pressure
        p_low_ind = [] 
        for i in p_log:
            find = np.where(p_log_grid<=i)[0]
            if len(find)==0:
                #If P GOES BELOW THE GRID
                p_low_ind += [0]
            else: 
                p_low_ind += [find[-1]]
        p_low_ind = np.array(p_low_ind)

        #IF pressure GOES ABOVE THE GRID
        p_log_low = []
        for i in range(len(p_low_ind)): 
            ilo = p_low_ind[i]
            it = t_hi_ind[i]
            max_avail_p = np.min([ilo, nc_p[it]-3])#3 b/c using len instead of where as was done with t above
            p_low_ind[i] = max_avail_p
            p_log_low += [p_log_grid[max_avail_p]]
            
        p_log_low = np.array(p_log_low)

        #get higher pressure vals
        p_hi_ind = p_low_ind + 1 

        #now get associated pressures 
        #p_log_low =  np.array([p_log_grid[i] for i in p_low_ind])
        p_log_hi = np.array([p_log_grid[i] for i in p_hi_ind])

        #translate to full 1060/1460 account for potentially disparate number of pressures per grid point
        t_low_1060 = np.array([sum(nc_p[0:i]) for i in t_low_ind])
        t_hi_1060 = np.array([sum(nc_p[0:i]) for i in t_hi_ind])

        i_t_low_p_low =  t_low_1060 + p_low_ind #(opa.max_pc*t_low_ind)
        i_t_hi_p_low =  t_hi_1060 + p_low_ind #(opa.max_pc*t_hi_ind)
        i_t_low_p_hi = t_low_1060 + p_hi_ind
        i_t_hi_p_hi = t_hi_1060 + p_hi_ind

        t_interp = ((t_inv - t_inv_low) / (t_inv_hi - t_inv_low))[:,np.newaxis]
        p_interp = ((p_log - p_log_low) / (p_log_hi - p_log_low))[:,np.newaxis]

        log_abunds = log_abunds.values

        abunds = 10**(((1-t_interp)* (1-p_interp) * log_abunds[i_t_low_p_low,:]) +
                     ((t_interp)  * (1-p_interp) * log_abunds[i_t_hi_p_low,:]) + 
                     ((t_interp)  * (p_interp)   * log_abunds[i_t_hi_p_hi,:]) + 
                     ((1-t_interp)* (p_interp)   * log_abunds[i_t_low_p_hi,:]) )

        #the grids only list a subset of the species (and condensates) in the equilibrium
        #calculation, so renormalize the gas mixing ratios to sum to 1 in every level (issue #339)
        abunds = abunds / abunds.sum(axis=1, keepdims=True)

        self.inputs['atmosphere']['profile'][species] = pd.DataFrame(abunds)

    def add_pt(self, T=None, P=None,P_config=None):
        """
        Adds temperature pressure profile to atmosphere, keeps kzz if it exists, wipes everything else out. 
        Parameters
        ----------
        T : array
            Temperature Array in Kelbin
        P : array 
            Pressure Array in bars 
        
            
        Returns
        -------
        DataFrame 
            in PICASO format
            also sets the nlevels and nlayers
            temperature : numpy.array 
                Temperature grid in Kelvin
            pressure : numpy.array
                Pressure grid in bars 
                
        """
        
        empty_dict = {}
        #if a temperature is supllied, add it 
        if not isinstance(T,type(None)):
            empty_dict['temperature']=T
            self.nlevel=len(T) 
        #if a pressure is supplied, add it 
        if not isinstance(P,type(None)):
            empty_dict['pressure']=P
            self.nlevel=len(P) 
        #if a pressure config dictionary is supplied, create the grid then addd it
        if not isinstance(P_config,type(None)):
            P = self.pressure_grid(P_config)
            empty_dict['pressure']=P
            self.nlevel=len(P) 

        df = pd.DataFrame(empty_dict).sort_values('pressure').reset_index(drop=True)
        #neb trying to comment thsi as kz is tracked elsewhere now 
        #if isinstance(self.inputs['atmosphere']['profile'], pd.core.frame.DataFrame):
        #    if 'kz' in  self.inputs['atmosphere']['profile'].keys(): 
        #        df['kz'] = self.inputs['atmosphere']['profile']['kz'].values
        self.inputs['atmosphere']['profile']  = df
        
        # Return TP profile
        return #self.inputs['atmosphere']['profile'] 
    
    def pressure_grid(self,P_config): 
        """Computes pressure grid based on user input dictionary 

        Parameters 
        -----------

        P_config : dict 
        P_config = dict(
            reference = {value=1e1,unit='bar'}
            min = {value=1e-7, unit='bar'}
            max = {value=1e3,unit='bar'}
            nlevel = 100
            spacing = 'log' )#spacing can be log or linear
        
        Returns 
        -------
        pressure in bars 
        """
        minp = P_config.get('min', {}).get('value')  #minimum pressure
        minp_unit = P_config.get('min', {}).get('unit')
        maxp = P_config.get('max', {}).get('value')  #max pressure
        maxp_unit = P_config.get('max', {}).get('unit')
        spacing = P_config.get('spacing')
        nlevel = P_config.get('nlevel')
        minp_bar = ((minp * u.Unit(minp_unit)).to(u.bar)).value
        maxp_bar = ((maxp * u.Unit(maxp_unit)).to(u.bar)).value

        if spacing == 'log':
            pressure = np.logspace(np.log10(minp_bar), np.log10(maxp_bar), nlevel)
        else:
            pressure = np.linspace(minp_bar, maxp_bar, nlevel)
        
        return pressure
    
    @cite('10.1051/0004-6361/200913396', feature='P–T profile (Guillot)')
    def guillot_pt(self, Teq, T_int=100, logg1=-1, logKir=-1.5, alpha=0.5,nlevel=61, p_bottom = 1.5, p_top = -6):
        """
        Creates temperature pressure profile given parameterization in Guillot 2010 TP profile
        called in fx()
        Parameters
        ----------
        Teq : float 
            equilibrium temperature 
        T_int : float 
            Internal temperature, if low (100) currently set to 100 for everything  
        kv1 : float 
            see parameterization Guillot 2010 (10.**(logg1+logKir))
        kv2 : float
            see parameterization Guillot 2010 (10.**(logg1+logKir))
        kth : float
            see parameterization Guillot 2010 (10.**logKir)
        alpha : float , optional
            set to 0.5
        nlevel : int, optional
            Number of atmospheric layers
        p_bottom : float, optional 
            Log pressure (bars) of the lower bound pressure 
        p_top : float , optional
            Log pressure (bars) of the TOA 
            
        Returns
        -------
        T : numpy.array 
            Temperature grid 
        P : numpy.array
            Pressure grid
                
        """
        self.inputs.setdefault('references', {})['picaso.justdoit.inputs.guillot_pt'] = True
        kv1, kv2 =10.**(logg1+logKir),10.**(logg1+logKir)
        kth=10.**logKir

        Teff = T_int
        f = 1.0  # solar re-radiation factor
        A = 0.0  # planetary albedo
        g0 = self.inputs['planet']['gravity']/100.0 #cm/s2 to m/s2

        # Compute equilibrium temperature and set up gamma's
        T0 = Teq
        gamma1 = kv1/kth #Eqn. 25
        gamma2 = kv2/kth

        # Initialize arrays
        logtau =np.arange(-10,20,.1)
        tau =10**logtau

        #computing temperature
        T4ir = 0.75*(Teff**(4.))*(tau+(2.0/3.0))
        f1 = 2.0/3.0 + 2.0/(3.0*gamma1)*(1.+(gamma1*tau/2.0-1.0)*np.exp(-gamma1*tau))+2.0*gamma1/3.0*(1.0-tau**2.0/2.0)*special.expn(2.0,gamma1*tau)
        f2 = 2.0/3.0 + 2.0/(3.0*gamma2)*(1.+(gamma2*tau/2.0-1.0)*np.exp(-gamma2*tau))+2.0*gamma2/3.0*(1.0-tau**2.0/2.0)*special.expn(2.0,gamma2*tau)
        T4v1=f*0.75*T0**4.0*(1.0-alpha)*f1
        T4v2=f*0.75*T0**4.0*alpha*f2
        T=(T4ir+T4v1+T4v2)**(0.25)
        P=tau*g0/(kth*0.1)/1.E5
        self.nlevel=nlevel 
        logP = np.linspace(p_top,p_bottom,nlevel)
        newP = 10.0**logP
        T = np.interp(logP,np.log10(P),T)

        self.inputs['atmosphere']['profile']  = pd.DataFrame({'temperature': T, 'pressure':newP})

        # Return TP profile
        return self.inputs['atmosphere']['profile'] 
    
    def TP_line_earth(self,P,Tsfc=294.0, Psfc=1.0, gam_trop=0.18, Ptrop=0.199, 
        gam_strat=-0.045,Pstrat=0.001,nlevel=150):
        """
        Author: Mike R. Line 
        Estimates Earth's pressure-temperature profile. All default 
        values have been tuned to semi reproduce Earth's temperature 
        pressure profile.
        Parameters
        ----------
        P : array 
            Pressure array usually np.logspace(-6,2,nlevel)
        Tsfc : float,optional 
            Surface Temperature (K). Earth is 294 K 
        Psfc : float ,optional
            Surface Pressure (bar). Earth is 1 bar. 
        gam_trop : float ,optional
            Tropospheric dry lapse rate. Earth is ~0.18 
        Ptrop : float ,optional
            Tropospheric pressure. Earth 0.199 bar. 
        gam_strat : float ,optional
            Stratospheric lapse rate. Earth is -0.045
        Pstrat : float ,optional
            Stratospheric pressure (bars). Earth is 0.001 bar. /
        nlevel : int ,optional
            Number of grid levels 
        Returns 
        -------
        array 
            Temperature array (K)Psfc
        """
        #P = np.logspace(np.log10(1e-6), np.log10(100),nlevel)

        if Ptrop <= P.min(): Ptrop=P.min()
        if Pstrat <= P.min(): Pstrat=P.min()

        T=np.zeros(len(P))

        #troposphere T--adibat

        Ttrop=Tsfc*(P/Psfc)**gam_trop  #P0=sfc p, Trop T
            
        #stratosphere
        Tpause=Ttrop[P <= Ptrop ][-1]  #tropopause Temp
        PPtrop=P[P <= Ptrop ][-1]
        Tstrat=Tpause*(P/PPtrop)**gam_strat

        #merging troposphere and stratosphfere
        T[P >= Ptrop]=Ttrop[P >= Ptrop]
        T[P <= Ptrop]=Tstrat[P <= Ptrop]

        #isothermal below surface (making surface a blackbody)
        T[P >= Psfc]=T[P >= Psfc][0]

        #isothermal above "stratopause" pressure, Pstrat
        T[P<=Pstrat]=T[P<=Pstrat][-1]
        T[T<=10]=10
        T[T>=1000]=1000
         
        self.inputs['atmosphere']['profile']  = pd.DataFrame({'temperature': T, 'pressure':P})

        # Return TP profile
        return self.inputs['atmosphere']['profile'] 

    def atmosphere_3d(self, ds, regrid=True, plot=True, iz_plot=0,verbose=True): 
        """
        Checks your xarray input to make sure the necessary elements are included. If 
        requested, it will regrid your output according to what you have specified in 
        phase_angle() routine. If you have not requested a regrid, it will check to make 
        sure that the latitude/longitude grid that you have specified in your xarray
        is the same one that you have set in the phase_angle() routine. 
        
        Parameters
        ----------
        ds : xarray.DataArray
            xarray input grid (see GCM 3D input tutorials)
        regrid : bool
            If True, this will auto regrid your data, based on the input to the 
            phase_angle function you have supllied
            If False, it will skip regridding. However, this assumes that you have already 
            regridded your data to the necessary gangles and tangles. PICASO will double check 
            for you by comparing latitude/longitudes of what is in your xarray to what was computed 
            in the phase_angle function. 
        plot : bool 
            If True, this will auto output a regridded plot 
        iz_plot : int 
            Altitude index to plot if it is requested
        verbose : bool 
            If True, this will plot out messages, letting you know if your input data is being transformed 
        """
        #check 
        if not isinstance(ds, xr.core.dataset.Dataset): 
            raise Exception('PICASO has moved to only accept xarray input. Please see GCM 3D input tutorials to learn how to reformat your input. ')

        #check for temperature and pressure
        if 'temperature' not in ds: raise Exception('Must include temperature as data component')
        
        #check for pressure and change units if needed
        if 'pressure' not in ds.coords: 
            raise Exception("Must include pressure in coords and units")
        else: 
            self.nlevel = len(ds.coords['pressure'].values)
            #CONVERT PRESSURE UNIT
            unit_old = ds.coords['pressure'].attrs['units'] 
            unit_reqd = 'bar'
            if unit_old != unit_reqd: 
                if verbose: print(f'verbose=True; Converting pressure grid from {unit_old} to required unit of {unit_reqd}.')
                ds.coords['pressure'] = (
                    ds.coords['pressure'].values*u.Unit(
                        unit_old)).to('bar').value

        
        #check for latitude and longitude 
        if (('lat' not in ds.coords) or ('lon' not in ds.coords)): 
            raise Exception("""Must include "lat" and "lon" as coordinates. 
                  Please see GCM 3D input tutorials to learn how to reformat your input.""")
        else :
            lat = ds.coords['lat'].values
            len_lat = len(lat)
            lon = ds.coords['lon'].values
            len_lon = len(lon)
            nt = self.inputs['disco']['num_tangle']
            ng = self.inputs['disco']['num_gangle']
            phase = self.inputs['phase_angle']


        if regrid: 
            #cannot regrid from a course grid to a high one
            assert nt <= len(lat), f'Cannot regrid from a course grid. num_tangle={nt} and input grid has len(lat)={len_lat}'
            assert ng <= len(lon), f'Cannot regrid from a course grid. num_gangle={nt} and input grid has len(lon)={len_lon}'
            if self.inputs['disco'].get('transit', False):
                #call regridder to get to zenith slice, azimuthal sector grid
                if verbose: print(f'verbose=True;regrid=True; Regridding 3D output to transit geometry with nzenith={ng}, nsector={nt}.')
                ds = regrid_transit(ds, self.inputs['disco'])
            else:
                #call regridder to get to gauss angle chevychev angle grid
                if verbose: print(f'verbose=True;regrid=True; Regridding 3D output to ngangle={ng}, ntangle={nt}, with phase={phase}.')
                ds = regrid_xarray(ds, num_gangle=ng, num_tangle=nt, phase_angle=phase)
        else: 
            #check lat and lons match up
            assert np.array_equal(self.inputs['disco']['latitude']*180/np.pi,
                lat), f"""Latitudes from the GCM do not match the PICASO grid even 
                          though the number of grid points are the same. 
                          Most likely this could be that the input phase of {phase}, is 
                          different from what the regridder used prior to this function. 
                          A simple fix is to provide this function with the native 
                          GCM xarray, turn regrid=True and it will ensure the grids are 
                          the same."""
            assert np.array_equal(self.inputs['disco']['longitude']*180/np.pi,
                lon), f"""Longitude from the GCM do not match the PICASO grid even 
                          though the number of grid points are the same. 
                          Most likely this could be that the input phase of {phase}, is 
                          different from what the regridder used prior to this function. 
                          A simple fix is to provide this function with the native  
                          GCM xarray, turn regrid=True and it will ensure the grids are 
                          the same."""
        
        #if there is only one data field through a warning to the user 
        #that they need to add in chemistry before running specturm
        if len(ds.keys()) ==1: 
            if verbose: print('verbose=True;Only one data variable included. Make sure to add in chemical abundances before trying to run spectra.')

        if plot: 
            if ((ng>1) & (nt>1)):
                ds['temperature'].isel(pressure=iz_plot).plot(x='lon', y ='lat')
            elif ((ng==1) & (nt>1)):
                ds['temperature'].isel(pressure=iz_plot).plot(y ='lat')
            elif ((ng>1) & (nt==1)):
                ds['temperature'].isel(pressure=iz_plot).plot(x ='lon')

        self.inputs['atmosphere']['profile'] = ds.sortby('pressure') 

    def premix_3d(self, opa, n_cpu=1): 
        """
        You must have already ran atmosphere_3d or pre-defined an xarray gcm 
        before running this function. 

        This function will post-process sonora chemical equillibrium 
        chemistry onto your 3D grid. 

        CURRENT options 
        log m/h: 0.0, 0.5, 1.0, 1.5, 1.7, 2.0
        C/O: 0.5X, 1.0X, 1.5X, 2.0X, 2.5X

        Parameters
        ----------
        c_o : float,optional
            default = 1 (solar), options= 0.5X, 1.0X, 1.5X, 2.0X, 2.5X
        log_mh : float, optional
            default = 0 (solar), options = 0.0, 0.5, 1.0, 1.5, 1.7, 2.0
        n_cpu : int 
            Number of cpu to use for parallelization of chemistry
        """
        not_molecules = ['temperature','pressure','kz']
        pt_3d_ds = self.inputs['atmosphere']['profile'].sortby('pressure') 
        lon = pt_3d_ds.coords['lon'].values
        lat = pt_3d_ds.coords['lat'].values
        nt = len(lat)
        ng = len(lon)

        pres = pt_3d_ds.coords['pressure'].values
        self.nlevel = len(pres)
        def run_chem(ilon,ilat):
            warnings.filterwarnings("ignore")
            df = pt_3d_ds.isel(lon=ilon,lat=ilat).to_pandas(
                    ).reset_index(
                    ).drop(['lat','lon'],axis=1
                    )#.sort_values('pressure')
            #convert to 1d format
            self.inputs['atmosphere']['profile']=df
            #run chemistry, which adds chem to inputs['atmosphere']['profile']
            self.chem_interp(opa.full_abunds)
            df_w_chem = self.inputs['atmosphere']['profile']            
            return df_w_chem

        results = Parallel(n_jobs=n_cpu)(delayed(run_chem)(ilon,ilat) for ilon in range(ng) for ilat in range(nt))
        
        all_out = {imol:np.zeros((ng,nt,self.nlevel)) for imol in results[0].keys() if imol not in not_molecules}

        i = -1
        for ilon in range(ng):
            for ilat in range(nt):
                i+=1
                for imol in all_out.keys():
                    if imol not in not_molecules:
                        all_out[imol][ilon, ilat,:] = results[i][imol].values

        data_vars = {imol:(["lon", "lat","pressure"], all_out[imol],{'units': 'v/v'}) for imol in results[0].keys() if imol not in not_molecules}
        # put data into a dataset
        ds_chem = xr.Dataset(
            data_vars=data_vars,
            coords=dict(
                lon=(["lon"], lon,{'units': 'degrees'}),#required
                lat=(["lat"], lat,{'units': 'degrees'}),#required
                pressure=(["pressure"], pres,{'units': 'bar'})#required*
            ),
            attrs=dict(description="coords with vectors"),
        )

        #update since .update now returns None in xarray
        pt_3d_ds.update(ds_chem)

        #append input
        self.inputs['atmosphere']['profile'] = pt_3d_ds

    def chemeq_3d(self,c_o=None,log_mh=0.0,cto_absolute=0.55, n_cpu=1): 
        """
        You must have already ran atmosphere_3d or pre-defined an xarray gcm 
        before running this function. 

        This function will post-process sonora chemical equillibrium 
        chemistry onto your 3D grid. 

        Parameters
        ----------
        c_o : float,optional
            default = 1 (solar), options= 0.5X, 1.0X, 1.5X, 2.0X, 2.5X
        log_mh : float, optional
            default = 0 (solar), options = 0.0, 0.5, 1.0, 1.5, 1.7, 2.0
        n_cpu : int 
            Number of cpu to use for parallelization of chemistry
        """
        if isinstance(c_o, (float,int)):
            cto_absolute = c_o*0.55
            warnings.warn('I see you have entered keyword c_o. This value used to be assocated with a relative, not absolute c/o ratio. We have now switched to using cto_absolute, where solar=0.55. In picaso 4 we will still allow the old input c_o but in a future PICASO 5 we will discontinue that option and cto input will be defaulted to absolute values.')
            
        not_molecules = ['temperature','pressure','kz']
        pt_3d_ds = self.inputs['atmosphere']['profile'].sortby('pressure') 
        lon = pt_3d_ds.coords['lon'].values
        lat = pt_3d_ds.coords['lat'].values
        nt = len(lat)
        ng = len(lon)

        pres = pt_3d_ds.coords['pressure'].values
        self.nlevel = len(pres)
        def run_chem(ilon,ilat):
            warnings.filterwarnings("ignore")
            df = pt_3d_ds.isel(lon=ilon,lat=ilat).to_pandas(
                    ).reset_index(
                    ).drop(['lat','lon'],axis=1
                    )#.sort_values('pressure')
            #convert to 1d format
            self.inputs['atmosphere']['profile']=df
            #run chemistry, which adds chem to inputs['atmosphere']['profile']
            self.chemeq_visscher_2121(cto_absolute,log_mh=log_mh)
            df_w_chem = self.inputs['atmosphere']['profile']            
            return df_w_chem

        results = Parallel(n_jobs=n_cpu)(delayed(run_chem)(ilon,ilat) for ilon in range(ng) for ilat in range(nt))
        
        all_out = {imol:np.zeros((ng,nt,self.nlevel)) for imol in results[0].keys() if imol not in not_molecules}

        i = -1
        for ilon in range(ng):
            for ilat in range(nt):
                i+=1
                for imol in all_out.keys():
                    if imol not in not_molecules:
                        all_out[imol][ilon, ilat,:] = results[i][imol].values


        data_vars = {imol:(["lon", "lat","pressure"], all_out[imol],{'units': 'v/v'}) for imol in results[0].keys() if imol not in not_molecules}
        
        # put data into a dataset
        ds_chem = xr.Dataset(
            data_vars=data_vars,
            coords=dict(
                lon=(["lon"], lon,{'units': 'degrees'}),#required
                lat=(["lat"], lat,{'units': 'degrees'}),#required
                pressure=(["pressure"], pres,{'units': 'bar'})#required*
            ),
            attrs=dict(description="coords with vectors"),
        )

        #update with ds_chem values
        #note new xarray now updates in place 
        pt_3d_ds.update(ds_chem)

        #append input
        self.inputs['atmosphere']['profile'] = pt_3d_ds

    def atmosphere_4d(self, ds=None, shift=None, plot=True, iz_plot=0,verbose=True, 
        zero_point='night_transit'): 
        """
        Regrids xarray 
        
        Parameters
        ----------
        ds : xarray.DataArray
            xarray input grid (see GCM 3D input tutorials)
            Only optional if you have already defined your dataframe to 
            self.inputs['atmosphere']['profile'] 
        shift : array 
            Degrees, for each orbital `phase`, `picaso` will rotate the longitude grid `phase_i`+`shift_i`. 
            For example, for tidally locked planets, `shift`=0 at all phase angles. 
            Therefore, `shift` must be input as an array of length `n_phase`, set by phase_angle() routine. 
            Use plot=True to understand how your grid is being shifted.
        plot : bool 
            If True, this will auto output a regridded plot
        iz_plot : bool 
            pressure index to plot  
        verbose : bool 
            If True, this will plot out messages, letting you know if your input data is being transformed
        zero_point : str 
            Is your zero point "night_transit", or "secondary_eclipse"
            Default, "night_transit". Reflected light always uses "secondary_eclipse", because
            its phase 0 is full phase; asking for "night_transit" there gives a warning.
        """ 
        if isinstance(ds, type(None)):
            ds = self.inputs['atmosphere']['profile']
            if isinstance(ds, type(None)):
                raise Exception("Need to submit an xarray.DataArray because there is no input attached to self.inputs['atmosphere']['profile']")
        else: 
            #do a deep copy so that users runs dont get over written 
            ds = copy.deepcopy(ds)

        phases = self.inputs['phase_angle']

        #define shift based on user specified shift, and user specified zero point
        if isinstance(shift, type(None)):
            shift = np.zeros(len(phases))
        
        if zero_point == 'night_transit':
            if 'reflected' in self.inputs['disco']['calculation']:
                #reflected light phase angles are star-planet-observer angles, so phase 0 is always
                #full phase (the dayside), and the longitudes cannot be rotated to put transit at 0
                warnings.warn("zero_point='night_transit' does not apply to reflected light, where phase 0 "
                    "is always full phase (secondary eclipse). Using zero_point='secondary_eclipse' "
                    "instead; pass it explicitly to silence this warning. To plot phases from transit, "
                    "use justplotit.phase_curve(..., reorder_output=True).", UserWarning)
            else:
                shift = shift + 180
        elif zero_point == 'secondary_eclipse':
            shift=shift
        else: 
            raise Exception("Do not recognize input zero point. Please specify: night_transit or secondary_eclipse")

        self.inputs['shift'] = shift

        #make sure order is correct 
        if [i for i in ds.dims] != ["lon", "lat","pressure"]:
            ds = ds.transpose("lon", "lat","pressure")

        if not isinstance(ds, xr.core.dataset.Dataset): 
            raise Exception('PICASO has moved to only accept xarray input. Please see GCM 3D input tutorials to learn how to reformat your input. ')

        #check for temperature and pressure
        if 'temperature' not in ds: raise Exception('Must include temperature as data component')
        
        #check for pressure and change units if needed
        if 'pressure' not in ds.coords: 
            raise Exception("Must include pressure in coords and units")
        else: 
            self.nlevel = len(ds.coords['pressure'].values)
            #CONVERT PRESSURE UNIT
            unit_old = ds.coords['pressure'].attrs['units'] 
            unit_reqd = 'bar'
            if unit_old != unit_reqd: 
                if verbose: print(f'verbose=True; Converting pressure grid from {unit_old} to required unit of {unit_reqd}.')
                ds.coords['pressure'] = (
                    ds.coords['pressure'].values*u.Unit(
                        unit_old)).to('bar').value

        
        #check for latitude and longitude 
        if (('lat' not in ds.coords) or ('lon' not in ds.coords)): 
            raise Exception("""Must include "lat" and "lon" as coordinates. 
                  Please see GCM 3D input tutorials to learn how to reformat your input.""")
        else :
            og_lat = ds.coords['lat'].values #degrees
            og_lon = ds.coords['lon'].values #degrees
            pres = ds.coords['pressure'].values #bars  #adding this so I can add it explicitly to ds_New below
            
        #store so we can rotate
        data_vars_og = {i:ds[i].values for i in ds.keys()}
        #run through phases and regrid each one
        new_lat_totals = []
        new_lon_totals = []
        #new_lat_totals_og = []
        new_lon_totals_og = []
        shifted_grids = {}

        # Add if calculation = reflected here:
        for i,iphase in enumerate(phases): 
            new_lat = self.inputs['disco'][iphase]['latitude']*180/np.pi#to degrees
            new_lon_og = self.inputs['disco'][iphase]['longitude']*180/np.pi#to degrees


            #Reflected case needs a step to ensure that the reflected crescent is at the correct point wrt the substellar point
            #This statement only works for 10x10 cases! I am working on expanding this to all grids soon if possible
            micro_shift = (abs(abs(new_lon_og[-1]) - abs(new_lon_og[-2])) - abs(abs(new_lon_og[0]) - abs(new_lon_og[1]))) / 2   #accounts for the difference in sizes between latxlon bins at phases!=0.
            ng = self.inputs['disco'][iphase]['num_gangle'] # phase curve shift dependent on ngangles. Ng is used below to determine correct shift paramters
            if ng == 6:
                if 68<new_lon_og[-1]< 69 and -69<new_lon_og[0]<-68 or 68<new_lon_og[0]<69 and -69<new_lon_og[-1]<-68:  # at full phase, no need for transfer. 
                    new_lon = new_lon_og
                    shift_back = 0
                elif new_lon_og[-1] > 69 and new_lon_og[0] < 0 : #for first quarter of phases 
                    new_lon_transfer = abs(new_lon_og[-1]) - abs(new_lon_og[0]) # take the difference between the first lon and the last lon at each phase
                    new_lon = new_lon_og - new_lon_transfer - micro_shift # The 'transfer' will then shift each phase to the opposite side of the dayside hemisphere. This is crucial for weighting ng and nt correctly for spectrum.
                    #add total shift statement
                    shift_back = -new_lon_transfer - micro_shift
                elif new_lon_og[-1] > 69 and new_lon_og[0] > 0:  # Second quarter of phases
                    new_lon_transfer = new_lon_og[-1] + new_lon_og[0]
                    new_lon = new_lon_og - new_lon_transfer - micro_shift
                    #print("new_lon 2nd Q", new_lon)
                    shift_back = -new_lon_transfer - micro_shift
                elif new_lon_og[-1] < -69 and new_lon_og[0] < 0: # third quarter of phases
                    new_lon_transfer = new_lon_og[-1] + new_lon_og[0]
                    new_lon = new_lon_og - new_lon_transfer + micro_shift #new_lon_transfer here is negative, so we are adding
                    shift_back = -new_lon_transfer + micro_shift
                elif new_lon_og[-1] < -69 and new_lon_og[0] > 0: #last quarter of phases 
                    new_lon_transfer = abs(new_lon_og[-1]) - abs(new_lon_og[0]) # take the difference between the first lon and the last lon at each phase
                    new_lon = new_lon_og + new_lon_transfer + micro_shift# The 'transfer' will then shift each phase to the opposite side of the dayside hemisphere. This is crucial for weighting ng and nt correctly for spectrum.
                    #add total shift statement
                    shift_back = new_lon_transfer + micro_shift
            if ng >= 10:
                if 76<new_lon_og[-1]< 77 and -77<new_lon_og[0]<-76 or 76<new_lon_og[0]<77 and -77<new_lon_og[-1]<-76:  # at full phase, no need for transfer. 
                    new_lon = new_lon_og
                    shift_back = 0
                elif new_lon_og[-1] > 77 and new_lon_og[0] < 0 : #for first quarter of phases 
                    new_lon_transfer = abs(new_lon_og[-1]) - abs(new_lon_og[0]) # take the difference between the first lon and the last lon at each phase
                    new_lon = new_lon_og - new_lon_transfer - micro_shift # The 'transfer' will then shift each phase to the opposite side of the dayside hemisphere. This is crucial for weighting ng and nt correctly for spectrum.
                    #add total shift statement
                    shift_back = -new_lon_transfer - micro_shift
                elif new_lon_og[-1] > 77 and new_lon_og[0] > 0:  # Second quarter of phases
                    new_lon_transfer = new_lon_og[-1] + new_lon_og[0]
                    new_lon = new_lon_og - new_lon_transfer - micro_shift
                    #print("new_lon 2nd Q", new_lon)
                    shift_back = -new_lon_transfer - micro_shift
                elif new_lon_og[-1] < -77 and new_lon_og[0] < 0: # third quarter of phases
                    new_lon_transfer = new_lon_og[-1] + new_lon_og[0]
                    new_lon = new_lon_og - new_lon_transfer + micro_shift #new_lon_transfer here is negative, so we are adding
                    shift_back = -new_lon_transfer + micro_shift
                elif new_lon_og[-1] < -77 and new_lon_og[0] > 0: #last quarter of phases 
                    new_lon_transfer = abs(new_lon_og[-1]) - abs(new_lon_og[0]) # take the difference between the first lon and the last lon at each phase
                    new_lon = new_lon_og + new_lon_transfer + micro_shift# The 'transfer' will then shift each phase to the opposite side of the dayside hemisphere. This is crucial for weighting ng and nt correctly for spectrum.
                    #add total shift statement
                    shift_back = new_lon_transfer + micro_shift
            
            #append new lons and lats, used to create array below this for loop
            new_lat_totals.append(new_lat)
            new_lon_totals.append(new_lon)
            new_lon_totals_og.append(new_lon_og)
            self.inputs['disco'][iphase]['longitude'] = new_lon * np.pi/180   # changing lon around requires us to re-define self.inputs as well (needed for disco geom and also for clouds_4d)
            total_shift = (iphase*180/np.pi + (shift[i] + shift_back)) % 360
            #total_shift = (iphase*180/np.pi + shift[i]) % 360
            change_zero_pt = og_lon +  total_shift
            change_zero_pt[change_zero_pt>360]=change_zero_pt[change_zero_pt>360]%360 #such that always between -180 and 180
            change_zero_pt[change_zero_pt>180]=change_zero_pt[change_zero_pt>180]%180-180 #such that always between -180 and 180
            split = np.argmin(abs(change_zero_pt + 180)) #find point where we should shift the grid
            for idata in data_vars_og.keys():
                swap1 = data_vars_og[idata][0:split,:,:]
                swap2 = data_vars_og[idata][split:,:,:]
                data = np.concatenate((swap2,swap1))
                ds[idata].values = data
            shifted_grids[iphase] = regrid_xarray(ds, latitude=new_lat, longitude=new_lon)
            
            # we need arrays that are len(phase) x len(lon regrid) as array, not list.
            # These are used to create 'lon2d' and 'lat2d', which are needed for reflected case.
            new_lat_totals_array = np.array(new_lat_totals)
            new_lon_totals_array = np.array(new_lon_totals)
            new_lon_totals_og_array = np.array(new_lon_totals_og)

        # This creates 'phase' as a coord 
        stacked_phase_grid=xr.concat(list(shifted_grids.values()), pd.Index(list(shifted_grids.keys()), name='phase'), join='override')  ## join=override gets rid of errant lon values

        # Here we are manually creating a new xarray from scratch that has 'lon2d', 'lat2d', which have 'phase' as their 2nd dimension (neeeded for reflected case)
        # This is a temporary xarray that will be used to merge data variables (created above) with our new 2d coordinates.
        # We do it this way because xarray does not like when you add dimensions to existing coordinate system. This seems to be the only work around.
        ds_New = xr.Dataset(
            data_vars=dict(
            ),
            coords=dict(
                lon2d=(["phase","lon"], new_lon_totals_array,{'units': 'degrees'}), #required. Errors when named lon
                lat2d=(["phase","lat"], new_lat_totals_array,{'units': 'degrees'}), #required
                lon2d_clouds=(["phase","lon"], new_lon_totals_og_array,{'units': 'degrees'}), #This is the original coord system. We need to conserve this for clouds_4d
                lat2d_clouds=(["phase","lat"], new_lat_totals_array,{'units': 'degrees'}), # lon2d_clouds and lat2d_clouds will be used for shift in clouds_4d. This is the only purpose of these two coords.
                pressure=(["pressure"], pres,{'units': 'bar'}) #required
            ),
            attrs=dict(description="coords with vectors"),
        )
        new_phase_grid = ds_New 
        
        # Lets use merge with compat=override (use data_vars from 1st dataset) and join=right
        # This creates an xarray with all of the variables from stacked_phase_grid (i.e., temperature and chemicals).
        # This also creates an xarray with coords named 'lon2d' and 'lat2d' (as well as 'lon' and 'lat'). 'lon2d' and 'lat2d' have 'phase' as their second dimension, which is needed when we use reflected case.
        new_phase_grid = xr.merge([stacked_phase_grid, new_phase_grid], compat='override', join='right')
    
        if plot: 
            new_phase_grid['temperature'].isel(pressure=iz_plot).plot(x='lon2d', y ='lat2d', col='phase',col_wrap=4)
            #changed lon, lat to lon2d, lat2d
        
        self.inputs['atmosphere']['profile'] = new_phase_grid

    def clouds_4d(self, ds=None, plot=True, iz_plot=0,iw_plot=0,verbose=True, calculation='reflected'): 
        """
        Regrids xarray 
        
        Parameters
        ----------
        ds : xarray.DataArray
            xarray input grid (see GCM 3D input tutorials)
            Only optional if you have already defined your dataframe to 
            self.inputs['clouds']['profile'] 
        plot : bool 
            If True, this will auto output a regridded plot
        iz_plot : bool 
            pressure index to plot  
        iw_plot : bool 
            wavelength index to plot 
        verbose : bool 
            If True, this will plot out messages, letting you know if your input data is being transformed 
        """ 
        phases = self.inputs['phase_angle']

        if isinstance(ds, type(None)):
            ds = self.inputs['clouds']['profile']
            if isinstance(ds, type(None)):
                raise Exception("Need to submit an xarray.DataArray because there is no input attached to self.inputs['clouds']['profile']")
        else: 
            ds = copy.deepcopy(ds)

        if not isinstance(ds, xr.core.dataset.Dataset): 
            raise Exception('PICASO has moved to only accept xarray input. Please see GCM 3D input tutorials to learn how to reformat your input. ')

        if 'shift' in self.inputs: 
            shift =  self.inputs['shift']
        else: 
            raise Exception('Oops! It looks like cloud_4d is being run before atmosphere_4d. Please run atmosphere_4d first so that you can speficy a shift, relative to the phase. This shift will then be used in cloud_4d.')
                
        #check for temperature and pressure
        if 'opd' not in ds: raise Exception('Must include opd as data component')
        if 'g0' not in ds: raise Exception('Must include g0 as data component')
        if 'w0' not in ds: raise Exception('Must include w0 as data component')
        
        #check for pressure and change units if needed
        if 'pressure' not in ds.coords: 
            raise Exception("Must include pressure in coords and units")
        else: 
            self.nlevel = len(ds.coords['pressure'].values)
            #CONVERT PRESSURE UNIT
            unit_old = ds.coords['pressure'].attrs['units'] 
            unit_reqd = 'bar'
            if unit_old != unit_reqd: 
                if verbose: print(f'verbose=True; Converting pressure grid from {unit_old} to required unit of {unit_reqd}.')
                ds.coords['pressure'] = (
                    ds.coords['pressure'].values*u.Unit(
                        unit_old)).to('bar').value

        #check for wavenumber coordinates 
        if 'wno' not in ds.coords: 
            raise Exception("Must include 'wno' (wavenumber) in coords and units")
        else:
            #CONVERT wavenumber UNIT if not the right units
            unit_old = ds.coords['wno'].attrs['units'] 
            unit_reqd = 'cm^(-1)'
            if unit_old != unit_reqd: 
                if verbose: print(f'verbose=True; Converting wno grid from {unit_old} to required unit of {unit_reqd}.')
                ds.coords['wno'] = (
                    ds.coords['wno'].values*u.Unit(
                        unit_old)).to('cm^(-1)').value 

        #check for latitude and longitude 
        if (('lat' not in ds.coords) or ('lon' not in ds.coords)): 
            raise Exception("""Must include "lat" and "lon" as coordinates. 
                  Please see GCM 3D input tutorials to learn how to reformat your input.""")
        else :
            og_lat = ds.coords['lat'].values #degrees
            og_lon = ds.coords['lon'].values #degrees
            pres = ds.coords['pressure'].values #bars  #adding this so I can add it explicitly to ds_New below
        if 'reflected' in calculation:
            #store so we can rotate
            data_vars_og = {i:ds[i].values for i in ds.keys()}
            #run through phases and regrid each one
            new_lat_totals = []
            new_lon_totals = []
            shifted_grids = {}
            for i,iphase in enumerate(phases): 
                new_lat = np.array(self.inputs['atmosphere']['profile']['lat2d_clouds'][i,:])#*180/np.pi
                new_lon_og = np.array(self.inputs['atmosphere']['profile']['lon2d_clouds'][i,:])#*180/np.pi
                micro_shift = (abs(abs(new_lon_og[-1]) - abs(new_lon_og[-2])) - abs(abs(new_lon_og[0]) - abs(new_lon_og[1]))) / 2   #accounts for the difference in sizes between latxlon bins at phases!=0.
                ng = self.inputs['disco'][iphase]['num_gangle'] # phase curve shift dependent on ngangles. Ng is used below to determine correct shift paramters
                if ng == 6:
                    if 68<new_lon_og[-1]< 69 and -69<new_lon_og[0]<-68 or 68<new_lon_og[0]<69 and -69<new_lon_og[-1]<-68:  # at full phase, no need for transfer. 
                        new_lon = new_lon_og
                        shift_back = 0
                    elif new_lon_og[-1] > 69 and new_lon_og[0] < 0 : #for first quarter of phases 
                        new_lon_transfer = abs(new_lon_og[-1]) - abs(new_lon_og[0]) # take the difference between the first lon and the last lon at each phase
                        new_lon = new_lon_og - new_lon_transfer - micro_shift    # The 'transfer' will then shift each phase to the opposite side of the dayside hemisphere. This is crucial for weighting ng and nt correctly for spectrum.
                        #add total shift statement
                        shift_back = -new_lon_transfer - micro_shift
                    elif new_lon_og[-1] > 69 and new_lon_og[0] > 0:  # Second quarter of phases
                        new_lon_transfer = new_lon_og[-1] + new_lon_og[0]
                        new_lon = new_lon_og - new_lon_transfer - micro_shift
                        #print("new_lon 2nd Q", new_lon)
                        shift_back = -new_lon_transfer - micro_shift
                    elif new_lon_og[-1] < -69 and new_lon_og[0] < 0: # third quarter of phases
                        new_lon_transfer = new_lon_og[-1] + new_lon_og[0]
                        new_lon = new_lon_og - new_lon_transfer + micro_shift #new_lon_transfer here is negative, so we are adding
                        shift_back = -new_lon_transfer + micro_shift # - 180
                    elif new_lon_og[-1] < -69 and new_lon_og[0] > 0: #last quarter of phases 
                        new_lon_transfer = abs(new_lon_og[-1]) - abs(new_lon_og[0]) # take the difference between the first lon and the last lon at each phase
                        new_lon = new_lon_og + new_lon_transfer + micro_shift # The 'transfer' will then shift each phase to the opposite side of the dayside hemisphere. This is crucial for weighting ng and nt correctly for spectrum.
                        #add total shift statement
                        shift_back = new_lon_transfer + micro_shift # - 180
                if ng >= 10:
                    if 76<new_lon_og[-1]< 77 and -77<new_lon_og[0]<-76 or 76<new_lon_og[0]<77 and -77<new_lon_og[-1]<-76:  # at full phase, no need for transfer. 
                        new_lon = new_lon_og
                        shift_back = 0
                    elif new_lon_og[-1] > 77 and new_lon_og[0] < 0 : #for first quarter of phases 
                        new_lon_transfer = abs(new_lon_og[-1]) - abs(new_lon_og[0]) # take the difference between the first lon and the last lon at each phase
                        new_lon = new_lon_og - new_lon_transfer - micro_shift # The 'transfer' will then shift each phase to the opposite side of the dayside hemisphere. This is crucial for weighting ng and nt correctly for spectrum.
                        #add total shift statement
                        shift_back = -new_lon_transfer - micro_shift
                    elif new_lon_og[-1] > 77 and new_lon_og[0] > 0:  # Second quarter of phases
                        new_lon_transfer = new_lon_og[-1] + new_lon_og[0]
                        new_lon = new_lon_og - new_lon_transfer - micro_shift
                        #print("new_lon 2nd Q", new_lon)
                        shift_back = -new_lon_transfer - micro_shift
                    elif new_lon_og[-1] < -77 and new_lon_og[0] < 0: # third quarter of phases
                        new_lon_transfer = new_lon_og[-1] + new_lon_og[0]
                        new_lon = new_lon_og - new_lon_transfer + micro_shift #new_lon_transfer here is negative, so we are adding
                        shift_back = -new_lon_transfer + micro_shift - 180
                    elif new_lon_og[-1] < -77 and new_lon_og[0] > 0: #last quarter of phases 
                        new_lon_transfer = abs(new_lon_og[-1]) - abs(new_lon_og[0]) # take the difference between the first lon and the last lon at each phase
                        new_lon = new_lon_og + new_lon_transfer + micro_shift # The 'transfer' will then shift each phase to the opposite side of the dayside hemisphere. This is crucial for weighting ng and nt correctly for spectrum.
                        #add total shift statement
                        shift_back = new_lon_transfer + micro_shift - 180

                new_lat_totals.append(new_lat)
                new_lon_totals.append(new_lon)
                #total_shift = (iphase*180/np.pi + (shift[i] - shift_back)) % 360
                # total_shift = (iphase*180/np.pi + (shift[i] + shift_back)) % 360
                total_shift = (iphase*180/np.pi + shift[i]) % 360 
                change_zero_pt = og_lon +  total_shift + shift_back
                change_zero_pt[change_zero_pt>360]=change_zero_pt[change_zero_pt>360]%360 #such that always between -180 and 180
                change_zero_pt[change_zero_pt>180]=change_zero_pt[change_zero_pt>180]%180-180 #such that always between -180 and 180
                split = np.argmin(abs(change_zero_pt + 180)) #find point where we should shift the grid
                for idata in data_vars_og.keys():
                    swap1 = data_vars_og[idata][0:split,:,:]
                    swap2 = data_vars_og[idata][split:,:,:]
                    data = np.concatenate((swap2,swap1))
                    ds[idata].values = data
                shifted_grids[iphase] = regrid_xarray(ds, latitude=new_lat, longitude=new_lon)

                ## we need a lon_total that is len(phase) x len(lon regrid) as ARRAY, not list
                new_lat_totals_array = np.array(new_lat_totals)
                new_lon_totals_array = np.array(new_lon_totals)

            # creates phase as a coord
            stacked_phase_grid=xr.concat(list(shifted_grids.values()), pd.Index(list(shifted_grids.keys()), name='phase'), join='override')  ## join=override gets rid of errant lon values

            # put data into a dataset
            ds_New = xr.Dataset(
                data_vars=dict(
                ),
                coords=dict(
                    lon2d=(["phase","lon"], new_lon_totals_array,{'units': 'degrees'}), #required. Errors when named lon
                    lat2d=(["phase","lat"], new_lat_totals_array,{'units': 'degrees'}), #required
                    pressure=(["pressure"], pres,{'units': 'bar'})#required*
                ),
                attrs=dict(description="coords with vectors"),
            )
            new_phase_grid = ds_New

            # Now we need to add stacked_phase_grid Data Vars to new_phase_grid, and also add Phase to coords
            
            # Lets use merge with compat=override (use data_vars from 1st dataset)
            # This adds a new, 2D coord named 'lon2d' (not 'lon') and 'lat2d' (not 'lon). Lon2d needs to be specified for phase_curve
            new_phase_grid = xr.merge([stacked_phase_grid, new_phase_grid], compat='override', join='right')

            #print(" Cloud Phase Grid XArray", new_phase_grid)

            if plot: 
                #new_phase_grid['opd'].isel(pressure=iz_plot,wno=iw_plot).plot(x='lon2d', y ='lat2d', col='phase',col_wrap=4)
                new_phase_grid['opd'].isel(pressure=iz_plot,wno=iw_plot).plot(x='lon2d', y ='lat2d', col='phase',col_wrap=4)
            
            self.inputs['clouds']['profile'] = new_phase_grid
            self.inputs['clouds']['wavenumber'] = ds.coords['wno'].values

        elif 'thermal' in calculation: # copy-paste of original clouds_4d
                #store so we can rotate
            data_vars_og = {i:ds[i].values for i in ds.keys()}
            #run through phases and regrid each one
            shifted_grids = {}
            for i,iphase in enumerate(phases): 
                new_lat = self.inputs['disco'][iphase]['latitude']*180/np.pi#to degrees
                new_lon = self.inputs['disco'][iphase]['longitude']*180/np.pi#to degrees
                total_shift = (iphase*180/np.pi + shift[i]) % 360 
                change_zero_pt = og_lon +  total_shift
                change_zero_pt[change_zero_pt>360]=change_zero_pt[change_zero_pt>360]%360 #such that always between -180 and 180
                change_zero_pt[change_zero_pt>180]=change_zero_pt[change_zero_pt>180]%180-180 #such that always between -180 and 180
                #ds.coords['lon'].values = change_zero_pt
                split = np.argmin(abs(change_zero_pt + 180)) #find point where we should shift the grid
                for idata in data_vars_og.keys():
                    swap1 = data_vars_og[idata][0:split,:,:]
                    swap2 = data_vars_og[idata][split:,:,:]
                    data = np.concatenate((swap2,swap1))
                    ds[idata].values = data
                shifted_grids[iphase] = regrid_xarray(ds, latitude=new_lat, longitude=new_lon)
            new_phase_grid=xr.concat(list(shifted_grids.values()), pd.Index(list(shifted_grids.keys()), name='phase'))

            if plot: 
                new_phase_grid['opd'].isel(pressure=iz_plot,wno=iw_plot).plot(x='lon', y ='lat', col='phase',col_wrap=4)
            
            self.inputs['clouds']['profile'] = new_phase_grid
            self.inputs['clouds']['wavenumber'] = ds.coords['wno'].values

        else:
            raise Exception("Must include 'reflected' or 'thermal' in calculation")

    def surface_reflect(self, albedo, wavenumber, old_wavenumber = None):
        """
        Set atmospheric surface reflectivity. This preps the code to run a terrestrial 
        planet. This will automatically change the run to "hardsurface", which alters 
        the lower boundary condition of the thermal_1d flux calculation.
        Parameters
        ----------
        albedo : float
            Set constant albedo for surface reflectivity 
        wavenumber : list
            The desired wavenumber grid (inverse cm) for the albedo
        old_wavenumber : list
            Original wavenumber grid (inverse cm) for the albedo which is used to interpolate onto the new wavenumber grid
        """
        if isinstance(albedo, (float, int)):
            self.inputs['surface_reflect'] = np.array([albedo]*len(wavenumber))
        elif isinstance(albedo, (list, np.ndarray)): 
            if isinstance(old_wavenumber, type(None)):
                self.inputs['surface_reflect'] = albedo
            else: 
                self.inputs['surface_reflect'] = np.interp(wavenumber, old_wavenumber, albedo)
        self.inputs['hard_surface'] = 1 #let's the code know you have a hard surface at depth
    
    def clouds_reset(self):
        """Reset cloud dict to zeros"""
        df = self.inputs['clouds']['profile'].copy()
        zeros=np.zeros(196*(self.nlevel-1))

        #add in cloud layers 
        df['g0'] = zeros
        df['w0'] = zeros
        df['opd'] = zeros
        self.inputs['clouds']['profile'] = df
    
    def clouds(self, filename = None, g0=None, w0=None, opd=None,p=None, dp=None,df =None,
               do_holes=False, fhole = None, fthin_cld = None,
               **pd_kwargs):
        """
        Cloud specification for the model. Clouds are parameterized by a single scattering albedo (w0), 
        an assymetry parameter (g0), and a total extinction per layer (opd).
        g0,w0, and opd are both wavelength and pressure dependent. Our cloud models come 
        from eddysed. Their output look something like this where 
        pressure is in bars and wavenumber is inverse cm. We will sort pressure and wavenumber before we reshape
        so the exact order doesn't matter
        pressure wavenumber opd w0 g0
        1.   1.   ... . .
        1.   2.   ... . .
        1.   3.   ... . .
        .     . ... . .
        .     . ... . .
        1.   M.   ... . .
        2.   1.   ... . .
        .     . ... . .
        N.   .  ... . .
        If you are creating your own file you have to make sure that you have a 
        **pressure** (bars) and **wavenumber**(inverse cm) column. We will use this to make sure that your cloud 
        and atmospheric profiles are on the same grid. **If there is no pressure or wavelength parameter
        we will assume that you are on the same grid as your atmospheric input, and on the 
        eddysed wavelength grid! **
        Users can also input their own fixed cloud parameters, by specifying a single value 
        for g0,w0,opd and defining the thickness and location of the cloud. 
        Parameters
        ----------
        filename : str 
            (Optional) Filename with info on the wavelength and pressure-dependent single scattering
            albedo, asymmetry factor, and total extinction per layer. Input associated pd_kwargs 
            so that the resultant output has columns named : `g0`, `w0` and `opd`. If you are not 
            using the eddysed output, you will also need a `wavenumber` and `pressure` column in units 
            of inverse cm, and bars. 
        g0 : float, list of float
            (Optional) Asymmetry factor. Can be a single float for a single cloud. Or a list of floats 
            for two different cloud layers 
        w0 : list of float 
            (Optional) Single Scattering Albedo. Can be a single float for a single cloud. Or a list of floats 
            for two different cloud layers      
        opd : list of float 
            (Optional) Total Extinction in `dp`. Can be a single float for a single cloud. Or a list of floats 
            for two different cloud layers 
        p : list of float 
            (Optional) Bottom location of cloud deck (LOG10 bars). Can be a single float for a single cloud. Or a list of floats 
            for two different cloud layers 
        dp : list of float 
            (Optional) Total thickness cloud deck above p (LOG10 bars). 
            Can be a single float for a single cloud or a list of floats 
            for two different cloud layers 
            Cloud will span 10**(np.log10(p-dp))
        df : pd.DataFrame, dict
            (Optional) Same as what would be included in the file, but in DataFrame or dict form
        do_holes : bool 
            (Optional) The dataframe or cloud that you input becomes patchy with the added two parameters fthin_cld and fhole
        fthin_cld : float  
            (Optional) Used only if do_holes=True; scales the hole (the clear part) such that fthin_cld=0 would simply be a fully clear patch
        fhole : float 
            (Optional) Used only if do_holes=True; the fraction of the clear hole such that 
            spec = (1-fhole) * cloudy_spec + fhole * clear_spec
        """
        assert hasattr(self,'nlevel'), "Please make sure to run `atmosphere` before adding clouds"

        #first complete options if user inputs dataframe or dict 
        if (not isinstance(filename, type(None)) & isinstance(df, type(None))) or (isinstance(filename, type(None)) & (not isinstance(df, type(None)))):

            if not isinstance(filename, type(None)):
                df = pd.read_csv(filename, **pd_kwargs)

            cols = df.keys()

            assert 'g0' in cols, "Please make sure g0 is a named column in cld file"
            assert 'w0' in cols, "Please make sure w0 is a named column in cld file"
            assert 'opd' in cols, "Please make sure opd is a named column in cld file"
            

            #CHECK SIZES

            #if it's a user specified pressure and wavenumber
            if (('pressure' in cols) & ('wavenumber' in cols)):
                df = df.sort_values(['pressure', 'wavenumber']).reset_index(drop=True)
                self.inputs['clouds']['wavenumber'] = df['wavenumber'].unique()
                nwave = len(self.inputs['clouds']['wavenumber'])
                nlayer = len(df['pressure'].unique())
                assert df.shape[0] == (self.nlevel-1)*nwave, "There are {0} rows in the df, which does not equal {1} layers previously specified x {2} wave pts".format(df.shape[0], self.nlevel-1, nwave) 
            
            #if its eddysed, make sure there are 196 wave points 
            else: 
                if df.shape[0] == (self.nlevel-1)*196 :
                    self.inputs['clouds']['wavenumber'] = get_cld_input_grid('wave_EGP.dat')
                elif df.shape[0] == (self.nlevel-1)*661:
                    self.inputs['clouds']['wavenumber'] = get_cld_input_grid('wave_EGP.dat',grid661=True)
                else: 
                    raise Exception( "There are {0} rows in the df, which does not equal {1} layers x 196 or 661 eddysed wave pts".format(df.shape[0], self.nlevel-1) )

            #add it to input
            self.inputs['clouds']['profile'] = df

        #first make sure that all of these have been specified
        elif None in [g0, w0, opd, p,dp]:
            raise Exception("Must either give dataframe/dict, OR a complete set of g0, w0, opd,p,dp to compute cloud profile")
        else:
            pressure_level = self.inputs['atmosphere']['profile']['pressure'].values
            pressure = np.sqrt(pressure_level[1:] * pressure_level[0:-1])#layer

            w = get_cld_input_grid('wave_EGP.dat')

            self.inputs['clouds']['wavenumber'] = w

            pressure_all =[]
            for i in pressure: pressure_all += [i]*len(w)
            wave_all = list(w)*len(pressure)

            df = pd.DataFrame({'pressure':pressure_all,
                                'wavenumber': wave_all })


            zeros=np.zeros(196*(self.nlevel-1))

            #add in cloud layers 
            df['g0'] = zeros
            df['w0'] = zeros
            df['opd'] = zeros
            #loop through all cloud layers and set cloud profile
            for ig, iw, io , ip, idp in zip(g0,w0,opd,p,dp):
                maxp = 10**ip #max pressure is bottom of cloud deck
                minp = 10**(ip-idp) #min pressure 
                df.loc[((df['pressure'] >= minp) & (df['pressure'] <= maxp)),'g0']= ig
                df.loc[((df['pressure'] >= minp) & (df['pressure'] <= maxp)),'w0']= iw
                df.loc[((df['pressure'] >= minp) & (df['pressure'] <= maxp)),'opd']= io

            self.inputs['clouds']['profile'] = df  
    
        # add in input parameters for processing patchy cloud spectra
        self.inputs['clouds']['do_holes'] = do_holes
        if do_holes == True:
            if fhole == None: raise Exception ('fhole must be float 0-1 if do_holes = True')
            # if fthin_cld == None: raise Exception ('fhole must be float 0-1 if do_holes = True') #commenting out because fthin can be None if user doesn't need it
            self.inputs['clouds']['fhole'] = fhole
            self.inputs['clouds']['fthin_cld'] = fthin_cld


    @cite('10.3847/1538-3881/ae29e5', '10.1086/321540', feature='Clouds (Virga)')
    def virga(self, condensates, directory,
        fsed=1, b=1, eps=1e-2, param='const', 
        mh=1, mmw=2.2, kz_min=1e5, sig=2,
        Teff=None, alpha_pressure=None, supsat=0,
        gas_mmr=None, do_virtual=False, verbose=True,do_holes=False,fhole=None,fthin_cld=None,
        aggregates=False, Df=None, N_mon=None, r_mon=None, k0=0,latent_heat=False): 
        """
        Runs virga cloud code based on the PT and Kzz profiles 
        that have been added to inptus class.
        Parameters
        ----------
        condensates : str 
            Condensates to run in cloud model 
        fsed : float 
            Sedimentation efficiency coefficient
        b : float
            Denominator of exponential in sedimentation efficiency  (if param is 'exp')
        eps: float
            Minimum value of fsed function (if param=exp)
        param : str
            fsed parameterisation
            'const' (constant), 'exp' (exponential density derivation), 'pow' (power-law)
        mh : float 
            Metallicity 
        mmw : float 
            Atmospheric mean molecular weight 
        gas_mmr : dict 
            Gas MMR as a dictionary for individual gases. This allows users to override 
            virga's chemistry. E.g. {'SiO2':1e-6}
        kz_min : float
            Minimum kzz value
        sig : float 
            Width of the log normal distribution for the particle sizes 
        Teff : float, optional
            Effective temperature. If None, Teff set to temperature at 1 bar
        alpha_pressure: float, optional
            Pressure at which we want fsed=alpha for variable fsed calculation.
            If None, pressure set to the top of the atmosphere
        do_virtual : bool 
            Turn on and off the "virtual" cloud which is a cloud that forms below 
            the pressure grid defined by the user. 
        verbose : bool 
            Turn off warnings 
        clouds_kwargs : dict 
            Added so that users can add do_hole=True, with fhole and fthin_cld and it will make the virga cloud 
            patchy
        do_holes : bool
            If True, the clouds will be patchy. This is done by using the fthin_cld and fhole parameters
        fhole : float
            Fraction of the clear hole such that spec = (1-fhole) * cloudy_spec + fhole * clear_spec
        fthin_cld : float
            Scales the hole (the clear part) such that fthin_cld=0 would simply be a fully clear patch
        aggregates : bool 
            Default=False, Turns on virga v2 capability to do aggregates. This requires 
            the v2 aggregates mieff files. users should read virga documention on aggregates before 
            turning this on. 
        Df : float, optional
            only used if aggregate = True.
            The fractal dimension of an aggregate particle. 
            Low Df are highly fractal long, lacy chains; large Df are more compact. Df = 3 is a perfect compact sphere.
        N_mon : float, optional
            only used if aggregate = True. 
            The number of monomers that make up the aggregate. Either this OR r_mon should be provided (but not both).
        r_mon : float, optional (units: cm)
            only used if aggregate = True. 
            The size of the monomer radii (sub-particles) that make up the aggregate. Either this OR N_mon should be 
            provided (but not both).
        k0 : float, optional (units: None)
            only used if aggregate = True. 
            Default = 0, where it will then be calculated in the vfall equation using Tazaki (2021) Eq 2. k0 can also be prescribed by user, 
            but with a warning that when r_mon is fixed, unless d_f = 1 at r= r_mon, the dynamics may not be consistent between the boundary 
            when spheres grow large enough to become aggregates (this applies only when r_mon is fixed. If N_mon is fixed instead, any value of k0 is fine). 

        """
        self.inputs.setdefault('references', {})['picaso.justdoit.inputs.virga'] = True
        if aggregates:
            self.inputs['references']['picaso.justdoit.virga_aggregates'] = True
        #stages inputs for cloudy run and also get kwargs for clouds function which we run at the end of this 
        clouds_kwargs=dict(do_holes=do_holes,fhole=fhole,fthin_cld=fthin_cld)
        self.inputs['clouds']['do_holes']=do_holes
        self.inputs['clouds']['fhole']=fhole
        self.inputs['clouds']['fthin_cld']=fthin_cld
        
        if ((('temperature' not in self.inputs['atmosphere']['profile'].keys()) 
            or ('kz' not in self.inputs['atmosphere']['profile'].keys()))
            and ('climate' in self.inputs['calculation'])):
            #if there is no temprature and a user has specified clouds, then assume this is just a setup inputs function 
            #and the user does not want an actual run
            run=False
        else: 
            run=True 
        
        #if this is a climate run lets make sure we have all the right inputs set 
        if 'climate' in self.inputs['calculation']:
            #here are all the virga kwargs 
            virga_kwargs = dict(patchy_do_holes=do_holes, patchy_fthin_cld=fthin_cld,patchy_fhole=fhole,
                            condensates=condensates, directory=directory,
                            fsed=fsed, b=b, eps=eps, param=param, 
                            mh=mh, mmw=mmw, kz_min=kz_min, sig=sig,
                            Teff=Teff, alpha_pressure=alpha_pressure, supsat=supsat,
                            gas_mmr=gas_mmr, do_virtual=do_virtual, verbose=verbose,
                            aggregates=aggregates, Df=Df, N_mon=N_mon, r_mon=r_mon, k0=k0,latent_heat=latent_heat)
            cloud_kwargs = dict(patchy_do_holes=do_holes, patchy_fthin_cld=fthin_cld,
                                patchy_fhole=fhole)
            #turn on clouds for this calculation
            self.inputs['climate']['cloudy'] = True
            self.inputs['climate']['cld_model'] = 'virga'
            #passes all the virga params 
            self.inputs['climate']['virga_kwargs'] = virga_kwargs
            self.inputs['climate']['cloud_kwargs'] = cloud_kwargs
        
        #if we are all good for a run, run virga and produce output
        if run:     
            cloud_p = vj.Atmosphere(condensates, fsed=fsed, b=b, eps=eps, mh=mh, mmw=mmw, sig=sig,
                    param=param, verbose=verbose, supsat=supsat, gas_mmr=gas_mmr,
                    aggregates=aggregates, Df=Df, N_mon=N_mon, r_mon=r_mon,k0=k0) 
            if 'kz' not in self.inputs['atmosphere']['profile'].keys():
                raise Exception ("Must supply kz to atmosphere/chemistry DataFrame, \
                    if running `virga` through `picaso`. This should go in the \
                    same place that you specified you pressure-temperature profile. \
                    Alternatively, you can manually add it by doing \
                    `case.inputs['atmosphere']['profile']['kz'] = KZ`")
            df = self.inputs['atmosphere']['profile'].loc[:,['pressure','temperature','kz']].copy()
            
            cloud_p.gravity(gravity=self.inputs['planet']['gravity'],
                    gravity_unit=u.Unit(self.inputs['planet']['gravity_unit']))#
            # print('virga temp:', df['temperatures'].values)
            cloud_p.ptk(df =df, kz_min = kz_min,  Teff = Teff, alpha_pressure = alpha_pressure,latent_heat = latent_heat)#
            out = vj.compute(cloud_p, as_dict=True,
                            directory=directory, do_virtual=do_virtual)
            opd, w0, g0 = out['opd_per_layer'],out['single_scattering'],out['asymmetry']
            pres = out['pressure']
            wno = 1e4/out['wave']
            df = vj.picaso_format(opd, w0, g0, pressure = pres, wavenumber=wno)
            #only pass through clouds 1d if clouds are one dimension 
            self.clouds(df=df,**clouds_kwargs)
            return out
    
    def virga_3d(self, condensates, directory,
        fsed=1, mh=1, mmw=2.2,kz_min=1e5,sig=2,
        n_cpu=1,verbose=True,smooth_kz=False,full_output=False):
        """
        Runs virga cloud code based on the PT and Kzz profiles 
        that have been added to inptus class.

        Parameters
        ----------
        condensates : str 
            Condensates to run in cloud model 
        fsed : float 
            Sedimentation efficiency 
        mh : float 
            Metallicity 
        mmw : float 
            Atmospheric mean molecular weight  
        n_cpu : int 
            number cpu to parallelize
        verbose : bool 
            Print statements to help user
        smooth_kz : bool 
            If true, it uses the min_kz value and does a UnivariateSpline
            accross the kz values to smooth out the profile
        full_output : bool  
            Returns full output of virga model run
        """
        lat =self.inputs['atmosphere']['profile'].coords['lat'].values
        lon = self.inputs['atmosphere']['profile'].coords['lon'].values
        nt = len(lat)
        ng = len(lon)
        self.nlevel = len(self.inputs['atmosphere']['profile'].coords['pressure'].values)
        nlayer = self.nlevel-1

        
        
        if 'kz' not in self.inputs['atmosphere']['profile']: 
            raise Exception("Must include 'kzz' (vertical mixing) as data component")
        else:
            #CONVERT wavenumber UNIT if not the right units
            unit_old = self.inputs['atmosphere']['profile']['kz'].units 
            unit_reqd = 'cm^2/s'
            if unit_old != unit_reqd: 
                if verbose: print(f'verbose=True; Converting wno grid from {unit_old} to required unit of {unit_reqd}.')
                self.inputs['atmosphere']['profile']['kz'].values = (
                    self.inputs['atmosphere']['profile']['kz'].values*u.Unit(
                        unit_old)).to('cm^2/s').value
                self.inputs['atmosphere']['profile'].kz.attrs['units'] = unit_reqd

        ptk_3d = self.inputs['atmosphere']['profile'][['temperature','kz']] 
        def run_virga(ilon,ilat): 
            cloud_p = vj.Atmosphere(condensates,fsed=fsed,mh=mh,
                     mmw = mmw, sig =sig,verbose=verbose) 
            cloud_p.gravity(gravity=self.inputs['planet']['gravity'],
                     gravity_unit=u.Unit(self.inputs['planet']['gravity_unit']))#
            df = ptk_3d.isel(lon=ilon, lat=ilat
                            ).to_pandas(
                            ).reset_index(
                            ).drop(
                            ['lat','lon'],axis=1
                            ).sort_values('pressure')
            if smooth_kz: 
                x=np.log10(df['pressure'].values)
                y = np.log10(df['kz'].values)
                x=x[y>np.log10(kz_min)]
                y = y[y>np.log10(kz_min)]
                if len(y)<2: 
                    raise Exception(f'Not enough kz values above kz_min of {kz_min} to perform spline smoothing')
                spl = UnivariateSpline(x, y,ext=3)
                df['kz'] = spl(np.log10(df['pressure'].values))
            cloud_p.ptk(df =df, kz_min = kz_min)
            out = vj.compute(cloud_p, as_dict=True,
                              directory=directory)
            return out 

        results = Parallel(n_jobs=n_cpu)(delayed(run_virga)(ilon,ilat) for ilon in range(ng) for ilat in range(nt))
        
        #virga returns arrays ordered by ascending wavelength (i.e. descending wavenumber).
        #we label the data with virga's native grid here and sort the whole dataset below,
        #so data and coordinates always stay aligned regardless of virga's ordering
        wno_grid = 1e4/np.asarray(results[0]['wave'])
        nwno = len(wno_grid)
        pres = np.asarray(results[0]['pressure'])
        if len(pres) != nlayer:
            raise Exception(f'virga returned {len(pres)} pressure layers but the atmosphere has {nlayer} layers')

        data_vars=dict(
                opd=(["pressure","wno","lon", "lat"], np.zeros((nlayer,nwno,ng,nt)),{'units': 'depth per layer'}),
                g0=(["pressure","wno","lon", "lat"], np.zeros((nlayer,nwno,ng,nt)),{'units': 'none'}),
                w0=(["pressure","wno","lon", "lat"], np.zeros((nlayer,nwno,ng,nt)),{'units': 'none'}),
            )

        i=0
        if full_output: all_out = {f'lat{i}':{} for i in range(nt)}
        for ig in range(ng):
            for it in range(nt):
                out = results[i];i+=1
                data_vars['opd'][1][:,:,ig,it]= out['opd_per_layer']
                data_vars['g0'][1][:,:,ig,it] = out['asymmetry']
                data_vars['w0'][1][:,:,ig,it] = out['single_scattering']
                if full_output: all_out[f'lat{it}'][f'lon{ig}'] = out

        ds_virga= xr.Dataset(
            data_vars=data_vars,
            coords=dict(
                lon=(["lon"], lon,{'units': 'degrees'}),#required
                lat=(["lat"], lat,{'units': 'degrees'}),#required
                pressure=(["pressure"], pres,{'units': 'bar'}),#required
                wno=(["wno"], wno_grid,{'units': 'cm^(-1)'})#required for clouds
            ),
            attrs=dict(description="coords with vectors"),
        )
        #sort data AND coordinates together so that wno and pressure are ascending
        ds_virga = ds_virga.sortby('wno').sortby('pressure')

        self.inputs['clouds']['profile'] = ds_virga 
        self.inputs['clouds']['wavenumber'] = ds_virga.coords['wno'].values

        if full_output:    return all_out 
    
    def clouds_3d(self, ds, regrid=True, plot=True, iz_plot=0, iw_plot=0,
        verbose=True):
        """
        Checks your cloud xarray input to make sure the necessary elements are included. If 
        requested, it will regrid your output according to what you have specified in 
        phase_angle() routine. If you have not requested a regrid, it will check to make 
        sure that the latitude/longitude grid that you have specified in your xarray
        is the same one that you have set in the phase_angle() routine. 
        
        Parameters
        ----------
        ds : xarray.DataArray
            xarray input grid (see cloud GCM 3D input tutorials)
        regrid : bool
            If True, this will auto regrid your data, based on the input to the 
            phase_angle function you have supllied
            If False, it will skip regridding. However, this assumes that you have already 
            regridded your data to the necessary gangles and tangles. PICASO will double check 
            for you by comparing latitude/longitudes of what is in your xarray to what was computed 
            in the phase_angle function. 
        plot : bool 
            If True, this will auto output a regridded plot 
        iz_plot : int 
            Altitude index to plot if a plot is requested
        iw_plot : int 
            Wavelength index to plot if plot is requested
        verbose : bool 
            If True, this will plot out messages, letting you know if your input data is being transformed 
        """
        #tell program that clouds are 3 dimensional 
        self.inputs['clouds']['dims']='3d'

        #check 
        if not isinstance(ds, xr.core.dataset.Dataset): 
            raise Exception('PICASO has moved to only accept xarray input. Please see GCM 3D input tutorials to learn how to reformat your input. ')

        #check for cloud properties
        if 'opd' not in ds: raise Exception("Must include 'opd' (optical detph) as data component")
        if 'g0' not in ds: raise Exception("Must include 'g0' (assymetry) as data component")
        if 'w0' not in ds: raise Exception("Must include 'w0' (single scattering) as data component")
        
        #check for wavenumber coordinates 
        if 'wno' not in ds.coords: 
            raise Exception("Must include 'wno' (wavenumber) in coords and units")
        else:
            #CONVERT wavenumber UNIT if not the right units
            unit_old = ds.coords['wno'].attrs['units'] 
            unit_reqd = 'cm^(-1)'
            if unit_old != unit_reqd: 
                if verbose: print(f'verbose=True; Converting wno grid from {unit_old} to required unit of {unit_reqd}.')
                ds.coords['wno'] = (
                    ds.coords['wno'].values*u.Unit(
                        unit_old)).to('cm^(-1)').value 

        #check for pressure and change units if needed
        if 'pressure' not in ds.coords: 
            raise Exception("Must include pressure in coords and units")
        else: 
            self.nlevel = len(ds.coords['pressure'].values)
            #CONVERT PRESSURE UNIT
            unit_old = ds.coords['pressure'].attrs['units'] 
            unit_reqd = 'bar'
            if unit_old != unit_reqd: 
                if verbose: print(f'verbose=True; Converting pressure grid from {unit_old} to required unit of {unit_reqd}.')
                ds.coords['pressure'] = (
                    ds.coords['pressure'].values*u.Unit(
                        unit_old)).to('bar').value

        
        #check for latitude and longitude 
        if (('lat' not in ds.coords) or ('lon' not in ds.coords)): 
            raise Exception("""Must include "lat" and "lon" as coordinates. 
                  Please see GCM 3D input tutorials to learn how to reformat your input.""")
        else :
            lat = ds.coords['lat'].values
            len_lat = len(lat)
            lon = ds.coords['lon'].values
            len_lon = len(lon)
            nt = self.inputs['disco']['num_tangle']
            ng = self.inputs['disco']['num_gangle']
            phase = self.inputs['phase_angle']

        #sort data and coordinates together so wno and pressure are ascending.
        #safe for any input order as long as the coords correctly label the data
        ds = ds.sortby('wno').sortby('pressure')

        if regrid:
            #cannot regrid from a course grid to a high one
            assert nt <= len(lat), f'Cannot regrid from a course grid. num_tangle={nt} and input grid has len(lat)={len_lat}'
            assert ng <= len(lon), f'Cannot regrid from a course grid. num_gangle={nt} and input grid has len(lon)={len_lon}'
            if self.inputs['disco'].get('transit', False):
                #call regridder to get to zenith slice, azimuthal sector grid
                if verbose: print(f'verbose=True;regrid=True; Regridding 3D output to transit geometry with nzenith={ng}, nsector={nt}.')
                ds = regrid_transit(ds, self.inputs['disco'])
            else:
                #call regridder to get to gauss angle chevychev angle grid
                if verbose: print(f'verbose=True;regrid=True; Regridding 3D output to ngangle={ng}, ntangle={nt}, with phase={phase}.')
                ds = regrid_xarray(ds, num_gangle=ng, num_tangle=nt, phase_angle=phase)
        else:
            #check lat and lons match up
            assert np.array_equal(self.inputs['disco']['latitude']*180/np.pi,
                lat), f"""Latitudes from the GCM do not match the PICASO grid even
                          though the number of grid points are the same.
                          Most likely this could be that the input phase of {phase}, is
                          different from what the regridder used prior to this function.
                          A simple fix is to provide this function with the native
                          GCM xarray, turn regrid=True and it will ensure the grids are
                          the same."""
            assert np.array_equal(self.inputs['disco']['longitude']*180/np.pi,
                lon), f"""Longitude from the GCM do not match the PICASO grid even
                          though the number of grid points are the same.
                          Most likely this could be that the input phase of {phase}, is
                          different from what the regridder used prior to this function.
                          A simple fix is to provide this function with the native
                          GCM xarray, turn regrid=True and it will ensure the grids are
                          the same."""

        if plot:
            if ((ng>1) & (nt>1)):
                ds['opd'].isel(pressure=iz_plot,wno=iw_plot).plot(x='lon', y ='lat')
            elif ((ng==1) & (nt>1)):
                ds['opd'].isel(pressure=iz_plot,wno=iw_plot).plot(y ='lat')
            elif ((ng>1) & (nt==1)):
                ds['opd'].isel(pressure=iz_plot,wno=iw_plot).plot(x ='lon')

        self.inputs['clouds']['profile'] = ds 
        self.inputs['clouds']['wavenumber'] = ds.coords['wno'].values

    @cite('10.3847/1538-4357/ae5101', feature='Clouds (Nimbus)')
    def nimbus(self, condensates, mh=1, mmw=2.2, gas_mmr=None, verbose=True,
        do_holes=False,fhole=None,fthin_cld=None):
        """
        Runs nimbus cloud code based on the PT and Kzz profiles
        that have been added to inptus class.
        Parameters
        ----------
        condensates : str
            Condensates to run in cloud model
        mh : float
            Metallicity
        mmw : float
            Atmospheric mean molecular weight
        gas_mmr : dict
            Required gas MMR as a dictionary for individual condensates.
            E.g. {'H2O':1e-6}
        verbose : bool
            Turn off warnings
        clouds_kwargs : dict
            Added so that users can add do_hole=True, with fhole and fthin_cld and it will make the nimbus cloud
            patchy
        do_holes : bool
            If True, the clouds will be patchy. This is done by using the fthin_cld and fhole parameters
        fhole : float
            Fraction of the clear hole such that spec = (1-fhole) * cloudy_spec + fhole * clear_spec
        fthin_cld : float
            Scales the hole (the clear part) such that fthin_cld=0 would simply be a fully clear patch
        """
        self.inputs.setdefault('references', {})['picaso.justdoit.inputs.nimbus'] = True
        if Nimbus is None:
            raise ImportError("The nimbus cloud model is not installed. Install it with "
                "`pip install \"picaso[nimbus]\"` and install MieNet with "
                "`pip install git+https://github.com/MieNet-org/mienet.git`. See the installation "
                "instructions in the Nimbus tutorial: "
                "https://natashabatalha.github.io/picaso/notebooks/C_clouds/3_RunningNimbusInPICASO.html")
        if gas_mmr is None:
            raise Exception("Nimbus requires gas_mmr to be defined. Please pass gas_mmr as a dict of condensate mass mixing ratios, e.g. gas_mmr={'H2O': 1e-6}.")

        #stages inputs for cloudy run and also get kwargs for clouds function which we run at the end of this
        clouds_kwargs=dict(do_holes=do_holes,fhole=fhole,fthin_cld=fthin_cld)
        self.inputs['clouds']['do_holes']=do_holes
        self.inputs['clouds']['fhole']=fhole
        self.inputs['clouds']['fthin_cld']=fthin_cld

        if ((('temperature' not in self.inputs['atmosphere']['profile'].keys())
            or ('kz' not in self.inputs['atmosphere']['profile'].keys()))
            and ('climate' in self.inputs['calculation'])):
            #if there is no temprature and a user has specified clouds, then assume this is just a setup inputs function
            #and the user does not want an actual run
            run=False
        else:
            run=True

        #if this is a climate run lets make sure we have all the right inputs set
        if 'climate' in self.inputs['calculation']:
            nimbus_kwargs = dict(condensates=condensates, mh=mh, mmw=mmw,
                                 gas_mmr=gas_mmr, verbose=verbose)
            cloud_kwargs = dict(patchy_do_holes=do_holes, patchy_fthin_cld=fthin_cld,
                                patchy_fhole=fhole)
            #turn on clouds for this calculation
            self.inputs['climate']['cloudy'] = True
            self.inputs['climate']['cld_model'] = 'nimbus'
            self.inputs['climate']['nimbus_kwargs'] = nimbus_kwargs
            self.inputs['climate']['cloud_kwargs'] = cloud_kwargs

        #if we are all good for a run, run nimbus and produce output
        if run:
            obj = Nimbus(create_analytic_plots=False, verbose=False, mute=not verbose)

            if 'kz' not in self.inputs['atmosphere']['profile'].keys():
                raise Exception ("Must supply kz to atmosphere/chemistry DataFrame, \
                    if running `nimbus` through `picaso`. This should go in the \
                    same place that you specified you pressure-temperature profile. \
                    Alternatively, you can manually add it by doing \
                    `case.inputs['atmosphere']['profile']['kz'] = KZ`")
            df = self.inputs['atmosphere']['profile'].loc[:,['pressure','temperature','kz']].copy()

            obj.set_up_atmosphere(
                temperature = self.inputs['atmosphere']['profile']['temperature'].values,
                pressure = self.inputs['atmosphere']['profile']['pressure'].values,
                kzz = self.inputs['atmosphere']['profile']['kz'].values,
                mmw = mmw,
                gravity = self.inputs['planet']['gravity'], #convert from m/s^2 to cm/s^2 for nimbus
                species = condensates,
                deep_mmr = gas_mmr, #future work make this pull from virga gas_mmr
                metalicity = mh, #relative to solar
            )
            obj.set_up_solver()

            # compute the cloud structure
            ds = obj.compute(typ='full')

            df_cld = obj.picaso_formater(ds_prev=ds)

            df_cld = df_cld.sort_values(['pressure', 'wavenumber']).reset_index(drop=True)
            pressure = np.sort(df_cld['pressure'].unique())
            wavenumber = np.sort(df_cld['wavenumber'].unique())
            opd = df_cld['opd'].values.reshape(len(pressure), len(wavenumber))
            w0 = df_cld['w0'].values.reshape(len(pressure), len(wavenumber))
            g0 = df_cld['g0'].values.reshape(len(pressure), len(wavenumber))

            # format to be similar to virga output so that climate can use the same cloud workflow
            out = {}
            out['opd_per_layer'] = opd
            out['single_scattering'] = w0
            out['asymmetry'] = g0
            out['pressure'] = pressure
            out['wave'] = 1e4 / wavenumber

            #only pass through clouds 1d if clouds are one dimension
            self.clouds(df=df_cld,**clouds_kwargs)
            return out
    
    def approx(self,single_phase='TTHG_ray',multi_phase='N=2',delta_eddington=True,
        raman='pollack',tthg_frac=[1,-1,2], tthg_back=-0.5, tthg_forward=1,
        p_reference=1, rt_method='toon', stream=2, toon_coefficients="quadrature",
        single_form='explicit', calculate_fluxes='off', 
        w_single_form='TTHG', w_multi_form='TTHG', psingle_form='TTHG', 
        w_single_rayleigh = 'on', w_multi_rayleigh='on', psingle_rayleigh='on', 
        get_lvl_flux = False, integrated_energy = False):
        """
        This function REsets all the default approximations in the code from what is in config file.
        This means that it will rewrite what is specified via config file defaults.
        It transforms the string specificatons
        into a number so that they can be used in numba nopython routines. 

        To see the `str` cases such as `TTHG_ray` users see all the options by using the function `justdoit.single_phase_options`
        or `justdoit.multi_phase_options`, etc. 

        single_phase : str 
            Single scattering phase function approximation 
        multi_phase : str 
            Multiple scattering phase function approximation 
        delta_eddington : bool 
            Turns delta-eddington on and off. It is used by reflected light (toon and SH) and by
            SH thermal emission (delta-M scaling, following CDISORT). Toon thermal emission never
            uses it (following the EGP code), and neither does transmission. This toon/SH
            difference in thermal emission is a legacy choice, not one based on any test, and
            still needs to be looked into.
        raman : str 
            Uses various versions of raman scattering
            default is to use the pollack approximation. Raman only affects reflected light,
            never thermal emission
        tthg_frac : list 
            Functional of forward to back scattering with the form of polynomial :
            tthg_frac[0] + tthg_frac[1]*g_b^tthg_frac[2]
            See eqn. 6 in picaso paper 
        tthg_back : float 
            Back scattering asymmetry factor gf = g_bar*tthg_back
        tthg_forward : float 
            Forward scattering asymmetry factor gb = g_bar * tthg_forward 
        p_reference : float 
            Reference pressure (bars) This is an arbitrary pressure that 
            corresponds do the user's input of radius. Usually something "at depth"
            around 1-10 bars. 
        method : str
            Toon ('toon') or spherical harmonics ('SH'). 
        stream : int 
            Two stream or four stream (options are 2 or 4). For 4 stream need to set method='SH'
        toon_coefficients: str
            Decide whether to use Quadrature ("quadrature") or Eddington ("eddington") schemes
            to define Toon coefficients in two-stream approximation (see Table 1 in Toon et al 1989)
        single_form : str 
            form of the phase function can either be written as an 'explicit' henyey greinstein 
            or it can be written as a 'legendre' expansion. Default is 'explicit'
        w_single_form : str 
            Single scattering phase function approximation for SH
        w_multi_form : str 
            Multiple scattering phase function approximation for SH
        psingle_form : str 
            Scattering phase function approximation for psingle in SH
        w_single_rayleigh : str 
            Toggle rayleigh scattering on/off for single scattering in SH
        w_multi_rayleigh : str 
            Toggle rayleigh scattering on/off for multi scattering in SH
        psingle_rayleigh : str 
            Toggle rayleigh scattering on/off for psingle in SH
        calculate_fluxes : str 
            Deprecated. 'on' is the same as get_lvl_flux=True, which works for both 'toon' and 'SH'.
        get_lvl_flux : bool
            Default is False. If True, spectrum() also returns the upward and downward fluxes at
            every level (flux_plus, flux_minus) and layer midpoint (flux_plus_mdpt, flux_minus_mdpt)
            in the full output under full_output['level']['thermal_fluxes'] and
            full_output['level']['reflected_fluxes'], each with one row per level and one column
            per wavenumber. This only adds outputs; the spectrum itself is unchanged. It costs
            extra time and memory, which is why it is off by default.
        integrated_energy : bool
            Default is False. Controls the units of the level fluxes and the stellar flux. If False,
            level fluxes are monochromatic, in the same units as the spectrum. If True, every
            level-flux value is the energy in its wavenumber bin (erg/cm^2/s), so summing over
            wavenumber gives the total flux at each level, as needed for an energy budget: thermal
            level fluxes use the blackbody integrated over each bin, and star() integrates the
            stellar flux over each bin. To reproduce the climate code's energy balance, also use
            the same opacities and raman='none' (the climate code turns Raman scattering off).
            For climate calculations (inputs(climate=True)) get_lvl_flux and integrated_energy
            are always True.
        """
        if calculate_fluxes == 'on':
            warnings.warn("approx(calculate_fluxes='on') is deprecated: SH level fluxes now come from "
                "get_lvl_flux=True, the same as for Toon. Setting get_lvl_flux=True.", DeprecationWarning)
            get_lvl_flux = True
        #climate always needs level fluxes as energies integrated over each wavenumber bin
        if 'climate' in self.inputs['calculation']:
            get_lvl_flux, integrated_energy = True, True
        self.inputs['approx']['get_lvl_flux'] = get_lvl_flux
        self.inputs['approx']['integrated_energy'] = integrated_energy

        self.inputs['approx']['rt_method'] = rt_method

        #common to any RT code
        if rt_method == 'toon':
                self.inputs['approx']['rt_params']['common']['stream'] = 2 # having method="Toon" and stream=4 messes up delta-eddington stuff
        else:
                self.inputs['approx']['rt_params']['common']['stream'] = stream

        self.inputs['approx']['rt_params']['common']['delta_eddington'] = delta_eddington
        self.inputs['approx']['rt_params']['common']['raman'] =  raman_options().index(raman)
        if isinstance(tthg_frac, (list, np.ndarray)):
            if len(tthg_frac) == 3:
                self.inputs['approx']['rt_params']['common']['TTHG_params']['fraction'] = tthg_frac
            else:
                raise Exception('tthg_frac should be of length=3 so that : tthg_frac[0] + tthg_frac[1]*g_b^tthg_frac[2]')
        else: 
            raise Exception('tthg_frac should be a list or ndarray of length=3')

        self.inputs['approx']['rt_params']['common']['TTHG_params']['constant_back'] = tthg_back
        self.inputs['approx']['rt_params']['common']['TTHG_params']['constant_forward']=tthg_forward

        #unique to toon 
        #eddington or quradrature
        self.inputs['approx']['rt_params']['toon']['toon_coefficients'] = toon_phase_coefficients(printout=False).index(toon_coefficients)
        self.inputs['approx']['rt_params']['toon']['multi_phase'] = multi_phase_options(printout=False).index(multi_phase)
        self.inputs['approx']['rt_params']['toon']['single_phase'] = single_phase_options(printout=False).index(single_phase)
        
        #unique to SH
        self.inputs['approx']['rt_params']['SH']['single_form'] = SH_psingle_form_options(printout=False).index(single_form)
        self.inputs['approx']['rt_params']['SH']['w_single_form'] = SH_scattering_options(printout=False).index(w_single_form)
        self.inputs['approx']['rt_params']['SH']['w_multi_form'] = SH_scattering_options(printout=False).index(w_multi_form)
        self.inputs['approx']['rt_params']['SH']['psingle_form'] = SH_scattering_options(printout=False).index(psingle_form)
        self.inputs['approx']['rt_params']['SH']['w_single_rayleigh'] = SH_rayleigh_options(printout=False).index(w_single_rayleigh)
        self.inputs['approx']['rt_params']['SH']['w_multi_rayleigh'] = SH_rayleigh_options(printout=False).index(w_multi_rayleigh)
        self.inputs['approx']['rt_params']['SH']['psingle_rayleigh'] = SH_rayleigh_options(printout=False).index(psingle_rayleigh)
        self.inputs['approx']['rt_params']['SH']['calculate_fluxes'] = SH_calculate_fluxes_options(printout=False).index(calculate_fluxes)

        self.inputs['approx']['p_reference']= p_reference
        

    @cite('10.3847/1538-4357/ac658c', feature='Phase curves')
    def phase_curve(self, opacityclass,  full_output=False, 
        plot_opacity= False,n_cpu =1,verbose=True ): 
        """
        Run phase curve 
        Parameters
        -----------
        opacityclass : class
            Opacity class from `justdoit.opannection`
        full_output : bool 
            (Optional) Default = False. Returns atmosphere class, which enables several 
            plotting capabilities. 
        n_cpu : int 
            (Optional) Default = 1 (no parallelization). Number of cpu to parallelize calculation.
        """
        self.inputs.setdefault('references', {})['picaso.justdoit.inputs.phase_curve'] = True
        phases = self.inputs['phase_angle']
        calculation = self.inputs['disco']['calculation']
        all_geom = self.inputs['disco']
        #print("all_geom", all_geom)
        all_profiles = self.inputs['atmosphere']['profile']
        all_cld_profiles = self.inputs['clouds']['profile']

        def run_phases(iphase):
            self.inputs['phase_angle'] = iphase[1]
            self.inputs['atmosphere']['profile'] = all_profiles.isel(phase=iphase[0])

            if verbose: print("Currently computing Phase", iphase)

            self.inputs['disco'] = all_geom[iphase[1]]
            if not isinstance(all_cld_profiles, type(None)):
                self.inputs['clouds']['profile'] = all_cld_profiles.isel(phase=iphase[0])
            out = self.spectrum(opacityclass,calculation=calculation,dimension='3d',full_output=full_output)
            return out
        
        results = Parallel(n_jobs=n_cpu)(delayed(run_phases)(iphase) for iphase in enumerate(phases))
        
        #return dict such that each key is a different phase 
        return {iphase:results[i] for i,iphase in enumerate(phases)}

    @cite('10.1088/0004-637X/724/1/189', feature='Bond albedo')
    def bond_albedo(self, opacityclass, n_phase=12, phase_grid=None, num_gangle=8,
        num_tangle=8, n_cpu=1, verbose=False):
        """
        Compute the Bond albedo of a 1D atmosphere, including the phase integral.

        The ``flux_weighted_geometric_albedo`` returned by `spectrum` (formerly
        ``bond_albedo``) is the stellar-flux-weighted albedo at the requested phase (Batalha et al. 2019, eq. 18), which assumes a phase integral
        q = 1. This function computes reflected-light spectra at several phases and
        follows Cahoy et al. 2010 (ApJ 724, 189):

            q(lambda)   = 2 int_0^pi Phi(lambda, alpha) sin(alpha) d(alpha)   (Eq. 4)
            A_s(lambda) = q(lambda) A_g(lambda)                               (Eq. 5)
            A_B         = int A_s F_star d(lambda) / int F_star d(lambda)     (Eq. 6)

        For reference, a Lambert sphere has q = 3/2 and a Rayleigh phase function has
        q = 4/3 (Cahoy et al. 2010, Sec. 4.4).

        Costs ``n_phase + 1`` reflected-light calculations (``len(phase_grid)`` if a grid
        is given). Set up the case as for `spectrum` first. The case's own
        ``phase_angle`` settings are not changed.

        Parameters
        ----------
        opacityclass : class
            Opacity class from `justdoit.opannection`
        n_phase : int
            (Optional) Default = 12. Number of Gauss-Legendre nodes in cos(phase); see
            `disco.get_phase_quadrature`. Ignored if ``phase_grid`` is given.
        phase_grid : array
            (Optional) Default = None. Phase angles in radians, 0 <= phase < pi, including 0.
            Integrated with the trapezoid rule instead of Gauss-Legendre.
        num_gangle : int
            (Optional) Default = 8. Gauss angles per phase, see `phase_angle`.
        num_tangle : int
            (Optional) Default = 8. Chebyshev angles per phase, see `phase_angle`.
        n_cpu : int
            (Optional) Default = 1. Number of CPUs to parallelize over phases. Each
            process holds its own copy of the case, so memory grows with ``n_cpu``.
        verbose : bool
            (Optional) Default = False. Print each phase as it is computed.

        Returns
        -------
        dict
            ``bond_albedo`` (float), ``spherical_albedo``, ``phase_integral`` and
            ``geometric_albedo`` (arrays on ``wavenumber``), ``phase_integral_flux_weighted``
            (A_B over the flux-weighted A_g), ``phase_grid`` and ``weights`` used,
            ``albedo_by_phase`` (nphase x nwno) and ``method`` ('gauss' or 'trapezoid').

        Examples
        --------
        >>out = case.bond_albedo(opa, n_phase=12)
        >>out['bond_albedo']
        """
        self.inputs.setdefault('references', {})['picaso.justdoit.inputs.bond_albedo'] = True
        #a Bond albedo needs an illuminating star
        if 'nostar' in str(self.inputs['star'].get('database', 'nostar')):
            raise Exception('bond_albedo requires a star. Set one with the `star` function.')

        #choose the phases to integrate over
        if phase_grid is None:
            method = 'gauss'
            phases, weights = get_phase_quadrature(n_phase)
        else:
            method = 'trapezoid'
            phases = np.sort(np.asarray(phase_grid, dtype=float))
            weights = None
            if (phases.min() < 0) or (phases.max() >= np.pi):
                raise Exception('phase_grid must be in radians with 0 <= phase < pi')
            if not np.any(np.isclose(phases, 0.0)):
                raise Exception('phase_grid must include 0 so the geometric albedo is defined')

        #Gauss nodes exclude zero phase, so add it to get the geometric albedo
        if method == 'gauss':
            phases_to_compute = np.concatenate([[0.0], phases])
        else:
            phases_to_compute = phases

        def compute_albedo_at_phase(phase):
            #work on a copy so the user's phase_angle/disco settings are not changed
            if verbose: print('Computing reflected light at phase', np.degrees(phase), 'deg')
            case_at_phase = copy.deepcopy(self)
            case_at_phase.phase_angle(phase, num_gangle=num_gangle, num_tangle=num_tangle)
            spectrum_out = case_at_phase.spectrum(opacityclass, calculation='reflected')
            return spectrum_out['wavenumber'], spectrum_out['albedo']

        spectra_by_phase = Parallel(n_jobs=n_cpu)(
            delayed(compute_albedo_at_phase)(phase) for phase in phases_to_compute)
        wno = np.asarray(spectra_by_phase[0][0])
        albedo_all_phases = np.array([albedo for _, albedo in spectra_by_phase])

        #first computed phase is always 0, i.e. the geometric albedo
        geometric_albedo = albedo_all_phases[0]
        if method == 'gauss':
            albedo_by_phase = albedo_all_phases[1:]
        else:
            albedo_by_phase = albedo_all_phases

        #spherical albedo and phase integral, Cahoy et al. 2010 Eqs. 4-5
        spherical_albedo, phase_integral_spectrum = _phase_integral(
            phases, albedo_by_phase, geometric_albedo=geometric_albedo, weights=weights)

        #Bond albedo, Cahoy et al. 2010 Eq. 6
        stellar_flux = np.asarray(self.inputs['star']['flux'])
        bond_albedo_value = _flux_weighted_albedo(wno, spherical_albedo, stellar_flux)

        #ratio to the q=1 value (spectrum()['flux_weighted_geometric_albedo'] at zero phase)
        #is an effective q
        flux_weighted_geometric_albedo = _flux_weighted_albedo(wno, geometric_albedo, stellar_flux)
        if flux_weighted_geometric_albedo > 0:
            effective_phase_integral = bond_albedo_value / flux_weighted_geometric_albedo
        else:
            effective_phase_integral = np.nan

        return {'bond_albedo': bond_albedo_value,
                'spherical_albedo': spherical_albedo,
                'phase_integral': phase_integral_spectrum,
                'phase_integral_flux_weighted': effective_phase_integral,
                'geometric_albedo': geometric_albedo,
                'wavenumber': wno,
                'phase_grid': phases,
                'weights': weights,
                'albedo_by_phase': albedo_by_phase,
                'method': method}

    def spectrum(self, opacityclass, calculation='reflected', dimension = '1d',  full_output=False, 
        plot_opacity= False, as_dict=True):
        """Run Spectrum
        Parameters
        -----------
        opacityclass : class
            Opacity class from `justdoit.opannection`
        calculation : str
            Either 'reflected' or 'thermal' for reflected light or thermal emission. 
            If running a brown dwarf, this will automatically default to thermal    
        dimension : str 
            (Optional) Dimensions of the calculation. Default = '1d'. But '3d' is also accepted. 
            In order to run '3d' calculations, user must build 3d input (see tutorials)
        full_output : bool 
            (Optional) Default = False. Returns atmosphere class, which enables several 
            plotting capabilities. 
        plot_opacity : bool 
            (Optional) Default = False, Creates pop up of the weighted opacity
        as_dict : bool 
            (Optional) Default = True. If true, returns a condensed dictionary to the user. 
            If false, returns the atmosphere class, which can be used for debugging. 
            The class is clunky to navigate so if you are consiering navigating through this, ping one of the 
            developers. 

        Notes
        -----
        For reflected light, the returned ``flux_weighted_geometric_albedo`` is the
        stellar-flux-weighted albedo at the requested phase angle (Batalha et al. 2019,
        eq. 18). It assumes a phase integral q = 1, so it is not the true Bond albedo. Use
        `inputs.bond_albedo` to compute the Bond albedo including the phase integral.
        (This key was called ``bond_albedo`` in earlier versions of PICASO.)
        """
        #CHECKS 

        #if there is not star, the only picaso option to run is thermal emission
        try: 
            if self.inputs['star']['radius'] == 'nostar':
                calculation = 'thermal' 
        except KeyError: 
            pass

        #make sure phase angle has been run for reflected light
        try: 
            #phase angles dont need to be specified for thermal emission or transmission
            phase = self.inputs['phase_angle']
        except KeyError: 
            if 'reflected' not in calculation:
                self.phase_angle(0)
                phase = self.inputs['phase_angle']
            else: 
                raise Exception("Phase angle not specified. It is needed for reflected light. Please run the jdi.inputs().phase_angle() routine.")
        
        #make sure no one is running a nonzero phase with thermal emission in 1d
        if ((phase != 0) & ('thermal' in calculation) & (dimension=='1d')):
            raise Exception("Non-zero phase is not an option for this type of calculation. This includes a thermal calculation in 1 dimensions.  Unlike reflected light, thermal flux emanates from the planet in all directions regardless of phase. Thermal phase curves are computed by rotating 3D temperature maps, which can be done in PICASO using the 3d functionality.")
        
        #I don't make people add this as an input so adding a default here if it hasnt
        #been run 
        try:
            a = self.inputs['surface_reflect']
        except KeyError:
            if self.inputs.get('hard_surface',0)==1: 
                raise Exception('The user is requesting a hard_surface boundary condition but the surface reflectivity has not been set by the function surface_reflect')
            else: 
                self.inputs['surface_reflect'] = np.zeros(opacityclass.nwno)
                self.inputs['hard_surface'] = 0 

            
        return picaso(self, opacityclass,dimension=dimension,calculation=calculation,
            full_output=full_output, plot_opacity=plot_opacity, as_dict=as_dict)

    def effective_temp(self, teff=None):
        """Same as T_eff with different notation


        Parameters
        ----------
        teff : float 
            (Optional) Effective temperature of Planet
        """
        return self.T_eff(teff)

    def T_eff(self, Teff=None):
        """
        Get Teff for climate run 

        Parameters
        ----------
        T_eff : float 
            (Optional) Effective temperature of Planet
        
        """
        if Teff is not None:
            self.inputs['planet']['T_eff'] = Teff
        else :
            self.inputs['planet']['T_eff'] = 0
    
    def _climate_summary(self, diseq_chem, cloudy, moist, rfacv):
        """Short 'label: value' descriptions of a climate run, for the header of its progress printout."""
        planet = self.inputs['planet']
        pressure = self.inputs['climate']['pressure']
        chem_params = self.inputs['approx']['chem_params']
        options = [name for name in ('quench', 'cold_trap', 'vol_rainout', 'no_ph3') if chem_params.get(name, False)]
        chemistry = self.inputs['approx'].get('chem_method') or 'fixed by the preweighted ck table'
        if diseq_chem:
            chemistry += ' (disequilibrium)'
        if options:
            chemistry += ' + ' + ', '.join(options)
        return [f"{'irradiated' if rfacv else 'not irradiated'}",
                f"Teff {planet['T_eff']:g} K",
                f"gravity {planet['gravity']*0.01:g} m/s2",
                f"{len(pressure)} levels, {np.min(pressure):.2g}-{np.max(pressure):.3g} bar",
                f"chemistry: {chemistry}",
                f"clouds: {self._cloud_label(cloudy) or 'no'}",
                f"moist adiabat: {'yes' if moist else 'no'}"]

    def _cloud_label(self, cloudy):
        """'virga' or 'nimbus' for a self-consistent cloud, 'fixed' for a cloud added with clouds(), else None."""
        if cloudy:
            return self.inputs['climate'].get('cld_model', 'virga')
        return 'fixed' if self._fixed_cloud(cloudy) else None

    def _fixed_cloud(self, cloudy):
        """True if climate() should hold a cloud fixed: one was added with clouds() and virga() was not set up."""
        return (not cloudy) and (not isinstance(self.inputs['clouds'].get('profile'), type(None)))

    def _check_fixed_cloud(self, pressure):
        """
        A fixed cloud has one row per (layer, wavenumber) of the climate pressure grid. Raises an
        error if it was made for a different grid (e.g. clouds() was called before inputs_climate()).
        """
        df = self.inputs['clouds']['profile']
        nlayer = len(pressure) - 1
        nwave = len(self.inputs['clouds']['wavenumber'])
        fix = 'Call clouds() after inputs_climate() so the cloud is made on the climate pressure grid.'
        if len(df) != nlayer*nwave:
            raise Exception(f'The fixed cloud has {len(df)} rows but the climate grid needs {nlayer} layers x {nwave} wavenumbers. {fix}')
        if 'pressure' in df.keys():
            #cloud layers should line up with the climate layers to within half a layer
            log_layer = np.log10(np.sqrt(pressure[1:]*pressure[:-1]))
            log_cld = np.log10(np.sort(df['pressure'].unique()))
            if (len(log_cld) != nlayer) or np.any(np.abs(log_cld - np.sort(log_layer)) > 0.5*np.min(np.abs(np.diff(log_layer)))):
                raise Exception(f'The pressures of the fixed cloud do not match the climate pressure layers. {fix}')

    def interpret_run(self):
        print('SUMMARY')
        print('-------')
        cloudy = self.inputs['climate'].get('cloudy',False)
        print('Clouds:', self._cloud_label(cloudy) or False)
        for i,j in self.inputs['approx']['chem_params'].items(): print(i,j)
        print('Moist Adiabat:', self.inputs['climate']['moistgrad'])

        if self.inputs['approx']['chem_params'].get('quench',True):
            kzz = self.inputs['atmosphere']['kzz'].get('constant_kzz',False)
            if isinstance(kzz,bool) :
                kzz = 'Self Consistent Treatment' 
            print('Kzz for chem:',kzz )
    
        return 
    
    def inputs_climate(self, temp_guess= None, pressure= None, rfaci = 1,
        rcb_guess = None,  rfacv = None, moistgrad = False        ):
        """
        Get Inputs for Climate run

        Parameters
        ----------
        temp_guess : array 
            Guess T(P) profile to begin with
        pressure : array
            Pressure Grid for climate code (this wont change on the fly)
        rfaci : float
            Default=1, Fractional contribution of thermal light in net flux
            Usually this is kept at one and then the redistribution is controlled 
            via rfacv
        rcb_guess : int
            Layer index of the initial Radiative-Convective Boundary (RCB) guess (replaces nstr input list)
        rfacv : float
            Fractional contribution of reflected light in net flux.
            =0 for no stellar irradition, 
            =0.5 for full day-night heat redistribution
            =1 for dayside
        moistgrad: bool
            Moist adiabatic gradient option
        """
        if self.inputs['planet']['T_eff'] == 0.0:
            raise Exception('Need to specify Teff with jdi.input for climate run')
        if self.inputs['planet']['gravity'] == 0.0:
            raise Exception('Need to specify gravity with jdi.input for climate run')
        temp_guess = temp_guess.copy()
        pressure = pressure.copy()
        self.inputs['climate']['guess_temp'] = temp_guess
        self.inputs['climate']['pressure'] = pressure
        # Define nstr here based on rcb_guess instead of user input
        #     NSTR vector describes state of the atmosphere:
        #     0   is top layer [0]
        #     1   is top layer of top convective region
        #     2   is bottom layer of top convective region
        #     3   is top layer of lower radiative region
        #     4   is top layer of lower convective region
        #     5   is bottom layer of lower convective region [nlayer-1]
        nstr = [0, rcb_guess, len(pressure)-2, 0, 0, 0]
        self.inputs['climate']['nstr'] = nstr
        self.inputs['climate']['nofczns'] = 1 #hard coded to start with 1 but allows to solve for 2 (keeping it this way to more easily implement additional convective zones in future)
        self.inputs['climate']['rfacv'] = rfacv
        self.inputs['climate']['rfaci'] = rfaci
        self.inputs['climate']['moistgrad'] = moistgrad

        self.add_pt(temp_guess, pressure)

    def photochem_init(self):
        """called in chemistry handler 
        """
        photochem_TOA_pressure = self.inputs['atmosphere']['photochem_init_args']['TOA_pressure']
        mass= self.inputs['planet']['mass']
        if np.isnan(mass): raise Exception('Photochem run is being requested but mass and radius were not supplied through gravity function')
        radius= self.inputs['planet']['radius']
        if np.isnan(radius): raise Exception('Photochem run is being requested but mass and radius were not supplied through gravity function')
        
        self.inputs['atmosphere']['photochem_init_args']["planet_mass"] =mass
        self.inputs['atmosphere']['photochem_init_args']["planet_radius"] = radius
        #this was just for picaso
        self.inputs['atmosphere']['photochem_init_args'].pop('TOA_pressure')
        photochem_init_args = self.inputs['atmosphere']['photochem_init_args']
        # Import and initialize the photochemical code.
        from .photochem import EvoAtmosphereGasGiantPicaso
        pc = EvoAtmosphereGasGiantPicaso(**photochem_init_args)
        pc.gdat.TOA_pressure_avg = photochem_TOA_pressure
        self.inputs['climate']['pc'] = pc

    def energy_injection(self, inject_energy = False, total_energy_injection = 0, press_max_energy = 1,
                        injection_scalehight= 1, inject_beam = False, beam_profile = 0):
        """
        Get Inputs for Energy Injection

        Parameters
        ----------
        inject_energy : bool
            If True, will inject energy into the atmosphere
        total_energy_injection : float
            Total energy injection in ergs/cm^2/s (energy injection for chapman function)
        press_max_energy : float
            Pressure for maximum energy injection in bars (for chapman function)
        injection_scaleheight : float
            Scale height ratio for energy injection (for chapman function)
        inject_beam : bool
            If True, will inject energy beam, this is meant for numerical profile input. Otherwise, will need inputs for chapman function
        beam_profile : array
            Beam profile (numerical) for energy injection (inject_beam must = True for this to be used)
        
        """

        self.inputs['climate']['inject_energy'] = inject_energy
        self.inputs['climate']['total_energy_injection'] = total_energy_injection
        self.inputs['climate']['press_max_energy'] = press_max_energy
        self.inputs['climate']['injection_scaleheight'] = injection_scalehight
        self.inputs['climate']['inject_beam'] = inject_beam
        self.inputs['climate']['beam_profile'] = beam_profile
    
    @cite('10.3847/1538-4357/ac9f48', '10.3847/1538-4357/ae47ff', '10.1006/icar.1998.6071', feature='Climate')
    def climate(self, opacityclass, save_all_profiles = False, with_spec=False,
        save_all_kzz = False, diseq_chem = False, self_consistent_kzz =True
        ,verbose=True, damping=False, watch=None):#,
        #chemeq_first=True
        """
        Top Function to run the Climate Model

        Parameters
        -----------
        opacityclass : class
            Opacity class from `justdoit.opannection`
        save_all_profiles : bool or str
            If you want to save and return all iterations in the T(P) profile, True/False.
            If str, specifies a path to which all iterations are written as an HDF5 file.
        with_spec : bool 
            Runs picaso spectrum at the end to get the full converged outputs, Default=False
        save_all_kzz : bool
            If you want to save and return all iterations in the kzz profile,True/False. 
            Note that if your calculation does not need a kzz profile at all, 
            this will still compute it and return to you. Those this seems silly it 
            is designed for folks coupling PICASO runs to other codes that need kzz 
            as input (e.g., other cloud codes etc.) and this way they can get the kzz profile
            without having to run a separate PICASO run.
        diseq_chem : bool
            If you want to run `on-the-fly' mixing (takes longer),True/False
        self_consistent_kzz : bool
            If you want to run MLT in convective zones and Moses in the radiative zones.
            When a kzz profile is computed (clouds, diseq_chem or save_all_kzz), the
            converged kzz is returned as the `kz` column of `ptchem_df` (cm2/s).
        verbose : bool or int
            Progress printout (see the climate tutorials for how to read it).
            False/0 = silent, True/1 = one line per outer iteration of each stage,
            2 = also every Newton step and the chemistry/kzz/cloud update messages.
        watch : None, str, callable, or list
            (Optional) Follow the convergence while it runs. None (default) = off, at no cost.
            'plot' = live figure of the T(P) profile and its convergence (in a notebook it
            redraws in place); a path ending in '.jsonl' = one JSON event per line, which can be
            followed from another terminal (`tail -f`) or read with climate_log.read_climate_log;
            a callable = called with each event dict (see picaso.climate_log).
        damping : bool
            (Optional) Only used when diseq_chem=True. If True, under-relax the
            temperature update in the coupled temperature<->photochem iteration
            (blend the new iterate 50/50 with the previous one). This damps
            period-2 limit cycles that can otherwise prevent convergence. Has no
            effect on chemical-equilibrium runs. Default False.
        """
        self.inputs.setdefault('references', {})['picaso.justdoit.inputs.climate'] = True
        if diseq_chem:
            self.inputs['references']['picaso.climate.update_quench_levels'] = True
        if getattr(getattr(opacityclass, 'get_opacities', None), '__name__', '') == 'get_opacities_deq_onfly':
            self.inputs['references']['picaso.optics.RetrieveCKs.mix_my_opacities_gasesfly'] = True
        #save to user
        all_out = {}
        
        #get necessary parameters from opacity ck-tables 
        wno = opacityclass.wno
        delta_wno = opacityclass.delta_wno
        nwno = opacityclass.nwno
        min_temp = min(opacityclass.temps)
        max_temp = max(opacityclass.temps)

        #we will extend the black body grid 30% beyond the min and max temp of the 
        #opacity grid just to be safe with the spline
        Teff = self.inputs['planet']['T_eff']
        extension = 0.3 
        #add threshold for tmin for convergence *JM
        if Teff > 300:
            tmin = min_temp*(1-extension)
        else:
            tmin = 10

        if Teff > 1600:
            tmax = 10000
        else:
            tmax = max_temp*(1+extension)

        Opagrid = namedtuple('Opagrid',['nwno','delta_wno','wno','ngauss','gauss_wts','tmin','tmax'])
        Opagrid = Opagrid(nwno, delta_wno, wno, opacityclass.ngauss,opacityclass.gauss_wts,tmin,tmax)

        nofczns = self.inputs['climate']['nofczns']
        nstr= self.inputs['climate']['nstr']

        rfaci= self.inputs['climate']['rfaci']
        
        #turn off stellar radiation if user has run "setup_nostar() function"
        if 'nostar' in self.inputs['star']['database']:
            rfacv=0.0 
            F0PI = np.zeros(nwno) + 1.0
            opacityclass.relative_flux=F0PI
            self.inputs['star']['relative_flux']=F0PI
        else:
            rfacv = self.inputs['climate']['rfacv']
            F0PI = self.inputs['star']['relative_flux']#opacityclass.relative_flux 

        #turn off reflected light permanently for all these runs if rfacv=0 
        if rfacv==0:compute_reflected=False
        else:compute_reflected=True
        compute_thermal = True #always true 
        #climate uses the Toon level fluxes (climate.get_fluxes): thermal always, reflected when irradiated
        self.inputs['references']['picaso.fluxes.get_thermal_1d'] = True
        if compute_reflected:
            self.inputs['references']['picaso.fluxes.get_reflected_1d'] = True

        all_profiles= []
        all_opd = []
        if save_all_profiles:
            save_profile = 1
        else :
            save_profile = 0

        #initial guess 
        pressure = self.inputs['climate']['pressure']
        TEMP1 = self.inputs['climate']['guess_temp']
        
        all_profiles=np.append(all_profiles,TEMP1)
        all_opd = np.append(all_opd,np.zeros(len(TEMP1)-1)) # just so the opd tracking matches the profile
        

        #adiabat info 
        t_table = self.inputs['climate']['t_table']
        p_table = self.inputs['climate']['p_table']
        grad = self.inputs['climate']['grad']
        cp = self.inputs['climate']['cp']
        moist = self.inputs['climate']['moistgrad']
        AdiabatBundle = namedtuple('AdiabatBundle', ['t_table', 'p_table', 'grad','cp'])
        AdiabatBundle = AdiabatBundle(t_table,p_table,grad,cp)

        # energy injection info
        try:
            inject_energy = self.inputs['climate']['inject_energy']
            inject_beam = self.inputs['climate']['inject_beam']
        except KeyError:
            inject_energy = False
            inject_beam = False

        if inject_energy == True:
        ## rest of these comments can be cleaned up later
        # for beam profile energy injection (numerical profiles) 
            # if inject_beam == True:
            #     beam_profile = self.inputs['climate']['beam_profile']
            #     if len(beam_profile) != len(pressure):
            #         raise Exception('Beam profile must on the same pressure grid as the climate profile')
                # wave_in = 0
                # pm = 1
                # hratio = 1
            # for chapman function energy injection.
            # else:

            #total input energy in erg/cm^2/s
            wave_in = self.inputs['climate']['total_energy_injection']
            #pressure of maximum energy injection
            pm = self.inputs['climate']['press_max_energy']
            #scale height ratio of energy injection
            hratio = self.inputs['climate']['injection_scaleheight']
            beam_profile = self.inputs['climate']['beam_profile']
            if inject_beam == True:
                if len(beam_profile) != len(pressure):
                    raise Exception('Beam profile must on the same pressure grid as the climate profile')
        else:
            wave_in = 0
            pm = 1
            hratio = 1
            beam_profile = 0
        
        InjectionBundle = namedtuple('InjectionBundle', ['inject_energy','inject_beam','wave_in', 'pm', 'hratio', 'beam_profile'])
        InjectionBundle = InjectionBundle(inject_energy, inject_beam, wave_in, pm, hratio, beam_profile)


        grav = 0.01*self.inputs['planet']['gravity'] # cgs to si
        #logmh = self.inputs['atmosphere'].get('mh',None)
        #logmh = float(logmh) if logmh is not None else 0
        #mh = 10**logmh

        col_den = 1e6*(pressure[1:] -pressure[:-1] ) / (grav/0.01) # cgs g/cm^2
        nlevel = len(pressure)
        tidal = tidal_flux(Teff, nlevel, pressure, col_den, InjectionBundle)
        if inject_energy: 
            if verbose: 
                print("Tidal Injection is Turned on. This is your new energy profile. Pressure, tidal (erg/cm3)/s:")
                for i in range(nlevel):
                    print(pressure[i],tidal[i])
        # old tidal flux calculation without energy injection function
        # tidal = np.zeros_like(pressure) - SIGMA_SB *(Teff**4)

        # cloud inputs
        cloudy = self.inputs['climate'].get('cloudy',False)
        #a cloud added with clouds() (and not virga()) is a fixed cloud: its opacity is included at
        #every step but it is not recomputed as the T(P) profile changes
        fixed_cloud = self._fixed_cloud(cloudy)
        if fixed_cloud: self._check_fixed_cloud(pressure)

        #kzz treatment ? lets store a constant kz profile if it exists 
        #DO I NEED A KZZ? 
        need_kzz = cloudy or diseq_chem or save_all_kzz
        if need_kzz: 
            #lets initiative a separate place to store this 
            self.inputs['atmosphere']['kzz']={}

            if not self_consistent_kzz:
                kzz = self.inputs['atmosphere']['profile'].get('kz',False)
                if isinstance(kzz, bool):
                    raise Exception("""self_consistent_kzz=False but no kzz profile was supplised. Please add to self.inputs['atmosphere']['profile'] """)
                else: 
                    self.inputs['atmosphere']['kzz']['constant_kzz'] = kzz.values
            else: 
                    self.inputs['atmosphere']['kzz']['sc_kzz'] = 0 #placeholder


        #virga inputs 
        virga_kwargs = self.inputs['climate'].get('virga_kwargs',{})
        nimbus_kwargs = self.inputs['climate'].get('nimbus_kwargs',{})
        cloud_kwargs = self.inputs['climate'].get('cloud_kwargs',{})
        cld_model = self.inputs['climate'].get('cld_model','virga')
        
        #now these are in virga kwargs!!! 
        #do_holes = self.inputs['climate']['do_holes']
        #fhole = self.inputs['climate']['fhole']
        #fthin_cld = self.inputs['climate']['fthin_cld']

        # check the dimensions of the mieff grid  
        if cloudy:
            if cld_model == 'virga':
                mieff_dir = virga_kwargs.get('directory',None)
                if mieff_dir is None:
                    raise Exception('Need to specify directory for cloudy runs via Virga function')
                # get_clouds should reinterpolate so it is okay that this isnt on the same grid but need to get the size
                # check if the mieff file is on 661 grid
                list_mieff_files=[f for f in os.listdir(mieff_dir) if f.endswith('.mieff')]
                assert len(list_mieff_files)>0, 'Did not find any mieff files in the supplied virga directory'
                testfile = list_mieff_files[0]
                miefftest = os.path.join(mieff_dir, testfile)
                with open(miefftest, 'r') as file:
                    nwno_clouds = int(float(file.readline().split()[0]))
            elif cld_model == 'nimbus':
                nwno_clouds = 196
            else:
                raise Exception(f'Unknown cloud model {cld_model}. Supported cloud models are virga and nimbus.')
        else: 
            nwno_clouds = nwno
            #if diseq_chem and not chemeq_first and gridsize != 661:
            #    raise Exception('Mieff grid is not on 661 grid.')
            #raise warning temporarily until I can think of the best way to handle this
            #if diseq_chem and chemeq_first and gridsize == 661:
            #    raise Exception('Currently cannot do chemical equilibrium first for disequilibrium runs with clouds')

        #scattering properties 
        opd_cld_climate = np.zeros(shape=(self.nlevel-1,nwno_clouds,4))
        g0_cld_climate = np.zeros(shape=(self.nlevel-1,nwno_clouds,4))
        w0_cld_climate = np.zeros(shape=(self.nlevel-1,nwno_clouds,4))
        #BUNDLING
        virga_specific =[['virga_'+i,val] for i ,val in virga_kwargs.items() if 'patchy' not in i]
        hole_specific =  [[i,val] for i ,val in cloud_kwargs.items()]
        if not hole_specific:
            hole_specific = [[i,val] for i ,val in virga_kwargs.items() if 'patchy' in i]
        nimbus_specific = [['nimbus_'+i,val] for i ,val in nimbus_kwargs.items()]
        CloudParametersT = namedtuple('CloudParameters',['cloudy', 'model','OPD','G0','W0']
                                      +[i[0] for i in virga_specific]
                                      +[i[0] for i in hole_specific]
                                      +[i[0] for i in nimbus_specific])
        #this adds the cloud params that are always needed plus the virga kwargs, if they are used 
        CloudParameters=CloudParametersT(*([cloudy, cld_model, opd_cld_climate,g0_cld_climate,w0_cld_climate]
                                        +[i[1] for i in virga_specific]
                                        +[i[1] for i in hole_specific]
                                        +[i[1] for i in nimbus_specific]))


        reporter = ClimateReporter(verbose, watch)
        if reporter.on:
            reporter.start(pressure, TEMP1, summary=self._climate_summary(diseq_chem, cloudy, moist, rfacv),
                           n_stages=3 if diseq_chem else 4)
        #the climate functions find the reporter here (climate.climate_reporter)
        self.climate_reporter = reporter
        try:
            if not diseq_chem:#chemeq_first: 
                final_conv_flag, pressure, temp, dtdp, nstr_new, flux_net_ir_final, flux_net_v_final, flux_plus_final,   \
                    chem_out,cld_out,  all_profiles,  all_opd,all_kzz=run_chemeq_climate_workflow(self,
                        nofczns,nstr, #tracks convective zones 
                        TEMP1,pressure, #Atmosphere
                        AdiabatBundle, #t_table, p_table, grad, cp, 
                        opacityclass, grav, 
                        rfaci, rfacv,  tidal, #energy balance 
                        Opagrid, #delta_wno, tmin, tmax, 
                        CloudParameters,#cloudy,cld_species,mh,fsed,beta,param_flag,mieff_dir ,opd_cld_climate,g0_cld_climate,w0_cld_climate, #scattering/cloud properties 
                        save_profile,all_profiles, all_opd,
                        verbose=verbose, moist = moist,
                        save_kzz=save_all_kzz, self_consistent_kzz=self_consistent_kzz)

            if diseq_chem: 
                final_conv_flag, pressure, temp, dtdp, nstr_new, flux_net_ir_final, flux_net_v_final, flux_plus_final,   \
                    chem_out,cld_out,  all_profiles,  all_opd, all_kzz = run_diseq_climate_workflow(self, nofczns, nstr, TEMP1, pressure,
                            AdiabatBundle,opacityclass,
                            grav,
                            rfaci,rfacv,tidal,
                            Opagrid,
                            CloudParameters,
                            save_profile,all_profiles,all_opd,
                            verbose=verbose, moist = moist,
                            save_kzz=save_all_kzz, self_consistent_kzz=self_consistent_kzz, damping=damping)
            reporter.finish(final_conv_flag, temp)
        finally:
            del self.climate_reporter

        #all output to user
        all_out['pressure'] = pressure
        all_out['temperature'] = temp
        #keep the converged self-consistent kzz with the profile so it is saved with the .pt file
        if need_kzz and self_consistent_kzz:
            kz = self.inputs['atmosphere']['kzz'].get('latest_kzz')
            if isinstance(kz, np.ndarray) and len(kz) == len(chem_out):
                if 'kz' in chem_out: chem_out['kz'] = kz
                else: chem_out.insert(2, 'kz', kz)
        all_out['ptchem_df'] = chem_out
        all_out['dtdp'] = dtdp
        all_out['cvz_locs'] = nstr_new
        all_out['flux_ir_attop']=flux_plus_final
        flux_net_final = rfacv * flux_net_v_final + rfaci* flux_net_ir_final + tidal
        #net IR flux can be exactly zero in a layer, the ratio is nan there
        all_out['fnet/fnetir']=np.divide(flux_net_final, flux_net_ir_final,
                                         out=np.full(np.shape(flux_net_final), np.nan),
                                         where=flux_net_ir_final!=0)
        all_out['converged']=final_conv_flag
        all_out['flux_balance']=dict(flux_net_ir=flux_net_ir_final, 
                                    flux_net_v = flux_net_v_final,
                                    tidal=tidal,
                                    rfacv=rfacv,rfaci=rfaci,
                                    flux_net = flux_net_final)


        #put cld output in all_out
        if cloudy:
            df_cld = vj.picaso_format(cld_out['opd_per_layer'],cld_out['single_scattering'],cld_out['asymmetry'], 
                                      pressure = cld_out['pressure'], wavenumber=1e4/cld_out['wave'])
            all_out['cld_df'] = df_cld
            all_out['cloud_output'] = cld_out
            if cld_model == 'virga':
                all_out['virga_output'] = cld_out
            elif cld_model == 'nimbus':
                all_out['nimbus_output'] = cld_out
            #all_out['cld_output_final'] = df_cld_final
        elif fixed_cloud:
            #the cloud that was held fixed, so it can be saved with the profile
            all_out['cld_df'] = self.inputs['clouds']['profile'].copy()

        if save_all_profiles: 
            all_out['all_profiles'] = all_profiles 
            all_out['all_opd'] = all_opd
        if save_all_profiles or save_all_kzz:
            all_out['all_kzz'] = all_kzz

        if with_spec:
            #these inputs here are just to make sure that we know what we ran as we are directly inputting a dataframe
            self.atmosphere(df=chem_out,exclude_mol=self.inputs['atmosphere']['exclude_mol'],
                                        quench = self.inputs['approx']['chem_params']['quench'], 
                                        no_ph3 = self.inputs['approx']['chem_params']['no_ph3'],
                                        cold_trap = self.inputs['approx']['chem_params']['cold_trap'], 
                                        vol_rainout= self.inputs['approx']['chem_params']['vol_rainout'])
            if cloudy == 1:
                cld_kwargs =dict( do_holes=cloud_kwargs.get('patchy_do_holes',
                                                            virga_kwargs.get('patchy_do_holes',False)),
                                  fhole = cloud_kwargs.get('patchy_fhole',
                                                           virga_kwargs.get('patchy_fhole',0)),
                                  fthin_cld = cloud_kwargs.get('patchy_fthin_cld',
                                                               virga_kwargs.get('patchy_fthin_cld',0)))
                self.clouds(df=df_cld,**cld_kwargs)
            df_spec = self.spectrum(opacityclass,full_output=True,calculation='thermal')    
            all_out['spectrum_output'] = df_spec 

        #suggest retiring this and always returning dict
        return all_out

    def energy_budget(self, opacityclass, rfacv=None):
        """
        Radiative energy budget of an atmosphere at a FIXED temperature, from the level fluxes
        (see ``approx(get_lvl_flux=True)``). The output has the same format as ``climate()``
        so it can be passed to ``justplotit.flux_analyzer``.

        It uses the atmosphere and cloud currently in this bundle. To change them, use the usual
        functions first, e.g. ``atmosphere(df=clima_out['ptchem_df'])`` for the converged profile of a
        climate run (or any other profile), ``clouds(...)`` to add a cloud, ``clouds_reset()`` to
        remove it. This is useful to see what a change does *before* the temperature responds to it,
        e.g. adding a cloud to a converged cloud-free atmosphere (the cloud radiative effect),
        or to check how close any profile (retrieved, parameterized, ...) is to radiative-convective
        equilibrium (``tint_computed``, see ``justplotit.equilibrium_check``).
        The calculation runs on a copy of this bundle, so the bundle itself is not changed. The
        opacities, star, Raman setting, etc. are those of this bundle (for a climate bundle, those
        of the climate code).

        Parameters
        ----------
        opacityclass : class
            Opacity class from `justdoit.opannection`
        rfacv : float
            (Optional) Fraction of the stellar flux that heats the atmosphere (as in ``inputs_climate``).
            Default is the climate value of this bundle.

        Returns
        -------
        dict
            pressure (levels, bars), temperature, ptchem_df, cld_df (if there is a cloud),
            flux_balance (net stellar and thermal fluxes at each level, as in ``climate()``),
            flux_ir_attop (outgoing thermal flux in each wavenumber bin),
            spectrum_output (thermal spectrum with full output),
            level_fluxes (wavenumber, and stellar_down/up, thermal_down/up at each level and
            wavenumber, erg/cm2/s per bin), and the top-of-atmosphere budget in erg/cm2/s:
            absorbed_stellar (rfacv x net stellar), outgoing_thermal, internal_heat (sigma T_eff^4),
            imbalance (absorbed + internal - outgoing, zero for a converged model) and bond_albedo.
            For radiative-convective equilibrium: flux_net_radiative (net upward radiative flux at each
            level, rfaci x thermal - rfacv x absorbed stellar, which equals the internal heat through the
            radiative zone in equilibrium) and tint_computed, the same flux as a temperature,
            sign(F) (|F|/sigma)^(1/4), to compare with T_int (T_eff for a brown dwarf). It is negative
            where the net radiative flux points down, i.e. more energy flows down into the layers below
            than comes up out of them (they gain energy and would warm).
        """
        bundle = copy.deepcopy(self)
        approx = bundle.inputs['approx']
        if not (approx.get('get_lvl_flux',False) and approx.get('integrated_energy',False)):
            raise Exception('energy_budget needs approx(get_lvl_flux=True, integrated_energy=True), '
                            'called before star() (climate runs always have this)')
        if isinstance(rfacv, type(None)):
            rfacv = bundle.inputs['climate'].get('rfacv', None)
            if isinstance(rfacv, type(None)):
                raise Exception('Please supply rfacv (the fraction of stellar flux that heats the atmosphere)')
        rfaci = bundle.inputs['climate'].get('rfaci', 1)

        #starlight: a single column lit at mu0=0.5, which is the geometry of the climate code
        nostar = ('browndwarf' in bundle.inputs['calculation']) or ('nostar' in str(bundle.inputs['star']['database']))
        if not nostar:
            bundle.phase_angle(0, num_gangle=1, num_tangle=1)
            refl = bundle.spectrum(opacityclass, calculation='reflected', full_output=True)
            stellar = refl['full_output']['level']['reflected_fluxes']
        #thermal emission
        bundle.phase_angle(0)
        therm = bundle.spectrum(opacityclass, calculation='thermal', full_output=True)
        thermal = therm['full_output']['level']['thermal_fluxes']

        lw_down, lw_up = np.array(thermal['flux_minus']), np.array(thermal['flux_plus'])
        if nostar:
            sw_down, sw_up = np.zeros_like(lw_down), np.zeros_like(lw_down)
        else:
            sw_down, sw_up = np.array(stellar['flux_minus']), np.array(stellar['flux_plus'])

        #same sign conventions as climate(): net stellar is negative (it goes down), net thermal is positive
        flux_net_v = -np.sum(sw_down - sw_up, axis=1)
        flux_net_ir = np.sum(lw_up - lw_down, axis=1)
        internal = c.sigma_sb.cgs.value*(bundle.inputs['planet'].get('T_eff') or 0)**4
        tidal = np.zeros_like(flux_net_ir) - internal
        flux_net_radiative = rfacv*flux_net_v + rfaci*flux_net_ir
        flux_net = flux_net_radiative + tidal
        sigma = c.sigma_sb.cgs.value
        incident = np.sum(sw_down[0])

        out = dict(pressure=np.array(therm['full_output']['level']['pressure']),
                   temperature=np.array(therm['full_output']['level']['temperature']),
                   ptchem_df=bundle.inputs['atmosphere']['profile'],
                   flux_balance=dict(flux_net_ir=flux_net_ir, flux_net_v=flux_net_v, tidal=tidal,
                                     rfacv=rfacv, rfaci=rfaci, flux_net=flux_net),
                   flux_ir_attop=lw_up[0],
                   spectrum_output=therm,
                   level_fluxes=dict(wavenumber=opacityclass.wno, stellar_down=sw_down, stellar_up=sw_up,
                                     thermal_down=lw_down, thermal_up=lw_up),
                   absorbed_stellar=-rfacv*flux_net_v[0], outgoing_thermal=flux_net_ir[0],
                   internal_heat=internal, imbalance=-flux_net[0],
                   bond_albedo=np.sum(sw_up[0])/incident if incident > 0 else np.nan,
                   flux_net_radiative=flux_net_radiative,
                   #signed so that a net downward flux shows up as a negative temperature
                   tint_computed=np.sign(flux_net_radiative)*(np.abs(flux_net_radiative)/sigma)**0.25)
        if not isinstance(bundle.inputs['clouds']['profile'], type(None)):
            out['cld_df'] = bundle.inputs['clouds']['profile']
        return out


def get_targets():
    """Function to grab available targets using exoplanet archive data. 

    Returns
    -------
    Dataframe from Exoplanet Archive
    """
    planets_df =  pd.read_csv('https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+PSCompPars&format=csv')
    # convert to float when possible
    for i in planets_df.columns: 
        planets_df[i] = planets_df[i].astype(float,errors='ignore')

    return planets_df
def load_planet(df, opacity, phase_angle = 0, stellar_db='phoenix', verbose=False,  **planet_kwargs):
    """
    Wrapper to simplify PICASO run. This really turns picaso into a black box. This was created 
    specifically Sagan School tutorial. It grabs planet parameters from the user supplied df, then 
    adds a parametric PT profile (Guillot et al. 2010). The user still has to add chemistry. 

    Parameters
    -----------
    df : pd.DataFrame
        This is single row from `all_planets()`
    opacity : np.array 
        Opacity loaded from opannection
    phase_angle : float 
        Observing phase angle (radians)
    stellar_db : str 
        Stellar database to pull from. Default is phoenix but you can also 
        use ck04models if you have those downloaded.
    verbose : bool , options
        Print out warnings 
    planet_kwargs : dict 
        List of parameters to supply NexSci database is values don't exist 
    """
    if len(df.index)>1: raise Exception("Dataframe consists of more than 1 row. Make sure to select single planet")
    if len(df.index)==0: raise Exception("No planets found in database. Check name.")

    for i in df.index:

        planet = df.loc[i,:].dropna().to_dict()

        temp = planet.get('st_teff', planet_kwargs.get('st_teff',np.nan))
        if np.isnan(temp) : raise Exception('Stellar temperature is not added to \
            dataframe input or to planet_kwargs through the column/key named st_teff. Please add it to one of them')

        logg = planet.get('st_logg', planet_kwargs.get('st_logg',np.nan))
        if np.isnan(logg) : raise Exception('Stellar logg is not added to \
            dataframe input or to planet_kwargs through the column/key named st_logg. Please add it to one of them')

        logmh = planet.get('st_metfe', planet_kwargs.get('st_metfe',np.nan))
        if np.isnan(logmh) : raise Exception('Stellar Fe/H is not added to \
            dataframe input or to planet_kwargs through the column/key named st_metfe. Please add it to one of them')


        if logmh > 0.5: 
            if verbose: print ('Stellar M/H exceeded max value of 0.5. Value has been reset to the maximum')
            logmh = 0.5
        elif logmh < -4.0 :
            if verbose: print ('Stellar M/H exceeded min value of -4.0 . Value has been reset to the mininum')
            logmh = -4.0 

        if logg > 4.5: 
            if verbose: print ('Stellar logg exceeded max value of 4.5. Value has been reset to the maximum')
            logg = 4.5   


        #the parameters
        #planet/star system params--typically not free parameters in retrieval
        # Planet radius in Jupiter Radii--this will be forced to be 10 bar radius--arbitrary (scaling to this is free par)

        Rp = planet.get('pl_radj', planet_kwargs.get('pl_radj',np.nan))
        if np.isnan(Rp) : raise Exception('Planet Radii is not added to \
            dataframe input or to planet_kwargs through the column/key named pl_radj. J for JUPITER! \
            Please add it to one of them')


        #Stellar Radius in Solar Radii
        Rstar = planet.get('st_rad', planet_kwargs.get('st_rad',np.nan))
        if np.isnan(Rstar) : raise Exception('Stellar Radii is not added to \
            dataframe input or to planet_kwargs through the column/key named st_rad. Solar radii! \
            Please add it to one of them')

        #Mass in Jupiter Masses
        Mp = planet.get('pl_bmassj', planet_kwargs.get('pl_bmassj',np.nan))
        if np.isnan(Mp) : raise Exception('Planet Mass is not added to \
            dataframe input or to planet_kwargs through the column/key named pl_bmassj. J for JUPITER! \
            Please add it to one of them')  

        #TP profile params (3--Guillot 2010, Parmentier & Guillot 2013--see Line et al. 2013a for implementation)
        Tirr=planet.get('pl_eqt', planet_kwargs.get('pl_eqt',np.nan))

        if np.isnan(Tirr): 
            p =  planet.get('pl_orbper', planet_kwargs.get('pl_orbper',np.nan))
            p = p * (1*u.day).to(u.yr).value #convert to year 
            a =  (p**(2/3)*u.au).to(u.R_sun).value
            temp = planet.get('st_teff', planet_kwargs.get('st_teff',np.nan))
            Tirr = temp * np.sqrt(Rstar/(2*a))

        if np.isnan(Tirr): raise Exception('Planet Eq Temp is not added to \
            dataframe input or to planet_kwargs through the column/key named pl_eqt. Kelvin \
            Please add it to one of them') 

        p=planet.get('pl_orbper', planet_kwargs.get('pl_orbper',np.nan))

        if np.isnan(Tirr): raise Exception('Orbital Period is not added to \
            dataframe input or to planet_kwargs through the column/key named pl_orbper. Days Units') 
        else: 
            p = p * (1*u.day).to(u.yr).value #convert to year 
            a =  p**(2/3) #semi major axis in AU


        #setup picaso
        start_case = inputs()
        start_case.approx(raman="none")
        start_case.phase_angle(phase_angle) #radians 

        #define gravity
        start_case.gravity(mass=Mp, mass_unit=u.Unit('M_jup'),
                            radius=Rp, radius_unit=u.Unit('R_jup')) #any astropy units available
        


        #define star
        start_case.star(opacity, temp,logmh,logg,radius=Rstar, radius_unit=u.Unit('R_sun'),
                            semi_major=a, semi_major_unit=u.Unit('au'),
                            database = stellar_db ) #opacity db, pysynphot database, temp, metallicity, logg

        ##running this with all default inputs (users can override whatever after this initial run)
        start_case.guillot_pt(Tirr) 

    return start_case
def earth_icrccm_pt():
    """
    Return the path to the Earth ICRCCM mid-latitude summer P-T-X profile.
    The file is a PICASO-formatted rewrite of "icrccm_62_v2.atm", from the
    rfast code.
    """
    return os.path.join(__refdata__, 'base_cases', 'earth_icrccm.pt')
def jupiter_pt():
    """Function to get Jupiter's PT profile"""
    return os.path.join(__refdata__, 'base_cases','jupiter.pt')
def jupiter_cld():
    """Function to get rough Jupiter Cloud model with fsed=3"""
    return os.path.join(__refdata__, 'base_cases','jupiterf3.cld')
def HJ_pt():
    """Function to get Jupiter's PT profile"""
    return os.path.join(__refdata__, 'base_cases','HJ.pt')
def HJ_pt_3d(as_xarray=False,add_kz=False, input_file = None):
    """Function to get Jupiter's PT profile
    
    Parameters
    ----------
    as_xarray : bool 
        Returns as xarray, instead of dictionary
    add_kz : bool 
        Returns kzz along with PT info
    input_file : str 
        point to input file in the same format as mitgcm example 
        file in base_cases/HJ_3d.pt
    """
    if input_file is None: input_file = os.path.join(__refdata__, 'base_cases','HJ_3d.pt')
    threed_grid = pd.read_csv(input_file,sep=r'\s+',names=['p','t','k'])
    all_lon= threed_grid.loc[np.isnan(threed_grid['k'])]['p'].values
    all_lat=  threed_grid.loc[np.isnan(threed_grid['k'])]['t'].values
    latlong_ind = np.concatenate((np.array(threed_grid.loc[np.isnan(threed_grid['k'])].index),[threed_grid.shape[0]] ))
    threed_grid = threed_grid.dropna() 

    lon = np.unique(all_lon)
    lat = np.unique(all_lat)

    nlon = len(lon)
    nlat = len(lat)
    total_pts = nlon*nlat
    nz = latlong_ind[1] - 1 

    p = np.zeros((nlon,nlat,nz))
    t = np.zeros((nlon,nlat,nz))
    kzz = np.zeros((nlon,nlat,nz))

    for i in range(len(latlong_ind)-1):

        ilon = list(lon).index(all_lon[i])
        ilat = list(lat).index(all_lat[i])

        p[ilon, ilat, :] = threed_grid.loc[latlong_ind[i]:latlong_ind[i+1]]['p'].values
        t[ilon, ilat, :] = threed_grid.loc[latlong_ind[i]:latlong_ind[i+1]]['t'].values
        kzz[ilon, ilat, :] = threed_grid.loc[latlong_ind[i]:latlong_ind[i+1]]['k'].values
    
    gcm_out = {'pressure':p, 'temperature':t, 'kzz':kzz, 'latitude':lat, 'longitude':lon}
    if as_xarray:
        # create data
        data = gcm_out['temperature']

        # create coords
        lon = gcm_out['longitude']
        lat = gcm_out['latitude']
        pres = gcm_out['pressure'][0,0,:]

        # put data into a dataset
        if add_kz:
            data_vars = dict(
                temperature=(["lon", "lat","pressure"], data,{'units': 'Kelvin'}),#, required
                kz = (["lon", "lat","pressure"], kzz,{'units': 'm^2/s'})
            )
        else: 
            data_vars = dict(temperature=(["lon", "lat","pressure"], data,{'units': 'Kelvin'}))

        ds = xr.Dataset(
            data_vars=data_vars,
            coords=dict(
                lon=(["lon"], lon,{'units': 'degrees'}),#required
                lat=(["lat"], lat,{'units': 'degrees'}),#required
                pressure=(["pressure"], pres,{'units': 'bar'})#required*
            ),
            attrs=dict(description="coords with vectors"),
        )
        return  ds
    else: 
        return gcm_out
def HJ_cld():
    """Function to get rough Jupiter Cloud model with fsed=3"""
    return os.path.join(__refdata__, 'base_cases','HJ.cld')
def brown_dwarf_pt():
    """Function to get rough Brown Dwarf climate model with Teff=1270 K M/H=1xSolar, C/O=1xSolar, fsed=1"""
    return os.path.join(__refdata__, 'base_cases','t1270g200f1_m0.0_co1.0.cmp')    
def brown_dwarf_cld():
    """Function to get rough Brown Dwarf cloud model with Teff=1270 K M/H=1xSolar, C/O=1xSolar, fsed=1"""
    return os.path.join(__refdata__, 'base_cases','t1270g200f1_m0.0_co1.0.cld')    
def w17_data():
    """Function to get WASP-17 Grant et al data from here 
        https://zenodo.org/records/8360121/files/ExoTiC-MIRI.zip?download=1
    """
    return os.path.join(__refdata__, 'base_cases','Grant_etal_transmission_spectrum_vfinal_bin0.25_utc20230606_125313.nc')


def single_phase_options(printout=True):
    """Retrieve all the options for direct radation"""
    if printout: print("Can also set functional form of forward/back scattering in approx['TTHG_params']")
    return ['cahoy','OTHG','TTHG','TTHG_ray']
def multi_phase_options(printout=True):
    """Retrieve all the options for multiple scattering radiation"""
    if printout: print("Can also set delta_eddington=True/False in approx['delta_eddington']")
    return ['N=2','N=1','isotropic']
def SH_scattering_options(printout=True):
    """Retrieve all the options for scattering radiation in SH"""
    return  ["TTHG","OTHG","isotropic"]
def SH_rayleigh_options(printout=True):
    """Retrieve options for rayleigh scattering"""
    return ['off','on']
def SH_psingle_form_options(printout=True):
    """Retrieve options for direct scattering form approximation"""
    return  ["explicit","legendre"]
def SH_calculate_fluxes_options(printout=True):
    """Retrieve options for calculating layerwise fluxes"""
    return  ["off","on"]
def raman_options():
    """Retrieve options for raman scattering approximtions"""
    return ["oklopcic","pollack","none"]

def evolution_track(mass=1, age='all'):
    """
    Plot or grab an effective temperature for a certain age and mass planet. 
    Parameters
    ----------
    mass : int or str, optional
        (Optional) Mass of planet, in Jupiter Masses. Only valid options = 1, 2, 4, 6, 8, 10,'all'
        If another value is entered, it will find the nearest option. 
    age : float or str, optional
        (Optional) Age of planet, in years or 'all' to return full model 
    Return 
    ------
    if age=None: data = {'cold':all_data_cold_start, 'hot':all_data_hot_start}
    if age=float: data = {'cold':data_at_age, 'hot':data_at_age}
    
    if plot=False: returns data 
    else: returns data, plot
    
    """
    cols_return = ['age_years','Teff','grav_cgs','logL','R_cm'] #be careful when changing these as they are used to build all_cols
    valid_options = np.array([1,2,4,6,8,10]) # jupiter masses

    if mass == 'all':
        all_cols = np.concatenate([[cols_return[0]]]+[[f'{cols_return[1]}{iv}Mj',f'{cols_return[2]}{iv}Mj'] for iv in valid_options])
        for imass in valid_options:
            mass = f'00{imass}0'            
            if len(mass)==5:mass=mass[1:]
            cold = pd.read_csv(os.path.join(__refdata__, 'evolution','cold_start',f'model_seq.{mass}'),
                skiprows=12,sep=r'\s+',
                    header=None,names=['age_years','logL','R_cm','Ts','Teff',
                                       'log rc','log Pc','log Tc','grav_cgs','Uth','Ugrav','log Lnuc'])
            hot = pd.read_csv(os.path.join(__refdata__, 'evolution','hot_start',f'model_seq.{mass}'),
                skiprows=12,sep=r'\s+',
                    header=None,names=['age_years','logL','R_cm','Ts','Teff',
                                       'log rc','log Pc','log Tc','grav_cgs','Uth','Ugrav','log Lnuc'])
            if imass==1 :
                all_cold = pd.DataFrame(columns=all_cols,index=range(cold.shape[0]))
                all_cold['age_years'] = cold['age_years'].values
                all_hot = pd.DataFrame(columns=all_cols,index=range(hot.shape[0]))
                all_hot['age_years'] = hot['age_years'].values
            #add teff for this mass
            all_cold.loc[:,f'{cols_return[1]}{imass}Mj'] = cold.loc[:,f'{cols_return[1]}'].values
            #add gravity for this mass
            all_cold.loc[:,f'{cols_return[2]}{imass}Mj'] = cold.loc[:,f'{cols_return[2]}'].values
            #add luminosity
            all_cold.loc[:,f'{cols_return[3]}{imass}Mj'] = cold.loc[:,f'{cols_return[3]}'].values
            #add radius
            all_cold.loc[:,f'{cols_return[4]}{imass}Mj'] = cold.loc[:,f'{cols_return[4]}'].values
            #add teff for this mass
            all_hot.loc[:,f'{cols_return[1]}{imass}Mj'] = hot.loc[:,f'{cols_return[1]}'].values
            #add gravity for this mass
            all_hot.loc[:,f'{cols_return[2]}{imass}Mj'] = hot.loc[:,f'{cols_return[2]}'].values
            #add luminosity for this mass
            all_hot.loc[:,f'{cols_return[3]}{imass}Mj'] = hot.loc[:,f'{cols_return[3]}'].values
            #add luminosity for this mass
            all_hot.loc[:,f'{cols_return[4]}{imass}Mj'] = hot.loc[:,f'{cols_return[4]}'].values

        #grab the desired age, if the user asks for it
        if not isinstance(age, str):
            #returning to just hot and cold names so that they can be returned below 
            all_hot = (all_hot.iloc[(all_hot['age_years']-age).abs().argsort()[0:1]]).to_dict('records')[0]
            all_cold = (all_cold.iloc[(all_cold['age_years']-age).abs().argsort()[0:1]]).to_dict('records')[0]

        to_return = {'hot': all_hot, 
                'cold': all_cold}
    else:   
        
        idx = np.argmin(abs(valid_options - mass))
        mass = int(valid_options[idx])
        mass = f'00{mass}0'
        if len(mass)==5:mass=mass[1:]
        cold = pd.read_csv(os.path.join(__refdata__, 'evolution','cold_start',f'model_seq.{mass}'),skiprows=12,sep=r'\s+',
                    header=None,names=['age_years','logL','R_cm','Ts','Teff',
                                       'log rc','log Pc','log Tc','grav_cgs','Uth','Ugrav','log Lnuc'])
        hot = pd.read_csv(os.path.join(__refdata__, 'evolution','hot_start',f'model_seq.{mass}'),skiprows=12,sep=r'\s+',
                    header=None,names=['age_years','logL','R_cm','Ts','Teff',
                                       'log rc','log Pc','log Tc','grav_cgs','Uth','Ugrav','log Lnuc'])
        #return only what we want
        hot = hot.loc[:,cols_return]
        cold = cold.loc[:,cols_return]

        #grab the desired age, if the user asks for it
        if not isinstance(age, str):
            hot = (hot.iloc[(hot['age_years']-age).abs().argsort()[0:1]]).to_dict('records')[0]
            cold = (cold.iloc[(cold['age_years']-age).abs().argsort()[0:1]]).to_dict('records')[0]

        to_return = {'hot': hot, 
                    'cold': cold}


    return to_return

def all_planets():
    """
    Load all planets from https://exoplanetarchive.ipac.caltech.edu
    """
    # use this default URL to start out with 
    planets_df =  pd.read_csv('https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+PSCompPars&format=csv')
    # convert to float when possible
    for i in planets_df.columns: 
        planets_df[i] = planets_df[i].astype(float,errors='ignore')

    return planets_df

def young_planets(): 
    """
    Load planets from ZJ's paper
    """    
    planets_df = pd.read_csv(os.path.join(__refdata__, 'evolution','benchmarks_age_lbol.csv'),skiprows=12)
    return planets_df

def rt_methodology_options(printout=True):
    """Retrieve all the options for methodology"""
    if printout: print("Can calculate spectrum using Toon 1989 methodology or sperhical harmonics")
    return ['toon','SH']
def stream_options(printout=True):
    """Retrieve all the options for stream"""
    if printout: print("Can use 2-stream or 4-stream sperhical harmonics")
    return [2,4]
def toon_phase_coefficients(printout=True):
    """Retrieve options for coefficients used in Toon calculation
    """
    return ["quadrature","eddington"]

def convert_flux_units(xgrid,flux, to_f_unit, xgrid_unit='cm^(-1)',f_unit='erg*cm^(-3)*s^(-1)'): 
    """
    Simple function to convert flux units using sts source spectrum technique from picaso defaults
    Always returns flux in ordered 
    
    Parameters
    ----------
    xgrid : ndarray
        Wavelength or wavenumber array 
    flux : ndarray
        Flux array 
    to_xgrid_unit : str
        astropy approved string unit 
    to_f_unit : str 
        astropy approved string unit 
    xgrid_unit : str, default
        current units, default is picaso original 'cm^(-1)'
    f_unit : str, default 
        current units, default is picaso original 'erg*cm^(-3)*s^(-1)'
    
    """
    ST_SS = SourceSpectrum(Empirical1D, points=xgrid*u.Unit(xgrid_unit), 
                           lookup_table=flux*u.Unit(f_unit))
    y = ST_SS(ST_SS.waveset,flux_unit=u.Unit(to_f_unit))
    
    #if original units were inverse cm and it was an ordered increasing then flip axis 
    if ((xgrid_unit == 'cm^(-1)') & (xgrid[1]>xgrid[0])):
        y = y[::-1]
        
    return y
