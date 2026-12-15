SONORA-MAIZE Chemistry Grids
CEA+Mass Action Iterative solver with Charge and Element balance
December 2026
Channon Visscher

***FOR PICASO USERS*** : change COS to OCS and atCs to Cs in these files so that opacity and standard inputs can find it (atCs is used to designate "atomic" Cs in chemistry code to distinguish from carbon sulfide, CS).

This model is based on a 2121-point grid (21 pressures and 101 temperatures). It should be
backward compatible with previous SONORA grids:

	1060: The original 1060-point SONORA grid 
	1080: Based the Sonora/Marley grid, but with the high-P, low-T corner filled in (60
      	  temperatures, 18 pressures)
	1920: A grid that covers 75-6000 K and 1E-6 to 3E+3 bar over 96 temperatures and 20
	      pressures
	2020: Includes all grid points calculated (1080 grid + the high-T, high-P 1920 grid)
	2121: Extends the 2020 grid to 1e4 bar pressure (75 to 6000K, 1E-6 to 1E4 bar)

GRID NOTES
 * The full equilibrium calculation includes hundreds of additional species; the species
   reported here are a selected output of abundances for 50 species relevant for opacity
   calculations
 * graphite condensation (where activity=1) is included in the calculations;  
   the graphite stability field is included in the contour output plots
 * TiO2(c) and VO(c) are used as proxies for all Ti-oxide and V-oxide condensates
 
UPDATES FOR THIS VERSION
 * default abundances updated to Lodders (2020) (see notes on C/O ratio below)
 * outputs are provided down to basement of 1E-99 mole fraction for all species
 * ion formation and charge balance are considered over entire temperature range
 * Gurvich data is used for P4O6; this extends the PH3 stability field to lower
   temperatures; this value can be switched to P4O6(JANAF) for more stable P4O6 if desired; in
   this configuration PH3 condenses to NH4H2PO4
 * Consideration of SiO2(c) is included in calculation; variance in Mg/Si can be used to find
   variable phase distribution among Mg2SiO4, MgSiO3, and SiO2 silicate condensates.
   
COMPUTATION UPDATES
 * This version combines elements of CEA+CONDOR+FastChem
 	* As in CEA, the NASA polynomial records are used to calculate chemical potentials
 	* As in the Lodders/Fegley (CONDOR) approach, species potentials are used to calculate
 	  roots via mass-action while maintaining mass balance and charge balance. 
 	  The equilibrium configuration is identical to that of CEA minimization.
 	* The vapor pressure condensate screening approach is informed by FastChem Cond approach
 	  (Kitzmann et al); gas-only calculation followed by condensate saturation check followed 
	  by coupled solution while maintaining element balance and Gibbs phase rule.

CURRENT GRID PARAMETER SPACE
FE/H: -2.5,-2.0,-1.5,-1.0,-0.7,-0.5,-0.3,0.0,+0.3,+0.5,+0.7,+1.0,+1.5,+2.0,+2.5
C/O: 0.14, 0.27, 0.46, 0.55, 0.69, 0.82, 1.1

Together this yields 7 x 15 = 105 grid combinations

Solar C/O = 0.55 based upon Lodders (2020) abundances
Solar C/O = 0.46 based on Lodders (2010) abundances
So the grids include 0.25x, 0.5x, 0.83x (Lo10), 1x (Lo20), 1.25x, 1.5x, 2x solar C/O

METALLICITY VARIATIONS AND THE CARBON-TO-OXYGEN RATIO
The *solar* carbon-to-oxygen ratio is calculated from Lodders (2020):
CARBON = 9.12E6 ATOMS
OXYGEN = 1.66E& ATOMS.
This gives a "solar" C/O ratio of 0.55

[Fe/H] scales every element heavier than helium by the same factor. Variations in the 
C/O ratio are then  adjusted by keeping C + O = constant and adjusting the
carbon-to-oxygen ratio by a factor relative to the solar value (i.e., a factor of "1"
means 1x the solar value, i.e. a C/O ratio of 0.55). 

This approach keeps the heavy-element-to-hydrogen ratio (Z/X) constant for a given [Fe/H]

FILENAME CONVENTIONS
The output filename indicates the metallicity and C/O ratio for that grid,

For example,
sonora_output_feh-1.0_co0.46.txt indicates [Fe/H] = -1.0 dex and C/O = 0.46 


FE/H: -1.0 -0.7 -0.5 -0.3  0.0  0.5  1.0  1.3  1.7  2.0
C/O x:
0.25    X    X    X    X    X    X    X    X    X    X     
0.5     X    X    X    X    X    X    X    X    X    X     
1.0     X    X    X    X    S    X    X    X    X    X     
1.5     X    X    X    X    X    X    X    X    X    X     
2.0     X    X    X    X    X    X    X    X    X    X     
2.5     X    X    X    X    X    X    X    X    X    X 


SOLAR METALLICITY DENOTED BY 'S' ABOVE

METALLICITY AND C/O RATIO INDICATED BY FILENAME

sonora_zzzz_fehxxxx_co_yyy.txt

zzzz = number of grid points
IF zzzz=
1060: Marley grid
1080: Marley grid with corner
1920: high-P, high-T grid with 96 T, 20 P
2020: full grid (all 1080 + 1920 points)
zsonora: includes the grid from 500-6000 K

xxxx = METALLICITY
IF xxxx = ...
	-100, THEN [FE/H] = -1.00 (0.1X SOLAR)
	-070, THEN [FE/H] = -0.70
	-050, THEN [FE/H] = -0.50	
	-030, THEN [FE/H] = -0.30	
	+000, THEN [FE/H] =  0.00 (SOLAR)
	+030, THEN [FE/H] = +0.30	
	+050, THEN [FE/H] = +0.50
	+070, THEN [FE/H] = +0.70
	+100, THEN [FE/H] = +1.00 (10X SOLAR)
	+130, THEN [FE/H] = +1.30
	+150, THEN [FE/H] = +1.50	
	+170, THEN [FE/H] = +1.70
	+200, THEN [FE/H] = +2.00 (100X SOLAR)

yyy = C/O RATIO
IF yyy = ...
	025, THEN C/O = 0.25X SOLAR
	050, THEN C/O = 0.5X SOLAR
	100, THEN C/O = 1.0X SOLAR (SOLAR C/O = 0.458)_
	150, THEN C/O = 1.5X SOLAR
	200, THEN C/O = 2.0X SOLAR
	250, THEN C/O = 2.5X SOLAR	

