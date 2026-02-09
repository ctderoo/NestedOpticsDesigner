import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.optimize as opt
import scipy.interpolate as interp
from scipy.integrate import simpson

import pdb

##############################################################
# Methods for calculating mirror parameters / shapes.
############
# Wolter-I type telescopes, based on the seminal VanSpeybroeck and Chase 1972 paper.
def calculate_vc_params(z0,alpha,xi = 1.0):
    '''
    VanSpeybroeck and Chase 1972 parameters needed for calculating paraboloid/hyperboloid
    '''
    theta_p = 2*xi/(1 + xi)*alpha
    theta_h = 2*(1 + 2*xi)/(1 + xi)*alpha
    P = z0*np.tan(4*alpha)*np.tan(theta_p)
    d = z0*np.tan(4*alpha)*np.tan(4*alpha - theta_h)
    e = np.cos(4*alpha)*(1 + np.tan(4*alpha)*np.tan(theta_h))
    return theta_p,theta_h,P,d,e
    
def parabola_r(z,z0,alpha,xi = 1.0):
    '''
    Based on VanSpeybroeck and Chase 1972, paraboloid formulation.
    '''
    theta_p,theta_h,P,d,e = calculate_vc_params(z0,alpha,xi)
    return np.sqrt(P**2 + 2*P*z + 4*e**2*P*d/(e**2 - 1))
    
def hyperbola_r(z,z0,alpha,xi = 1.0):
    '''
    Based on VanSpeybroeck and Chase 1972, hyperboloid formulation.
    '''
    theta_p,theta_h,P,d,e = calculate_vc_params(z0,alpha,xi)
    return np.sqrt(e*e*(d + z)**2 - z**2)

############
# Wolter-Schwartzchild type telescopes, based on the Chase & VanSpeybroeck 1973 paper, with modifications to the 
# secondary surface as needed given the error.

def primary_ws(betas, f, beta_star, psi = 1):
    '''
    Calculates the surface prescription of the primary for a WS formulation based on Chase & VanSpeybroeck 1973. 
    
    :param betas: generating parameters for the WS. 
    :param f: the "focal length" of a WS, which is the preserved radius from the focus to the intersection point.
    :param beta_star: the convergence angle needed at the intersection point. Nominally equal to 4*alpha for a comparable Wolter-I telescope.
    :param psi: Ratio of grazing angles on the primary to secondary. We set this equal to unity by default.
    '''
    # Evaluating internal variables based on the settings of f, beta_star, and psi, which are the free parameters in a WS telescope.
    k = (np.tan(beta_star/2)**2)
    g = f/psi
    # Now calculating the radius "r" and the position along the optical axis "z" for these telescopes.
    r = f*np.sin(betas)
    z = -f*((np.sin(beta_star/2))**2) + r**2 / (4*f*(np.sin(beta_star/2)**2)) + g*(np.cos(betas/2)**4)*((np.tan(betas/2)**2/k - 1)**(1 - k))
    return r, z

def secondary_ws(betas, f, beta_star, psi = 1):
    '''
    Calculates the surface prescription of the secondary for a WS formulation based on Chase & VanSpeybroeck 1973.
    We note that the formula for the secondary mirror has an error in the original paper, and correct it based on 
    subsequently published work.

    :param betas: generating parameters for the WS. 
    :param f: the "focal length" of a WS, which is the preserved radius from the focus to the intersection point.
    :param beta_star: the convergence angle needed at the intersection point. Nominally equal to 4*alpha for a comparable Wolter-I telescope.
    :param psi: Ratio of grazing angles on the primary to secondary. We set this equal to unity by default.
    '''
    # Evaluating internal variables based on the settings of f, beta_star, and psi, which are the free parameters in a WS telescope.
    k = (np.tan(beta_star/2)**2)
    g = f/psi
    # Now calculating "d", which sets the scaling of the sin / cos relationships.
    d = 1./((1 - np.cos(betas))/(2*f*((np.sin(beta_star/2))**2)) + ((1 + np.cos(betas))/(2*g))*((np.tan(betas/2)**2/k - 1)**(1 + k)))
    # Now calculating the radius "r" and the position along the optical axis "z" for these telescopes.
    r = d*np.sin(betas)
    z = d*np.cos(betas)
    return r, z


##############################################################
# Methods for stacking mirrors optimally for a Wolter-I telescope. 

def calculate_alpha_from_r(r, z0, shell_type = 'P'):
    return 0.25*np.arctan(r/z0)

def calculate_next_inward_shell(r_o, z0, mirror_length = 50,shell_type = 'P',mirror_thick=0.5):
    '''
    A function calculating the next inward shell required to capture all on-axis light for a nested X-ray telescope.
    '''
    alpha_outer = calculate_alpha_from_r(r_o, z0)

    def solve_inner_alpha(alpha_next,alpha_0,z0,mirror_length, mirror_thick):
        return abs(parabola_r(z0 + mirror_length,z0,alpha_next) + mirror_thick - parabola_r(z0,z0,alpha_0))

    alpha_next = opt.fsolve(solve_inner_alpha,alpha_outer,args = (alpha_outer,z0,mirror_length,mirror_thick))[0]
    radius_next = parabola_r(z0,z0,alpha_next)
    return alpha_next, radius_next 

def calculate_next_outward_shell(r_i, z0, mirror_length = 50,shell_type = 'P',mirror_thick=0.5):
    '''
    A function calculating the next outward shell required to capture all on-axis light for a nested X-ray telescope.
    '''
    alpha_inner = calculate_alpha_from_r(r_i, z0)

    def solve_outer_alpha(alpha_next,alpha_0,z0,mirror_length, mirror_thick):
        return abs(parabola_r(z0 + mirror_length,z0,alpha_0) + mirror_thick - parabola_r(z0,z0,alpha_next))

    alpha_next = opt.fsolve(solve_outer_alpha,alpha_inner,args = (alpha_inner,z0,mirror_length,mirror_thick))[0]
    radius_next = parabola_r(z0,z0,alpha_next)
    return alpha_next, radius_next 

def calculate_full_shell_params(r_i,r_o,z0,mirror_length = 50,shell_type = 'P',mirror_thick=0.5):
    '''
    A function to calculate the nesting of shells that are perfectly
    spaced to capture all on-axis light.

    This optimal nesting also prevents stray light from reaching the detector.
    '''
    if shell_type == 'P':
        # First, compute the starting incidence angle from the VanSpebroeck and Chase 1972 equations
        def calculate_inner_alpha(alpha_i,r_i,z0):
            return abs(r_i - parabola_r(z0,z0,alpha_i))
        alpha_i = opt.fsolve(calculate_inner_alpha,0.05*pi/180,args = (r_i,z0))[0]
        
        # Store the starting incidence angle and calculated mirror radius
        # Shell radii measured from parabola/hyperbola intersection
        alphas,radii = [alpha_i],[parabola_r(z0,z0,alpha_i)]
        
        def solve_next_alpha(alpha_np1,alpha_n,z0,mirror_length, mirror_thick):
            return abs(parabola_r(z0 + mirror_length,z0,alpha_n) + mirror_thick - parabola_r(z0,z0,alpha_np1))
        
        # Calculate incidence angles and shell radii for optimally nested shells
        # to outer mirror radius.
        while radii[-1] < r_o:
            # pdb.set_trace()
            solution = opt.fsolve(solve_next_alpha,alphas[-1],args = (alphas[-1],z0,\
                                                                      mirror_length,mirror_thick))
            alphas.append(solution[0])
            radii.append(parabola_r(z0,z0,solution[0]))
    return alphas,radii

##############################################################
# Methods for stacking mirrors optimally for a WS telescope.
def find_beta_max(beta_in, z_pos, f, beta_star, factor = 10000, psi = 1):
    '''
    This function is an input to a minimization call. This solves for the beta
    that gives the correct mirror length (z0 + l_mirror) for a WS mirror.
    '''
    beta = beta_in / factor
    r, z = primary_ws(beta, f, beta_star, psi = 1)

    return (z - z_pos)**2

def find_beta_star(beta_star_new, f, beta_star, mirror_length = 100., mirror_thick = 0.5):
    # First, for a trial value of beta_star_new, we find the "beta_max" that corresponds to this fixed mirror length.
    factor = 10000
    output = opt.minimize(find_beta_max, beta_star_new*factor, args = (f*np.cos(beta_star_new) + mirror_length, f, beta_star_new, factor))
    [beta_max] = output.x / factor

    # Next, for that trial value of beta_star_new, we calculate the radius of the mirror at beta_max, and compare it to the radius of the 
    # inner radius of the primary "above it" i.e., radially outward. We are trying find the value of beta_star_new that minimizes this difference. 
    r0 = f*np.sin(beta_star)
    r_max, z_max = primary_ws(beta_max, f, beta_star_new)

    return (r_max + mirror_thick - r0)**2

# Building a function to calculate the next outward shell for a WS design.
def calculate_next_outward_shell_ws(f, beta_star, mirror_length = 100., mirror_thick = 0.5):
    '''
    
    '''
    # First, we calculate the maximum beta resulting from this existing inner shell. This is the beta that gives 
    # the required mirror length of mirror_length when measured from the z0 point (at which beta_star is defined).
    factor = 10000
    output = opt.minimize(find_beta_max, beta_star*factor, args = (f*np.cos(beta_star) + mirror_length, f, beta_star, factor))
    [beta_max] = output.x / factor

    # Next, we calculate the radius of the primary at that point. This sets our maximum radius for this shell.
    r_max, z_max = primary_ws(beta_max, f, beta_star)

    # We then add the mirror thickness to this maximum radius. The next step will then to be to calculate a new
    # beta_star, since the WS focal length "f" is fixed for the given circle.
    r_outer = r_max + mirror_thick
    beta_star_new = np.arcsin(r_outer/f)

    return beta_star_new, beta_max

def calculate_next_inward_shell_ws(f, beta_star, mirror_length = 100., mirror_thick = 0.5):
    '''
    '''
    output = opt.minimize(find_beta_star, beta_star, args = (f, beta_star, mirror_length, mirror_thick))
    [beta_star_new] = output.x

    factor = 10000
    output = opt.minimize(find_beta_max, beta_star_new*factor, args = (f*np.cos(beta_star_new) + mirror_length, f, beta_star_new, factor))
    [beta_max] = output.x / factor

    return beta_star_new, beta_max    


##############################################################
# Functions for predicting the effective area of a configuration.
def read_reflectivity(filename):
    reflectivity_data = load(filename)
    return reflectivity_data

def calculate_geo_area(alphas,radii,z0,mirror_length,energy):
    # Calculating the geometric area for mirrors.
    # This is only needed prior to reflectivity data
    geo_area = zeros(len(energy))
    for i in range(len(radii)):
        shell_geo_area = pi*(parabola_r(z0 + mirror_length,z0,alphas[i])**2 - radii[i]**2)
        geo_area += shell_geo_area
    return geo_area

def calculate_eff_area(alphas,radii,z0,energy,mirror_length = 50,obstruction_factor = 0.0,\
                       ref_file = 'NiMirror_ReflectivityData.npy', include_h = True):
    eff_area = zeros(len(energy))
    geo_area = zeros(len(energy))
    reflectivity_data = read_reflectivity(ref_file)
    energy_0,ref_0,graze_0 = reflectivity_data[0,:,0],reflectivity_data[:,:,1],reflectivity_data[:,0,2]
    g = interp.RectBivariateSpline(graze_0,energy_0,ref_0)
    #f = interp.interp2d(energy_0.flatten(),graze_0.flatten(),ref_0.flatten())
    
    for i in range(len(radii)):
        # Constructing the reflectivity interpolation in 2D: graze angle and energy.
        reflectivity = g(alphas[i]*180/pi,energy)[0]
        shell_geo_area = pi*(parabola_r(z0 + mirror_length,z0,alphas[i])**2 - radii[i]**2)
        shell_eff_area = shell_geo_area*reflectivity # geo area and reflectivity of P component
        if include_h:
            shell_eff_area *= reflectivity # reflectivity of H component
        
        geo_area += shell_geo_area
        eff_area += shell_eff_area

    eff_area *= (1 - obstruction_factor)

    return eff_area, geo_area

def calculate_telescope_mass(alphas, radii, z0, mirror_length = 50, density = 8.902, \
                             mirror_thick=0.5, include_h=True):
    zp = linspace(z0,z0 + mirror_length,10001) # z for the paraboloid
    zh = linspace(z0 - mirror_length,z0,10001) # z for the hyperboloid

    if include_h:
        zt = concatenate((zh[:-1],zp)) # z for the full optic, avoiding double counting z0
    else:
        zt = zp
    
    total_vol = 0.0
    
    for i in range(len(alphas)):
        if include_h:
            rs = concatenate((hyperbola_r(zh,z0,alphas[i])[:-1], parabola_r(zp,z0,alphas[i])))
        else:
            rs = parabola_r(zp,z0,alphas[i])
        shell_vol = simps(pi*((rs + mirror_thick)**2 - rs**2),zt) 
        total_vol = total_vol + shell_vol
    return total_vol/1000*density

##############################################################
# Make comparison plots for different designs.
def make_comparison_plot(alphas, radii, z0, r_o, r_i, mirror_length, energy, geo_area, mirror_thick=0.5, \
                         eff_area=None, material=None, mass=None, include_h=True, figure_directory=None):
    home_directory = os.getcwd()
   
    if include_h:
        shell_length = 2 * mirror_length
    else:
        shell_length = mirror_length

    if figure_directory == None:
        figure_directory = home_directory + '/PAO_Strawman_Figure_PDFs'
        # Making this more generalized while we are missing reflectivity data
    try:
        plot_name = 'PAO_z0_' + '{:3.0f}'.format(z0/1000) + '_ro_' + '{:2.0f}'.format(r_o) + \
            '_ml_' + '{:2.1f}'.format(mirror_length) + '_MM_' + material + '.png'
        suptitle_string = 'Summary Plot of Telescope Configuration\nFocal Length: ' + \
            '{:3.0f}'.format(z0/1000) + ' m, Radii: {:2.0f}-{:2.0f}'.format(r_o,r_i) + \
                ' mm, Shell Length: ' + '{:2.1f}'.format(shell_length) + \
                    ' mm, Material = ' + material
    except:
        plot_name = 'PAO_z0_' + '{:3.0f}'.format(z0/1000) + '_ro_' + '{:2.0f}'.format(r_o) + \
            '_ri_' + '{:2.0f}'.format(r_i) + '_ml_' + '{:2.1f}'.format(mirror_length) + '.pdf'
        suptitle_string = 'Summary Plot of Telescope Configuration\nFocal Length: ' + \
            '{:3.0f}'.format(z0/1000) + ' m, Radii: {:2.0f}-{:2.0f}'.format(r_o,r_i) + \
                ' mm, Shell Length: ' + '{:2.1f}'.format(shell_length) + \
                    ' mm' # listing full mirror length
    
    fig, (ax1,ax2) = plt.subplots(1,2,figsize = (16,8))
    
    # The z-axis coordinates of the paraboloid and hyperboloid mirror segments
    z_ps = linspace(z0,z0 + mirror_length,10001)
    z_hs = linspace(z0,z0 - mirror_length,10001)
    
    # Plotting mirror segments and shells
    for i in range(len(alphas)):
        ax1.plot(parabola_r(z_ps,z0,alphas[i]),z_ps/1000,'r-', linewidth=0.4)
        ax1.plot(-parabola_r(z_ps,z0,alphas[i]),z_ps/1000,'r-', linewidth=0.4)
        if include_h:
            ax1.plot(hyperbola_r(z_hs,z0,alphas[i]),z_hs/1000,'g-', linewidth=0.4)
            ax1.plot(-hyperbola_r(z_hs,z0,alphas[i]),z_hs/1000,'g-', linewidth=0.4)
        else:
            continue

    # Formatting the telescope optics plot     
    ax1.set_xlabel('Radial Dimension (mm)', fontsize=16)
    ax1.set_ylabel('Optical Axis Dimension (m)', fontsize=16)
    ax1.set_title('Telescope Envelope', fontsize=18)
    ax1.set_xlim(-300,300) # the maximum radius is 250 mm
    if include_h:
        ax1.set_ylim(z0/1000 - (mirror_length + 15)/1000, z0/1000 + (mirror_length + 15)/1000)
    else:
        ax1.set_ylim(z0/1000 - 15/1000, z0/1000 + (mirror_length + 15)/1000)

    # Calculating the spacing between shells
    spacing = diff(radii) - mirror_thick

    # Printing shell spacing and number of shells in telescope plot
    ax1.text(0.5,0.035, 'Shell spacing: average ' + '{:4.3f}'.format(mean(spacing)) + \
             ' mm; range [{:4.3f},{:4.3f}] mm'.format(min(spacing),max(spacing)), \
             horizontalalignment = 'center', verticalalignment = 'center', transform = ax1.transAxes)
    ax1.text(0.5,0.01, 'Number of shells: {}'.format(len(radii)), \
             horizontalalignment = 'center', verticalalignment = 'center', transform = ax1.transAxes)
    
    # If optics mass is provided, printing that information in telescope plot
    try:
        ax1.text(0.5,0.97,'Mass: ' + '{:4.3f}'.format(mass/1000) + ' kg',\
                 horizontalalignment = 'center', verticalalignment = 'center', transform = ax1.transAxes)
    except:
        pass
    
    # Plotting the effective area if provided, or the geometric area if no effective area given    
    try:
        ax2.plot(energy,eff_area/100)
    except:
        ax2.plot(energy,geo_area/100)

    # Formatting the effective area plot
    ax2.text(0.99,0.09,'Geometric Area: ' + '{:4.1f}'.format(geo_area[0]/100) + r' $cm^2$',\
            horizontalalignment = 'right',verticalalignment = 'center',transform = ax2.transAxes)
    ax2.axvline(511.0,linestyle='--',c='xkcd:bright magenta',label='511 keV')
    ax2.legend(loc='lower right',fontsize=12)
    ax2.set_xlabel('Photon Energy (keV)', fontsize=16)
    ax2.set_ylabel(r'Effective Area ($cm^2$)', fontsize=16)
    ax2.set_title('Effective Area as a Function of Energy', fontsize=18)
    # ax2.xticks(fontsize=12)
    
    plt.subplots_adjust(top = 0.85)
    plt.suptitle(suptitle_string, y = 0.97, fontsize = 24)
    
    os.chdir(figure_directory)
    plt.tight_layout()
    plt.savefig(plot_name)
    plt.close()
    os.chdir(home_directory)

##############################################################
# Parameter scan for different designs.
def run_full_parameterization(z0s, r_outers, r_inners, mirror_lengths, mirror_thick, energy, mirror_materials=None, \
                              include_h=True, figure_directory=None):
    for z0 in z0s:
        for r_o in r_outers:
            for mirror_length in mirror_lengths:
                for r_i in r_inners:
                    
                    alphas,radii = calculate_full_shell_params(r_i, r_o, z0, \
                                                               mirror_length = mirror_length, \
                                                                mirror_thick=mirror_thick)
                    mass = calculate_telescope_mass(alphas,radii,z0,mirror_thick=mirror_thick,\
                                                    mirror_length=mirror_length, include_h=include_h)
                    
                    if mirror_materials == None:
                        geo_area = calculate_geo_area(alphas,radii,z0,mirror_length = mirror_length,\
                                                  energy=energy)
                        make_comparison_plot(alphas, radii, z0, r_o, mirror_length, mass=mass, \
                                             geo_area=geo_area, energy=energy, figure_directory=figure_directory)                    
                    else:
                        '''        
                        for material in mirror_materials:
        
                            if material == 'Ni':
                                area = calculate_eff_area(alphas,radii,z0,energy=energy,
                                                          mirror_length = mirror_length,\
                                                          ref_file = 'NiMirror_ReflectivityData.npy')
                            if material == 'Pt':
                                area = calculate_eff_area(alphas,radii,z0,energy=energy,\
                                                          mirror_length = mirror_length,\
                                                            ref_file = 'PtMirror_ReflectivityData.npy')
                            if material == 'Ir':
                                area = calculate_eff_area(alphas,radii,z0,energy=energy,\
                                                          mirror_length = mirror_length,\
                                                            ref_file = 'IrMirror_ReflectivityData.npy')
                            
                            make_comparison_plot(alphas,radii,z0,r_o,material,mirror_length,mass,area,energy)
                        '''
                        eff_area, geo_area = calculate_eff_area(alphas, radii, z0, energy=energy, \
                                                  mirror_length=mirror_length, ref_file=mirror_materials, \
                                                    include_h=include_h)
                        # pdb.set_trace()
                        make_comparison_plot(alphas, radii, z0, r_o, r_i, geo_area=geo_area, \
                                            mirror_length=mirror_length, mass=mass, eff_area=eff_area, \
                                            energy=energy, include_h=include_h, figure_directory=figure_directory)