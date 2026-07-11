# geodesic.py
import taichi as ti
from metrics import geodesic_rhs

@ti.func
def rk45_step(pos, mom, E, h, a, M, use_analytical, atol, rtol, has_v1, v1_in, dp1_in):
    """
    Performs a single candidate RK45 (Dormand-Prince) integration step using constant energy E.
    Supports FSAL optimization.
    Returns: (next_pos, next_mom, error, v7, dp7)
    """
    a21 = 0.2
    
    a31 = 0.075
    a32 = 0.225
    
    a41 = 44.0 / 45.0
    a42 = -56.0 / 15.0
    a43 = 32.0 / 9.0
    
    a51 = 19372.0 / 6561.0
    a52 = -25360.0 / 2187.0
    a53 = 64448.0 / 6561.0
    a54 = -212.0 / 729.0
    
    a61 = 9017.0 / 3168.0
    a62 = -355.0 / 33.0
    a63 = 46732.0 / 5247.0
    a64 = 49.0 / 176.0
    a65 = -5103.0 / 18656.0
    
    a71 = 35.0 / 384.0
    a72 = 0.0
    a73 = 500.0 / 1113.0
    a74 = 125.0 / 192.0
    a75 = -2187.0 / 6784.0
    a76 = 11.0 / 84.0
    
    d1 = 71.0 / 57600.0
    d2 = 0.0
    d3 = -71.0 / 16695.0
    d4 = 71.0 / 1920.0
    d5 = -17253.0 / 339200.0
    d6 = 22.0 / 525.0
    d7 = -1.0 / 40.0

    # Evaluate stage 1 (FSAL optimization)
    v1 = v1_in
    dp1 = dp1_in
    if not has_v1:
        v1, dp1 = geodesic_rhs(pos, mom, E, a, M, use_analytical)
    
    pos2 = pos + h * a21 * v1
    mom2 = mom + h * a21 * dp1
    v2, dp2 = geodesic_rhs(pos2, mom2, E, a, M, use_analytical)
    
    pos3 = pos + h * (a31 * v1 + a32 * v2)
    mom3 = mom + h * (a31 * dp1 + a32 * dp2)
    v3, dp3 = geodesic_rhs(pos3, mom3, E, a, M, use_analytical)
    
    pos4 = pos + h * (a41 * v1 + a42 * v2 + a43 * v3)
    mom4 = mom + h * (a41 * dp1 + a42 * dp2 + a43 * dp3)
    v4, dp4 = geodesic_rhs(pos4, mom4, E, a, M, use_analytical)
    
    pos5 = pos + h * (a51 * v1 + a52 * v2 + a53 * v3 + a54 * v4)
    mom5 = mom + h * (a51 * dp1 + a52 * dp2 + a53 * dp3 + a54 * dp4)
    v5, dp5 = geodesic_rhs(pos5, mom5, E, a, M, use_analytical)
    
    pos6 = pos + h * (a61 * v1 + a62 * v2 + a63 * v3 + a64 * v4 + a65 * v5)
    mom6 = mom + h * (a61 * dp1 + a62 * dp2 + a63 * dp3 + a64 * dp4 + a65 * dp5)
    v6, dp6 = geodesic_rhs(pos6, mom6, E, a, M, use_analytical)
    
    pos7 = pos + h * (a71 * v1 + a72 * v2 + a73 * v3 + a74 * v4 + a75 * v5 + a76 * v6)
    mom7 = mom + h * (a71 * dp1 + a72 * dp2 + a73 * dp3 + a74 * dp4 + a75 * dp5 + a76 * dp6)
    v7, dp7 = geodesic_rhs(pos7, mom7, E, a, M, use_analytical)
    
    # Compute error
    err = 0.0
    for i in ti.static(range(3)):
        err_pos_i = h * (d1 * v1[i] + d3 * v3[i] + d4 * v4[i] + d5 * v5[i] + d6 * v6[i] + d7 * v7[i])
        err_mom_i = h * (d1 * dp1[i] + d3 * dp3[i] + d4 * dp4[i] + d5 * dp5[i] + d6 * dp6[i] + d7 * dp7[i])
        
        scale_pos = atol + rtol * ti.max(ti.abs(pos[i]), ti.abs(pos7[i]))
        scale_mom = atol + rtol * ti.max(ti.abs(mom[i]), ti.abs(mom7[i]))
        
        err = ti.max(err, ti.abs(err_pos_i) / scale_pos)
        err = ti.max(err, ti.abs(err_mom_i) / scale_mom)
        
    return pos7, mom7, err, v7, dp7

@ti.func
def check_disk_intersection(pos_old, pos_new, r_in, r_out):
    """
    Checks if a geodesic step crosses the accretion disk plane (z = 0)
    between the inner and outer radii.
    Returns: (hit, intersection_pos, t_int)
    """
    hit = False
    int_pos = ti.Vector([0.0, 0.0, 0.0])
    t_int = 0.0
    
    # Intersection occurs if the sign of z changes
    if pos_old[2] * pos_new[2] <= 0.0 and pos_old[2] != pos_new[2]:
        # Linear interpolation parameter t in [0, 1]
        t_int = -pos_old[2] / (pos_new[2] - pos_old[2])
        
        # Intersection coordinate
        int_pos = pos_old + t_int * (pos_new - pos_old)
        
        # Check radial boundaries in the xy-plane
        r_val = ti.sqrt(int_pos[0]*int_pos[0] + int_pos[1]*int_pos[1])
        if r_in <= r_val and r_val <= r_out:
            hit = True
            
    return hit, int_pos, t_int
