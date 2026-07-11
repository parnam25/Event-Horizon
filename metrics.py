# metrics.py
import taichi as ti

@ti.func
def get_inverse_metric(pos, a, M):
    """
    Computes the inverse metric g^mu^nu in Cartesian Kerr-Schild coordinates.
    Highly optimized for Schwarzschild (a=0) and arithmetic-reduced for Kerr.
    """
    x, y, z = pos[0], pos[1], pos[2]
    
    f = 0.0
    lx = 0.0
    ly = 0.0
    lz = 0.0
    
    if a == 0.0:
        r2 = x*x + y*y + z*z
        r = ti.sqrt(ti.max(1e-6, r2))
        f = 2.0 * M / r
        lx = x / r
        ly = y / r
        lz = z / r
    else:
        sigma = x*x + y*y + z*z - a*a
        det = ti.sqrt(ti.max(0.0, sigma*sigma + 4.0*a*a*z*z))
        r2 = 0.5 * (sigma + det)
        r = ti.sqrt(ti.max(1e-6, r2))
        f = 2.0 * M * r * r * r / (r*r*r*r + a*a*z*z)
        r2_a2 = r*r + a*a
        lx = (r * x + a * y) / r2_a2
        ly = (r * y - a * x) / r2_a2
        lz = z / r
        
    flx = f * lx
    fly = f * ly
    flz = f * lz
    
    g00 = -1.0 - f
    g01 = flx
    g02 = fly
    g03 = flz
    g11 = 1.0 - flx * lx
    g12 = -flx * ly
    g13 = -flx * lz
    g22 = 1.0 - fly * ly
    g23 = -fly * lz
    g33 = 1.0 - flz * lz
    
    g_inv = ti.Matrix([
        [g00, g01, g02, g03],
        [g01, g11, g12, g13],
        [g02, g12, g22, g23],
        [g03, g13, g23, g33]
    ])
    
    return g_inv

@ti.func
def get_metric(pos, a, M):
    """
    Computes the covariant metric g_mu_nu in Cartesian Kerr-Schild coordinates.
    Highly optimized for Schwarzschild (a=0) and arithmetic-reduced for Kerr.
    """
    x, y, z = pos[0], pos[1], pos[2]
    
    f = 0.0
    lx = 0.0
    ly = 0.0
    lz = 0.0
    
    if a == 0.0:
        r2 = x*x + y*y + z*z
        r = ti.sqrt(ti.max(1e-6, r2))
        f = 2.0 * M / r
        lx = x / r
        ly = y / r
        lz = z / r
    else:
        sigma = x*x + y*y + z*z - a*a
        det = ti.sqrt(ti.max(0.0, sigma*sigma + 4.0*a*a*z*z))
        r2 = 0.5 * (sigma + det)
        r = ti.sqrt(ti.max(1e-6, r2))
        f = 2.0 * M * r * r * r / (r*r*r*r + a*a*z*z)
        r2_a2 = r*r + a*a
        lx = (r * x + a * y) / r2_a2
        ly = (r * y - a * x) / r2_a2
        lz = z / r
        
    flx = f * lx
    fly = f * ly
    flz = f * lz
    
    g00 = -1.0 + f
    g01 = flx
    g02 = fly
    g03 = flz
    g11 = 1.0 + flx * lx
    g12 = flx * ly
    g13 = flx * lz
    g22 = 1.0 + fly * ly
    g23 = fly * lz
    g33 = 1.0 + flz * lz
    
    g = ti.Matrix([
        [g00, g01, g02, g03],
        [g01, g11, g12, g13],
        [g02, g12, g22, g23],
        [g03, g13, g23, g33]
    ])
    
    return g

@ti.func
def get_metric_derivatives_forward(pos, g_inv, a, M):
    """
    Computes dg^mu^nu / dx^i using forward differences.
    Reuses the already evaluated g_inv(pos) to reduce calls to 3 (down from 6).
    """
    h = 1e-5
    dg_dx = (get_inverse_metric(pos + ti.Vector([h, 0.0, 0.0]), a, M) - g_inv) / h
    dg_dy = (get_inverse_metric(pos + ti.Vector([0.0, h, 0.0]), a, M) - g_inv) / h
    dg_dz = (get_inverse_metric(pos + ti.Vector([0.0, 0.0, h]), a, M) - g_inv) / h
    return dg_dx, dg_dy, dg_dz

@ti.func
def solve_initial_energy(pos, mom, a, M):
    """
    Solves for the initial conserved photon energy E from the null condition H = 0.
    """
    g_inv = get_inverse_metric(pos, a, M)
    E_coef = g_inv[0, 0]
    p_dot_g0 = g_inv[0, 1] * mom[0] + g_inv[0, 2] * mom[1] + g_inv[0, 3] * mom[2]
    
    p_g_p = (
        g_inv[1, 1] * mom[0] * mom[0] + 2.0 * g_inv[1, 2] * mom[0] * mom[1] + 2.0 * g_inv[1, 3] * mom[0] * mom[2] +
        g_inv[2, 2] * mom[1] * mom[1] + 2.0 * g_inv[2, 3] * mom[1] * mom[2] +
        g_inv[3, 3] * mom[2] * mom[2]
    )
    
    det = p_dot_g0 * p_dot_g0 - E_coef * p_g_p
    E = 1.0
    if det >= 0.0:
        E = (p_dot_g0 - ti.sqrt(det)) / E_coef
        
    if E <= 0.0 or ti.math.isnan(E):
        E = 1.0
        
    return E

@ti.func
def geodesic_rhs(pos, mom, E, a, M, use_analytical):
    """
    Computes dx^i / dlambda and dp_i / dlambda for photon geodesics using a constant energy parameter E.
    """
    g_inv = get_inverse_metric(pos, a, M)

    # Velocity dx^i / dlambda = -E * g^0i + g^ij * p_j
    vel = ti.Vector([0.0, 0.0, 0.0])
    vel[0] = -E * g_inv[0, 1] + g_inv[1, 1] * mom[0] + g_inv[1, 2] * mom[1] + g_inv[1, 3] * mom[2]
    vel[1] = -E * g_inv[0, 2] + g_inv[2, 1] * mom[0] + g_inv[2, 2] * mom[1] + g_inv[2, 3] * mom[2]
    vel[2] = -E * g_inv[0, 3] + g_inv[3, 1] * mom[0] + g_inv[3, 2] * mom[1] + g_inv[3, 3] * mom[2]
    
    # Momentum derivative dp_i / dlambda
    dp = ti.Vector([0.0, 0.0, 0.0])
    
    if use_analytical and a == 0.0:
        # Exact analytical derivatives for Schwarzschild Kerr-Schild
        r2 = pos[0]*pos[0] + pos[1]*pos[1] + pos[2]*pos[2]
        r = ti.sqrt(ti.max(1e-6, r2))
        f = 2.0 * M / r
        x_dot_p = pos[0]*mom[0] + pos[1]*mom[1] + pos[2]*mom[2]
        
        for i in ti.static(range(3)):
            dg00_dxi = f * pos[i] / r2
            dg0j_dxi_p_j = f * (mom[i] / r - 2.0 * pos[i] * x_dot_p / (r2 * r))
            dgjk_dxi_pj_pk = -(f / r) * (2.0 * mom[i] * x_dot_p / r - 3.0 * pos[i] * x_dot_p * x_dot_p / (r2 * r))
            
            dp[i] = -0.5 * (dg00_dxi * E * E - 2.0 * dg0j_dxi_p_j * E + dgjk_dxi_pj_pk)
    else:
        # Forward difference numerical derivatives for Kerr (reusing g_inv)
        dg_dx, dg_dy, dg_dz = get_metric_derivatives_forward(pos, g_inv, a, M)
        for i in ti.static(range(3)):
            dg_dxi = ti.Matrix.zero(float, 4, 4)
            if i == 0: dg_dxi = dg_dx
            elif i == 1: dg_dxi = dg_dy
            else: dg_dxi = dg_dz
            
            dg00_dxi = dg_dxi[0, 0]
            dg0j_dxi_p_j = dg_dxi[0, 1] * mom[0] + dg_dxi[0, 2] * mom[1] + dg_dxi[0, 3] * mom[2]
            dgjk_dxi_pj_pk = (
                dg_dxi[1, 1] * mom[0] * mom[0] + 2.0 * dg_dxi[1, 2] * mom[0] * mom[1] + 2.0 * dg_dxi[1, 3] * mom[0] * mom[2] +
                dg_dxi[2, 2] * mom[1] * mom[1] + 2.0 * dg_dxi[2, 3] * mom[1] * mom[2] +
                dg_dxi[3, 3] * mom[2] * mom[2]
            )
            
            dp[i] = -0.5 * (dg00_dxi * E * E - 2.0 * dg0j_dxi_p_j * E + dgjk_dxi_pj_pk)
            
    return vel, dp

@ti.func
def get_redshift(pos, mom, E, a, M):
    """
    Computes the exact general relativistic redshift factor g = nu_obs / nu_emit
    for a Keplerian accretion disk in the equatorial plane.
    """
    x, y = pos[0], pos[1]
    r = ti.sqrt(x*x + y*y)
    
    # Keplerian angular velocity in Kerr spacetime (prograde)
    Omega = 0.0
    if r > 1e-3:
        Omega = ti.math.sqrt(M) / (r * ti.math.sqrt(r) + a * ti.math.sqrt(M))
        
    # Velocity vector in Cartesian coordinates
    vx = -Omega * y
    vy = Omega * x
    
    # Evaluate metric at emission position
    g = get_metric(pos, a, M)
    
    # Normalization factor U^0 for emitter four-velocity U^mu = U^0 (1, vx, vy, 0)
    # g_mu_nu * U^mu * U^nu = -1
    # (U^0)^2 * (g_00 + 2 * g_0i * v^i + g_ij * v^i * v^j) = -1
    denom = -(g[0, 0] + 2.0 * (g[0, 1] * vx + g[0, 2] * vy) + 
              g[1, 1] * vx * vx + 2.0 * g[1, 2] * vx * vy + g[2, 2] * vy * vy)
              
    U0 = 1.0 / ti.sqrt(ti.max(1e-6, denom))
    
    # p.v = p_x * v_x + p_y * v_y
    p_dot_v = mom[0] * vx + mom[1] * vy
    
    # Redshift factor g_factor
    g_factor = 1.0 / (U0 * (1.0 - p_dot_v / E))
    
    return g_factor
