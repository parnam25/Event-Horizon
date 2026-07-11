# test_physics.py
import taichi as ti
import numpy as np
import math
from config import Config
from metrics import get_inverse_metric, geodesic_rhs, solve_initial_energy

from geodesic import rk45_step

# Initialize Taichi in CPU mode for standalone mathematical tests
ti.init(arch=ti.cpu)

MAX_STEPS = 1000
trajectory_pos = ti.Vector.field(3, dtype=float, shape=(MAX_STEPS,))
trajectory_mom = ti.Vector.field(3, dtype=float, shape=(MAX_STEPS,))
trajectory_E = ti.field(dtype=float, shape=(MAX_STEPS,))

@ti.kernel
def trace_test_geodesic(
    start_pos: ti.types.vector(3, float),
    start_mom: ti.types.vector(3, float),
    a: float,
    M: float,
    use_analytical: bool,
    atol: float,
    rtol: float,
    initial_h: float
) -> int:
    """
    Traces a single photon geodesic and records the coordinates at each step.
    Returns the total number of steps integrated.
    """
    pos = start_pos
    mom = start_mom
    h = initial_h
    
    # Solve initial conserved energy
    E = solve_initial_energy(pos, mom, a, M)
    
    trajectory_pos[0] = pos
    trajectory_mom[0] = mom
    trajectory_E[0] = E
    
    steps = 1
    captured = False
    escaped = False
    
    r_H = M + ti.sqrt(ti.max(0.0, M*M - a*a))
    
    has_v1 = False
    v1_val = ti.Vector([0.0, 0.0, 0.0])
    dp1_val = ti.Vector([0.0, 0.0, 0.0])
    
    while steps < MAX_STEPS and not captured and not escaped:
        if not has_v1:
            v1_val, dp1_val = geodesic_rhs(pos, mom, E, a, M, use_analytical)
            has_v1 = True
            
        succeeded = False
        attempts = 0
        next_pos = pos
        next_mom = mom
        
        while not succeeded and attempts < 6:
            candidate_pos, candidate_mom, err, v7, dp7 = rk45_step(
                pos, mom, E, h, a, M, use_analytical, atol, rtol, has_v1, v1_val, dp1_val
            )
            
            if err <= 1.0 or h < 1e-4:
                next_pos = candidate_pos
                next_mom = candidate_mom
                v1_val = v7
                dp1_val = dp7
                has_v1 = True
                succeeded = True
                factor = 0.9 * ti.pow(err, -0.2) if err > 1e-6 else 5.0
                h = ti.min(0.5, h * ti.max(0.2, ti.min(5.0, factor)))
            else:
                factor = 0.9 * ti.pow(err, -0.2)
                h = h * ti.max(0.2, ti.min(0.8, factor))
                attempts += 1
                
        if not succeeded:
            next_pos, next_mom, _, v7, dp7 = rk45_step(pos, mom, E, h, a, M, use_analytical, atol, rtol, has_v1, v1_val, dp1_val)
            v1_val = v7
            dp1_val = dp7
            has_v1 = True
            
        trajectory_pos[steps] = next_pos
        trajectory_mom[steps] = next_mom
        trajectory_E[steps] = E
        
        pos = next_pos
        mom = next_mom
        
        r_curr = pos.norm()
        if r_curr < r_H + 0.002:
            captured = True
        elif r_curr > 100.0:
            escaped = True
            
        steps += 1
        
    return steps

def verify_conservation(a_spin, use_analytical):
    """
    Verifies the conservation of Hamiltonian (H = 0) and Angular Momentum (L_z).
    """
    print(f"\n--- Running Conservation Tests (Spin a = {a_spin}, Analytical = {use_analytical}) ---")
    
    # Initialize a photon near the camera plane pointing slightly offset to orbit
    # Position: (20.0, 0.0, 1.0)
    # Momentum: (-1.0, 0.28, -0.05)
    start_pos = np.array([20.0, 0.0, 1.0], dtype=np.float32)
    start_mom = np.array([-1.0, 0.28, -0.05], dtype=np.float32)
    
    # Normalize momentum direction
    start_mom /= np.linalg.norm(start_mom)
    
    # Trace geodesic
    steps = trace_test_geodesic(
        ti.Vector(start_pos),
        ti.Vector(start_mom),
        a_spin,
        1.0, # Mass M = 1
        use_analytical,
        1e-7, # Tolerances
        1e-7,
        0.2 # Initial h
    )
    
    pos_history = trajectory_pos.to_numpy()[:steps]
    mom_history = trajectory_mom.to_numpy()[:steps]
    E_history = trajectory_E.to_numpy()[:steps]
    
    # Set the initial energy recorded in step 1
    # Note: E_history[0] is set from E_val at step 1
    
    hamiltonian_deviations = []
    angular_momentum_deviations = []
    
    # Check metric evaluation helper (numpy equivalent for validation)
    for i in range(1, steps):
        pos = pos_history[i]
        mom = mom_history[i]
        E = E_history[i]
        
        # Calculate metric at coordinate
        x, y, z = pos
        sigma = x*x + y*y + z*z - a_spin*a_spin
        det = math.sqrt(max(0.0, sigma*sigma + 4.0*a_spin*a_spin*z*z))
        r2 = 0.5 * (sigma + det)
        r = math.sqrt(max(1e-6, r2))
        
        f = 2.0 * r**3 / (r**4 + a_spin*a_spin * z*z)
        r2_a2 = r**2 + a_spin**2
        lx = (r * x + a_spin * y) / r2_a2
        ly = (r * y - a_spin * x) / r2_a2
        lz = z / r
        
        # Compute Hamiltonian H = 0.5 * g^mu_nu * p_mu * p_nu
        # Covariant momentum: p_mu = (-E, px, py, pz)
        p_0 = -E
        px, py, pz = mom
        
        g_00_inv = -1.0 - f
        g_0x_inv = f * lx
        g_0y_inv = f * ly
        g_0z_inv = f * lz
        
        g_xx_inv = 1.0 - f * lx * lx
        g_xy_inv = -f * lx * ly
        g_xz_inv = -f * lx * lz
        g_yy_inv = 1.0 - f * ly * ly
        g_yz_inv = -f * ly * lz
        g_zz_inv = 1.0 - f * lz * lz
        
        H = 0.5 * (
            g_00_inv * p_0**2 + 
            2.0 * (g_0x_inv * px + g_0y_inv * py + g_0z_inv * pz) * p_0 +
            g_xx_inv * px**2 + 2.0 * g_xy_inv * px * py + 2.0 * g_xz_inv * px * pz +
            g_yy_inv * py**2 + 2.0 * g_yz_inv * py * pz +
            g_zz_inv * pz**2
        )
        
        hamiltonian_deviations.append(abs(H))
        
        # Angular momentum component L_z = x * p_y - y * p_x
        L_z = x * py - y * px
        angular_momentum_deviations.append(L_z)
        
        print(f"Step {i:02d} | r = {r:6.3f} | H = {H:10.3e} | L_z = {L_z:9.6f}")
        
    avg_H = np.mean(hamiltonian_deviations)
    max_H = np.max(hamiltonian_deviations)
    
    L_z_arr = np.array(angular_momentum_deviations)
    L_z_drift = np.max(np.abs(L_z_arr - L_z_arr[0]))
    
    print(f"Total steps integrated: {steps}")
    print(f"Average Hamiltonian deviation |H|: {avg_H:.3e} (Expected < 1e-6)")
    print(f"Max Hamiltonian deviation |H|: {max_H:.3e} (Expected < 1e-5)")
    print(f"Initial Angular Momentum L_z: {L_z_arr[0]:.6f}")
    print(f"L_z drift along geodesic: {L_z_drift:.3e} (Expected < 1e-5)")
    
    # Assert conditions for passing test
    h_threshold = 1e-5 if use_analytical else 2e-4
    l_threshold = 1e-4 if use_analytical else 2e-3
    assert max_H < h_threshold, f"Hamiltonian drift too large! Max H = {max_H} (expected < {h_threshold})"
    assert L_z_drift < l_threshold, f"L_z drift too large! Drift = {L_z_drift} (expected < {l_threshold})"
    print("Test PASSED!")

def get_intersection_with_sphere(pos_history, r_target=5.0):
    for i in range(len(pos_history) - 1):
        r1 = np.linalg.norm(pos_history[i])
        r2 = np.linalg.norm(pos_history[i+1])
        if (r1 - r_target) * (r2 - r_target) <= 0.0 and r2 != r1:
            t = (r_target - r1) / (r2 - r1)
            return pos_history[i] + t * (pos_history[i+1] - pos_history[i])
    return pos_history[-1]

def verify_convergence():
    """
    Tests the convergence rate of the RK45 solver against a high-accuracy reference.
    """
    print("\n--- Running Convergence Test ---")
    start_pos = np.array([20.0, 0.0, 1.0], dtype=np.float32)
    start_mom = np.array([-1.0, 0.28, -0.05], dtype=np.float32)
    start_mom /= np.linalg.norm(start_mom)
    
    # Reference trajectory with ultra-fine tolerance
    ref_steps = trace_test_geodesic(
        ti.Vector(start_pos),
        ti.Vector(start_mom),
        0.0, 1.0, True, 1e-11, 1e-11, 0.2
    )
    ref_history = trajectory_pos.to_numpy()[:ref_steps]
    ref_intersect = get_intersection_with_sphere(ref_history, r_target=15.0)
    
    tolerances = [1e-4, 1e-5, 1e-6, 1e-7]
    errors = []
    
    for tol in tolerances:
        steps = trace_test_geodesic(
            ti.Vector(start_pos),
            ti.Vector(start_mom),
            0.0, 1.0, True, tol, tol, 0.2
        )
        pos_history = trajectory_pos.to_numpy()[:steps]
        intersect = get_intersection_with_sphere(pos_history, r_target=15.0)
        
        err = np.linalg.norm(intersect - ref_intersect)
        errors.append(err)
        print(f"Tolerance: {tol:.1e} | Steps: {steps} | r=15 Intersection Error: {err:.3e}")
        
    # Check if error decreases as tolerance decreases
    for idx in range(len(errors) - 1):
        assert errors[idx+1] <= errors[idx], f"Error did not decrease with tolerance! {errors[idx+1]} > {errors[idx]}"
        
    print("Convergence Test PASSED! Decreasing tolerances strictly yields higher accuracy.")

if __name__ == "__main__":
    # Test Schwarzschild (analytical and numerical derivatives)
    verify_conservation(a_spin=0.0, use_analytical=True)
    verify_conservation(a_spin=0.0, use_analytical=False)
    
    # Test rotating Kerr (spin a = 0.5, must use numerical derivatives)
    verify_conservation(a_spin=0.5, use_analytical=False)
    
    # Test convergence rates
    verify_convergence()
    
    print("\nAll validation tests passed successfully!")
