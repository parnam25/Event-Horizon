# config.py
import math

class Config:
    # Physical Constants in code units (G = c = M = 1)
    M = 1.0          # Mass of the black hole
    a = 0.0          # Spin parameter (dimensionless, -0.99 to 0.99)
    
    # Rendering resolution
    width = 1280
    height = 720
    
    # Ray tracer / Geodesic integrator limits
    max_steps = 400
    initial_h = 0.4
    r_max = 100.0     # Radius to assume photon escaped to infinity
    r_min_margin = 0.002 # Margin above horizon to terminate ray (captured)
    
    # RK45 tolerances
    atol = 1e-6
    rtol = 1e-6
    
    # Camera settings
    cam_radius = 25.0
    cam_theta = math.pi / 2.0 - 0.15  # Tilted slightly above disk plane
    cam_phi = 0.0
    cam_fov = 60.0                     # Field of view in degrees
    cam_speed = 0.2
    cam_mouse_sensitivity = 0.003
    
    # Accretion disk settings
    disk_r_in = 6.0                    # Inner radius (6.0 for Schwarzschild ISCO)
    disk_r_out = 22.0                  # Outer radius
    disk_temp_scale = 6500.0           # Effective peak temperature in Kelvin
    disk_color_boost = 1.5             # Multiplier for color intensity
    
    # Post-processing settings
    exposure = 1.15
    gamma = 2.2
    enable_bloom = True
    bloom_intensity = 0.20
    bloom_radius = 5                   # Blur radius in pixels
    cinematic_mode = True
    recording_mode = False
    show_help = True
    render_mode = 1
    
    # Performance / Method switches
    use_analytical = True              # Use exact analytical derivatives for Schwarzschild (a=0)
    super_sampling = 1                 # 1 for normal, 2 for 2x2 SSAA (anti-aliasing)
    
    @staticmethod
    def get_isco(a_val):
        """Calculate the Innermost Stable Circular Orbit (ISCO) radius for spin `a`."""
        a = a_val
        if abs(a) > 0.999:
            a = 0.999 * (1.0 if a >= 0 else -1.0)
        # Z1 and Z2 coefficients
        z1 = 1.0 + (1.0 - a**2)**(1/3) * ((1.0 + a)**(1/3) + (1.0 - a)**(1/3))
        z2 = math.sqrt(3.0 * a**2 + z1**2)
        # Sign determines prograde (-) vs retrograde (+) orbit
        # We assume prograde disk rotation relative to black hole spin
        r_isco = 3.0 + z2 - math.sqrt((3.0 - z1) * (3.0 + z1 + 2.0 * z2))
        return r_isco
