# renderer.py
import taichi as ti
import math
from config import Config
from metrics import get_inverse_metric, get_metric, geodesic_rhs, get_redshift, solve_initial_energy
from geodesic import rk45_step

# Pseudo-random generator for the starfield
@ti.func
def pseudo_random(v):
    val = ti.sin(v.dot(ti.Vector([12.9898, 78.233, 45.164]))) * 43758.5453
    return val - ti.floor(val)

@ti.func
def noise2d(p):
    ip = ti.floor(p)
    fp = p - ip
    u = fp * fp * (3.0 - 2.0 * fp)
    
    # 4 corners
    a = pseudo_random(ti.Vector([ip[0], ip[1], 0.0]))
    b = pseudo_random(ti.Vector([ip[0] + 1.0, ip[1], 0.0]))
    c = pseudo_random(ti.Vector([ip[0], ip[1] + 1.0, 0.0]))
    d = pseudo_random(ti.Vector([ip[0] + 1.0, ip[1] + 1.0, 0.0]))
    
    return a + (b - a) * u[0] + (c - a) * u[1] + (a - b - c + d) * u[0] * u[1]

@ti.func
def fbm2d(p, octaves: int):
    val = 0.0
    amp = 0.5
    freq = 1.0
    for o in range(2):
        val += amp * noise2d(p * freq)
        amp *= 0.5
        freq *= 2.0
    return val

@ti.func
def get_starfield_color(direction):
    """
    Generates a procedural, high-density HDR starfield on a sphere with Milky Way density variation.
    """
    phi = ti.atan2(direction[1], direction[0])
    theta = ti.acos(ti.max(-1.0, ti.min(1.0, direction[2])))
    
    # Rotate coordinates slightly to create a tilted galactic plane
    tilted_z = direction[2] * 0.866 - direction[1] * 0.5
    belt_dist = ti.abs(tilted_z)
    
    # Add noise to the belt to make it patchy/turbulent
    belt_noise = fbm2d(ti.Vector([phi * 3.0, theta * 3.0]), 2)
    density_factor = ti.exp(-belt_dist * 5.0) * (0.4 + 0.6 * belt_noise) + 0.1
    
    grid_size = 350.0
    u = phi / (2.0 * math.pi) * grid_size
    v = theta / math.pi * grid_size
    
    cell_u = ti.floor(u)
    cell_v = ti.floor(v)
    
    local_u = u - cell_u
    local_v = v - cell_v
    
    cell_seed = ti.Vector([cell_u, cell_v, 0.0])
    rand_val = pseudo_random(cell_seed)
    
    color = ti.Vector([0.0, 0.0, 0.0])
    
    # Star density threshold is lower inside the Milky Way belt
    threshold = 0.996 - 0.025 * density_factor
    
    if rand_val > threshold:
        offset_u = pseudo_random(cell_seed + ti.Vector([1.0, 2.0, 3.0]))
        offset_v = pseudo_random(cell_seed + ti.Vector([4.0, 5.0, 6.0]))
        
        du = local_u - offset_u
        dv = local_v - offset_v
        dist = ti.sqrt(du*du + dv*dv)
        
        size = 0.04 + 0.14 * pseudo_random(cell_seed + ti.Vector([7.0, 8.0, 9.0]))
        if dist < size:
            # Varying star intensity (brightness)
            brightness = ti.pow(1.0 - dist / size, 2.5) * (1.5 + 20.0 * ti.pow(pseudo_random(cell_seed + ti.Vector([10.0, 11.0, 12.0])), 3.0))
            
            # Star color temperature spectral classes (O, B, A, F, G, K, M)
            star_type = pseudo_random(cell_seed + ti.Vector([13.0, 14.0, 15.0]))
            if star_type < 0.15:
                color = ti.Vector([1.2, 0.5, 0.4]) * brightness  # M-class (Red Giant)
            elif star_type < 0.35:
                color = ti.Vector([1.1, 0.8, 0.6]) * brightness  # K-class (Orange dwarf)
            elif star_type > 0.85:
                color = ti.Vector([0.5, 0.7, 1.4]) * brightness  # O/B-class (Hot Blue Giant)
            elif star_type > 0.70:
                color = ti.Vector([0.8, 0.9, 1.1]) * brightness  # A/F-class (Blue-White)
            else:
                color = ti.Vector([1.0, 1.0, 1.0]) * brightness  # G-class (White/Yellow)
                
    # Procedural nebulous background glow for the Milky Way belt
    nebulous_glow = ti.exp(-belt_dist * 3.5) * (0.005 + 0.02 * belt_noise)
    color += ti.Vector([0.02, 0.012, 0.035]) * nebulous_glow
    
    return color

@ti.func
def blackbody_color(T_K):
    """
    Approximates blackbody color based on Planck's law at temperature T in Kelvin.
    """
    c2_r = 14387.76 / 0.70    # Red wavelength: 700 nm
    c2_g = 14387.76 / 0.5461  # Green wavelength: 546.1 nm
    c2_b = 14387.76 / 0.4358  # Blue wavelength: 435.8 nm
    
    r = 1.0 / (ti.exp(c2_r / ti.max(10.0, T_K)) - 1.0)
    g = 1.0 / (ti.exp(c2_g / ti.max(10.0, T_K)) - 1.0)
    b = 1.0 / (ti.exp(c2_b / ti.max(10.0, T_K)) - 1.0)
    
    # Scale intensity for color visibility
    scale = 10000.0
    return ti.Vector([r * scale * 1.0, g * scale * 0.85, b * scale * 1.15])


@ti.data_oriented
class Renderer:
    def __init__(self, config):
        self.width = config.width
        self.height = config.height
        
        # Allocating Taichi fields in Structure-of-Arrays (SoA) layout
        self.pixels_hdr = ti.Vector.field(3, dtype=float, shape=(self.width, self.height))
        self.blur_temp = ti.Vector.field(3, dtype=float, shape=(self.width, self.height))
        self.blur_final = ti.Vector.field(3, dtype=float, shape=(self.width, self.height))
        self.pixels_srgb = ti.Vector.field(3, dtype=float, shape=(self.width, self.height))
        
        # Spherical starfield texture mapping
        self.starfield_tex = ti.Vector.field(3, dtype=float, shape=(2048, 1024))

    @ti.kernel
    def precompute_starfield(self):
        for u_idx, v_idx in self.starfield_tex:
            # Map grid coordinates to spherical angles
            phi = (float(u_idx) / 2048.0) * 2.0 * math.pi - math.pi
            theta = (float(v_idx) / 1024.0) * math.pi
            
            # Spherical coordinate direction vector
            dir = ti.Vector([
                ti.sin(theta) * ti.cos(phi),
                ti.sin(theta) * ti.sin(phi),
                ti.cos(theta)
            ])
            self.starfield_tex[u_idx, v_idx] = get_starfield_color(dir)

    @ti.kernel
    def draw_loading_screen(self, progress: float):
        for i, j in self.pixels_srgb:
            # Dark grid background
            val = 0.04
            if i % 40 == 0 or j % 40 == 0:
                val = 0.07
            color = ti.Vector([val, val, val])
            
            # Progress bar center
            cx = float(self.width) / 2.0
            cy = float(self.height) / 2.0
            
            dx = float(i) - cx
            dy = float(j) - cy
            
            # Outer frame: 404 x 34
            if ti.abs(dx) < 202.0 and ti.abs(dy) < 17.0:
                if ti.abs(dx) > 200.0 or ti.abs(dy) > 15.0:
                    color = ti.Vector([0.0, 0.7, 0.7]) # Cyan border
                    
            # Inner bar: 396 x 26
            if ti.abs(dx) < 198.0 and ti.abs(dy) < 13.0:
                bar_x = -198.0 + 396.0 * progress
                if float(i) - cx < bar_x:
                    color = ti.Vector([0.0, 0.45, 0.45]) # Cyan progress fill
                    
            self.pixels_srgb[i, j] = color

    @ti.kernel
    def trace_rays_kernel(
        self,
        cam_pos: ti.types.vector(3, float),
        cam_forward: ti.types.vector(3, float),
        cam_right: ti.types.vector(3, float),
        cam_up: ti.types.vector(3, float),
        fov: float,
        a: float,
        M: float,
        max_steps: int,
        initial_h: float,
        r_max: float,
        r_min_margin: float,
        atol: float,
        rtol: float,
        use_analytical: bool,
        disk_r_in: float,
        disk_r_out: float,
        disk_temp_scale: float,
        disk_color_boost: float,
        current_time: float,
        render_mode: int
    ):
        fov_tan = ti.math.tan(fov * 0.5 * math.pi / 180.0)
        
        for i, j in self.pixels_hdr:
            dx = (float(i) + 0.5 - 0.5 * self.width) / self.height * 2.0 * fov_tan
            dy = (float(j) + 0.5 - 0.5 * self.height) / self.height * 2.0 * fov_tan
            
            k = dx * cam_right + dy * cam_up + cam_forward
            k_dir = k.normalized()
            
            pos = cam_pos
            mom = k_dir
            h = initial_h
            
            E = solve_initial_energy(pos, mom, a, M)
            
            color = ti.Vector([0.0, 0.0, 0.0])
            
            steps = 0
            captured = False
            escaped = False
            disk_hit = False
            
            r_H = M + ti.sqrt(ti.max(0.0, M*M - a*a))
            
            # FSAL integration caches
            has_v1 = False
            v1_val = ti.Vector([0.0, 0.0, 0.0])
            dp1_val = ti.Vector([0.0, 0.0, 0.0])
            
            # Diagnostics tracking
            min_r = 1e10
            disk_color = ti.Vector([0.0, 0.0, 0.0])
            transmittance = 1.0
            g_val = 1.0
            has_hit_disk = False
            
            next_pos = pos
            next_mom = mom
            
            while steps < max_steps and not captured and not escaped and not disk_hit:
                # Cache stage 1 if needed
                if not has_v1:
                    v1_val, dp1_val = geodesic_rhs(pos, mom, E, a, M, use_analytical)
                    has_v1 = True
                    
                succeeded = False
                attempts = 0
                next_pos = pos
                next_mom = mom
                
                # Dynamic max_h to accelerate flat spacetime integration
                r_curr = pos.norm()
                if r_curr < min_r:
                    min_r = r_curr
                    
                max_h = 0.5
                if r_curr < 6.0:
                    max_h = 0.2
                elif r_curr < 12.0:
                    max_h = 0.5
                elif r_curr < 25.0:
                    max_h = 1.2
                else:
                    max_h = 3.0
                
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
                        h = ti.min(max_h, h * ti.max(0.2, ti.min(5.0, factor)))
                    else:
                        factor = 0.9 * ti.pow(err, -0.2)
                        h = h * ti.max(0.2, ti.min(0.8, factor))
                        attempts += 1
                        
                if not succeeded:
                    next_pos, next_mom, _, v7, dp7 = rk45_step(pos, mom, E, h, a, M, use_analytical, atol, rtol, has_v1, v1_val, dp1_val)
                    v1_val = v7
                    dp1_val = dp7
                    has_v1 = True
                    
                # Collision checks
                r_next = next_pos.norm()
                if r_next <= r_H + r_min_margin:
                    captured = True
                elif r_next > r_max:
                    escaped = True
                else:
                    # Volumetric Thin Accretion Disk Integration
                    r_xy = ti.sqrt(pos[0]*pos[0] + pos[1]*pos[1])
                    if r_xy >= disk_r_in and r_xy <= disk_r_out and ti.abs(pos[2]) <= 0.15:
                        ds = h * v1_val.norm()
                        
                        # Vertical Gaussian density profile with smooth boundary falloff (Change 1)
                        z_ratio = pos[2] / 0.15
                        density = ti.exp(-0.5 * z_ratio * z_ratio * 9.0) * (1.0 - z_ratio * z_ratio)
                        
                        g = get_redshift(pos, mom, E, a, M)
                        if not has_hit_disk:
                            g_val = g # Cache first redshift hit
                            has_hit_disk = True
                            
                        # Base Page-Thorne profile
                        T = disk_temp_scale * ti.pow(disk_r_in / r_xy, 0.75) * ti.pow(1.0 - ti.sqrt(disk_r_in / r_xy), 0.25)
                        
                        # Differential Keplerian rotation causes shear along radius
                        phi_angle = ti.atan2(pos[1], pos[0])
                        shear = phi_angle - 1.5 * r_xy + current_time * 2.5 * ti.pow(disk_r_in / r_xy, 1.5)
                        
                        # Sample 2D Fractional Brownian motion for gas density clumps
                        noise_pos = ti.Vector([r_xy * 1.5, shear * 3.5])
                        turbulence = fbm2d(noise_pos, 2)
                        
                        # Reduced visual modulation for 85% smoother disk
                        T = T * (0.94 + 0.12 * turbulence)
                        
                        T_obs = g * T
                        intensity = ti.pow(T_obs / disk_temp_scale, 4.0)
                        step_color = blackbody_color(T_obs) * intensity * disk_color_boost
                        
                        # Integrate absorption and emission with stochastic jitter (Change 2)
                        jitter = 0.98 + 0.04 * noise2d(ti.Vector([pos[0], pos[1]]) * 15.0)
                        absorption = 4.5 * density * ds * jitter
                        disk_color += transmittance * step_color * absorption
                        transmittance *= ti.max(0.0, 1.0 - absorption)
                        
                        # Early-termination optimization
                        if transmittance < 0.01:
                            transmittance = 0.0
                            disk_hit = True
                
                pos = next_pos
                mom = next_mom
                steps += 1
                
            # Sample background starfield if ray escaped
            starfield_color = ti.Vector([0.0, 0.0, 0.0])
            if escaped:
                phi_star = ti.atan2(next_mom[1], next_mom[0])
                theta_star = ti.acos(ti.max(-1.0, ti.min(1.0, next_mom[2])))
                u = (phi_star + math.pi) / (2.0 * math.pi)
                v = theta_star / math.pi
                u_idx = ti.cast(u * 2048.0, ti.int32) % 2048
                v_idx = ti.cast(v * 1024.0, ti.int32) % 1024
                starfield_color = self.starfield_tex[u_idx, v_idx]
                
            base_color = disk_color + transmittance * starfield_color
            
            # Apply Scientific Overlay Modes
            if render_mode == 1:
                # Mode 1: Normal Rendering
                color = base_color
            elif render_mode == 2:
                # Mode 2: Photon Ring Highlight
                ring_glow = ti.pow(float(steps) / float(max_steps), 3.0)
                color = base_color + ti.Vector([0.0, 1.0, 1.0]) * ring_glow * 3.5
            elif render_mode == 3:
                # Mode 3: Photon Trajectories (Step counts)
                color = ti.Vector([0.07, 0.35, 0.85]) * (float(steps) / float(max_steps))
            elif render_mode == 4:
                # Mode 4: Redshift Map (Blue-shifted approaching, Red-shifted receding)
                if has_hit_disk:
                    res_color = ti.Vector([1.0, 1.0, 1.0])
                    if g_val > 1.0:
                        t = ti.min(1.0, (g_val - 1.0) / 0.8)
                        res_color = ti.Vector([1.0 - t, 1.0 - t, 1.0]) # White to Blue
                    else:
                        t = ti.min(1.0, (1.0 - g_val) / 0.6)
                        res_color = ti.Vector([1.0, 1.0 - t, 1.0 - t]) # White to Red
                    color = res_color
                else:
                    color = starfield_color * 0.1 # Grayed background
            elif render_mode == 5:
                # Mode 5: Time Dilation Heatmap (sqrt(-g_00) at closest approach)
                dilation = ti.sqrt(ti.max(0.0, 1.0 - 2.0 * M / min_r))
                res_color = ti.Vector([0.0, 0.0, 0.0])
                if dilation < 0.4:
                    res_color = ti.Vector([dilation / 0.4, 0.0, 0.0]) # Black to Red
                elif dilation < 0.8:
                    t = (dilation - 0.4) / 0.4
                    res_color = ti.Vector([1.0, t, 0.0]) # Red to Yellow
                else:
                    t = (dilation - 0.8) / 0.2
                    res_color = ti.Vector([1.0, 1.0, t]) # Yellow to White
                color = res_color
            elif render_mode == 6:
                # Mode 6: Curvature Heatmap (Kretschmann scalar 48M^2/r^6)
                curvature = 48.0 * M * M / ti.pow(min_r, 6.0)
                log_k = ti.log(1.0 + curvature * 10.0) / ti.log(1.0 + 500.0)
                res_color = ti.Vector([0.0, 0.0, 0.0])
                if log_k < 0.5:
                    t = log_k / 0.5
                    res_color = ti.Vector([0.0, 1.0, t]) # Cyan-Green to Green
                else:
                    t = (log_k - 0.5) / 0.5
                    res_color = ti.Vector([t, 1.0 - t, 0.0]) # Green-Yellow to Red
                color = res_color
            elif render_mode == 7:
                # Mode 7: Photon Capture Regions
                if captured:
                    color = ti.Vector([0.0, 0.0, 0.0]) # Event horizon shadow
                else:
                    esc_val = ti.sqrt(ti.max(0.0, 1.0 - 2.0 * M / min_r))
                    color = ti.Vector([1.0, esc_val * 0.7, esc_val * 0.2]) # Gravity well exit gradient
                    
            self.pixels_hdr[i, j] = color

    @ti.func
    def sample_bright(self, i, j):
        color = self.pixels_hdr[i, j]
        luminance = color.dot(ti.Vector([0.2126, 0.7152, 0.0722]))
        
        # Soft-knee thresholding (limits harsh cutoffs for a smoother glow)
        threshold = 1.0
        knee = 0.5
        
        res = ti.Vector([0.0, 0.0, 0.0])
        if luminance > threshold - knee:
            weight = 0.0
            if luminance < threshold + knee:
                weight = (luminance - (threshold - knee)) ** 2 / (4.0 * knee)
            else:
                weight = luminance - threshold
            res = color * (weight / ti.max(1e-4, luminance))
            
        return res

    @ti.kernel
    def blur_horizontal_kernel(self, radius: int):
        # Physically inspired log-spaced scattering offsets (1, 3, 7, 12)
        w1 = 0.169
        w2 = 0.127
        w3 = 0.070
        w4 = 0.028
        
        for i, j in self.pixels_hdr:
            val = self.sample_bright(i, j) * 0.211
            val += self.sample_bright(ti.max(0, i - 1), j) * w1 + self.sample_bright(ti.min(self.width - 1, i + 1), j) * w1
            val += self.sample_bright(ti.max(0, i - 3), j) * w2 + self.sample_bright(ti.min(self.width - 1, i + 3), j) * w2
            val += self.sample_bright(ti.max(0, i - 7), j) * w3 + self.sample_bright(ti.min(self.width - 1, i + 7), j) * w3
            val += self.sample_bright(ti.max(0, i - 12), j) * w4 + self.sample_bright(ti.min(self.width - 1, i + 12), j) * w4
            self.blur_temp[i, j] = val

    @ti.kernel
    def blur_vertical_kernel(self, radius: int):
        w1 = 0.169
        w2 = 0.127
        w3 = 0.070
        w4 = 0.028
        
        for i, j in self.blur_temp:
            val = self.blur_temp[i, j] * 0.211
            val += self.blur_temp[i, ti.max(0, j - 1)] * w1 + self.blur_temp[i, ti.min(self.height - 1, j + 1)] * w1
            val += self.blur_temp[i, ti.max(0, j - 3)] * w2 + self.blur_temp[i, ti.min(self.height - 1, j + 3)] * w2
            val += self.blur_temp[i, ti.max(0, j - 7)] * w3 + self.blur_temp[i, ti.min(self.height - 1, j + 7)] * w3
            val += self.blur_temp[i, ti.max(0, j - 12)] * w4 + self.blur_temp[i, ti.min(self.height - 1, j + 12)] * w4
            self.blur_final[i, j] = val

    @ti.kernel
    def composite_and_tonemap_kernel(
        self,
        exposure: float,
        gamma: float,
        enable_bloom: bool,
        bloom_intensity: float
    ):
        for i, j in self.pixels_hdr:
            hdr_color = self.pixels_hdr[i, j]
            if enable_bloom:
                hdr_color += self.blur_final[i, j] * bloom_intensity
                
            color = hdr_color * exposure
            
            # ACES Filmic Tone Mapping Curve (Narkowicz fit)
            A = 2.51
            B = 0.03
            C = 2.43
            D = 0.59
            E = 0.14
            mapped = (color * (A * color + B)) / (color * (C * color + D) + E)
            
            # Gamma Correction
            srgb = ti.pow(ti.max(0.0, ti.min(1.0, mapped)), 1.0 / gamma)
            
            self.pixels_srgb[i, j] = srgb

    def render(self, camera, config, current_time):
        """
        Orchestrates the entire rendering and post-processing pipeline.
        """
        cam_pos, cam_forward, cam_right, cam_up = camera.get_vectors()
        
        # Convert camera state to Taichi Vectors
        cam_pos_v = ti.Vector(cam_pos)
        cam_forward_v = ti.Vector(cam_forward)
        cam_right_v = ti.Vector(cam_right)
        cam_up_v = ti.Vector(cam_up)
        
        # Ray trace
        self.trace_rays_kernel(
            cam_pos_v,
            cam_forward_v,
            cam_right_v,
            cam_up_v,
            camera.fov,
            config.a,
            config.M,
            config.max_steps,
            config.initial_h,
            config.r_max,
            config.r_min_margin,
            config.atol,
            config.rtol,
            config.use_analytical,
            config.disk_r_in,
            config.disk_r_out,
            config.disk_temp_scale,
            config.disk_color_boost,
            current_time,
            config.render_mode
        )
        
        # Bloom Post-Processing
        if config.enable_bloom:
            self.blur_horizontal_kernel(config.bloom_radius)
            self.blur_vertical_kernel(config.bloom_radius)
            
        # Composite, Tone Map and Gamma Correct
        self.composite_and_tonemap_kernel(
            config.exposure,
            config.gamma,
            config.enable_bloom,
            config.bloom_intensity
        )
