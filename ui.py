# ui.py
import taichi as ti
import math

class UI:
    def __init__(self, config):
        self.config = config
        self.fps_history = []

    def draw(self, window, fps, camera):
        """
        Renders the immediate-mode scientific diagnostics user interface.
        """
        gui = window.GUI
        
        # Track FPS history for the running sparkline graph
        self.fps_history.append(fps)
        if len(self.fps_history) > 30:
            self.fps_history.pop(0)
            
        # Draw Left Control Panel
        gui.begin("EVENT HORIZON VISUALIZER v1.1", 0.02, 0.02, 0.32, 0.96)
        
        gui.text("=======================================")
        gui.text("   E V E N T   H O R I Z O N   v1.1   ")
        gui.text("   Relativistic Spacetime Ray Tracer  ")
        gui.text("=======================================")
        gui.text("")
        
        # Section 1: Physics Parameters
        gui.text("--- SPACETIME PHYSICS ---")
        new_a = gui.slider_float("BH Spin (a)", self.config.a, -0.99, 0.99)
        if new_a != self.config.a:
            self.config.a = new_a
            self.config.disk_r_in = self.config.get_isco(new_a)
            
        r_H_outer = self.config.M + math.sqrt(max(0.0, self.config.M**2 - self.config.a**2))
        r_H_inner = self.config.M - math.sqrt(max(0.0, self.config.M**2 - self.config.a**2))
        
        gui.text(f"Schwarzschild Radius (Rs): {2.0 * self.config.M:.4f} M")
        gui.text(f"Outer Event Horizon (r+):  {r_H_outer:.4f} M")
        gui.text(f"Inner Event Horizon (r-):  {r_H_inner:.4f} M")
        gui.text(f"ISCO Inner Disk Boundary:  {self.config.disk_r_in:.4f} M")
        gui.text("")
        
        # Section 2: Accretion Disk Gas Physics
        gui.text("--- ACCRETION DISK GAS ---")
        self.config.disk_temp_scale = gui.slider_float("Gas Temp (K)", self.config.disk_temp_scale, 1000.0, 15000.0)
        self.config.disk_color_boost = gui.slider_float("Glow Multiplier", self.config.disk_color_boost, 0.1, 5.0)
        gui.text("")
        
        # Section 3: Camera Dynamics & Flight
        gui.text("--- CAMERA FLIGHT AND CONTROLS ---")
        self.config.cinematic_mode = gui.checkbox("Enable Cinematic Orbit", self.config.cinematic_mode)
        
        # Retrieve camera coordinates
        pos, _, _, _ = camera.get_vectors()
        gui.text(f"Camera Pos [Cartesian]:")
        gui.text(f"  X: {pos[0]:.2f} | Y: {pos[1]:.2f} | Z: {pos[2]:.2f}")
        gui.text(f"Camera Pos [Spherical]:")
        gui.text(f"  r: {camera.radius:.2f} | th: {camera.theta:.2f} | ph: {camera.phi:.2f}")
        v_orb = 1.0 / math.sqrt(max(2.1, camera.radius))
        gui.text(f"Observer Speed (v_orb): {v_orb*100.0:.2f}% c")
        gui.text("")
        
        # Section 4: Post Processing & Optics
        gui.text("--- CAMERA OPTICS & HDR ---")
        self.config.exposure = gui.slider_float("Exposure Value", self.config.exposure, 0.1, 4.0)
        self.config.gamma = gui.slider_float("Gamma Factor", self.config.gamma, 1.0, 3.0)
        self.config.enable_bloom = gui.checkbox("Physically Inspired Bloom", self.config.enable_bloom)
        if self.config.enable_bloom:
            self.config.bloom_intensity = gui.slider_float("Bloom Blur Gain", self.config.bloom_intensity, 0.05, 1.5)
        self.config.use_analytical = gui.checkbox("Analytical Schwarzschild Solver", self.config.use_analytical)
        gui.text("")
        
        # Section 5: Telemetry Diagnostics & Actions
        gui.text("--- SYSTEM TELEMETRY ---")
        frame_time_ms = 1000.0 / max(1.0, fps)
        gui.text(f"Performance: {fps:.1f} FPS | Frame: {frame_time_ms:.1f} ms")
        
        # Generate ASCII sparkline FPS graph
        sparkline = ""
        for val in self.fps_history:
            char_idx = int(min(6, max(0, val / 10.0)))
            chars = [" ", ".", ":", "-", "=", "+", "#"]
            sparkline += chars[char_idx]
        gui.text(f"FPS Graph: [{sparkline:<30}]")
        
        # Interactive UI Actions
        self.config.show_help = gui.checkbox("Show Scientific Guide Panel", self.config.show_help)
        self.config.recording_mode = gui.checkbox("Video Frames Output Mode", self.config.recording_mode)
        
        gui.end()
        
        # Draw Right Help / Scientific Guide Panel
        if self.config.show_help:
            gui.begin("RELATIVISTIC GENERAL PHYSICS GUIDE", 0.66, 0.02, 0.32, 0.65)
            
            gui.text("=======================================")
            gui.text("    ASTROPHYSICAL REFERENCE GUIDE     ")
            gui.text("=======================================")
            gui.text("")
            
            gui.text("Kerr Metric Spacetime:")
            gui.text("Describes the geometry of empty spacetime surrounding")
            gui.text("a rotating uncharged black hole. Calculated in regular")
            gui.text("Kerr-Schild coordinates to trace rays past the horizon.")
            gui.text("")
            
            gui.text("Schwarzschild Spacetime:")
            gui.text("A static, non-rotating black hole (spin a = 0).")
            gui.text("Rays are integrated with exact analytical Christoffel")
            gui.text("derivatives for maximum GPU precision.")
            gui.text("")
            
            gui.text("Innermost Stable Circular Orbit (ISCO):")
            gui.text("The closest circular orbit where test particles can safely")
            gui.text("rotate. Calculated dynamically via Bardeen coefficients.")
            gui.text("Rays plunging inside ISCO fall rapidly into the horizon.")
            gui.text("")
            
            gui.text("Keplerian Accretion Disk Redshift:")
            gui.text("Rays intersecting the disk plane suffer shifts from:")
            gui.text("1. Doppler (disk orbital velocity scaling at c)")
            gui.text("2. Einstein (spacetime expansion time dilation)")
            gui.text("Observed temperature is shifted as: T_obs = g * T")
            gui.text("")
            
            gui.text("Keyboard Shortcuts:")
            gui.text("  - W / S: Zoom Camera closer/further")
            gui.text("  - A / D: Rotate camera horizontally")
            gui.text("  - UP / DOWN: Pan camera pitch angle")
            gui.text("  - LMB + Mouse Drag: Free Rotate")
            gui.text("  - P Key: Capture Instant HDR PNG Screenshot")
            gui.text("  - Keys 1 - 7: Switch Scientific Modes")
            
            gui.end()
