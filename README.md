# Event Horizon: Relativistic Spacetime Ray Tracer

An interactive, GPU-accelerated general relativistic ray tracer and spacetime visualization engine built entirely in Python using the **Taichi** programming language. The renderer simulates null geodesics (light paths) around rotating and non-rotating black holes in real-time, mapping complex gravitational lensing, relativistic redshift, Doppler boosting, and volumetric accretion disk dynamics onto the screen.

Designed and optimized for Windows 11 and NVIDIA GPUs.

---

## Features

1. **Exact Numerical Spacetime Geodesics**: Traces null geodesics by solving the general relativistic Hamilton equations of motion directly in Cartesian Kerr-Schild coordinates.
2. **Dynamic Spacetime Spin Switch**: Smoothly transitions between the **Schwarzschild Metric** (static, $a = 0$) and the **Kerr Metric** (rotating, $-0.99 \le a \le 0.99$).
3. **Adaptive Integrator with error control**: Uses a Dormand-Prince (DP5/RK45) integrator with adaptive step-size error control. Integrates the **First Same As Last (FSAL)** property to reuse derivatives.
4. **Volumetric Accretion Disk**: Models a semi-transparent volumetric thin-disk gas slab ($|z| \le 0.15$) with a vertical Gaussian density distribution and Keplerian differential shear turbulence.
5. **Procedural Starfield with Milky Way Belt**: Generates a high-density, lensed spherical background texture with spectral classes (O, B, A, F, G, K, M) and a density gradient modeling the galactic plane.
6. **Advanced Optics & Post-Processing**:
   * ACES Filmic Tone Mapping (Narkowicz fit).
   * Soft-Knee Bloom scattering filter (log-spaced steps `1, 3, 7, 12`).
   * HDR exposure and gamma-corrected workflows.
7. **Seven Scientific Visualization Overlays**:
   * `1` **Normal Rendering**: Physically based visual view.
   * `2` **Photon Ring Highlight**: Glow highlighting photon sphere orbiting boundaries.
   * `3` **Photon Trajectories**: Heatmap of integration steps/refraction effort.
   * `4` **Redshift Map**: Real-time gravitational/orbital blueshift and redshift factor $g$.
   * `5` **Time Dilation Heatmap**: Visualizes the gravitational time dilation factor $\sqrt{-g_{00}}$ at closest approach.
   * `6` **Curvature Heatmap**: Maps the Kretschmann scalar curvature $K = 48 M^2 / r^6$ showing tidal gravity forces.
   * `7` **Photon Capture Regions**: Visualizes capture boundaries (event horizon shadow vs. escape paths).

---

## Physics Overview

### Spacetime Metric (Kerr-Schild Coordinates)
The line element in Kerr-Schild form is written as:
$$ ds^2 = g_{\mu\nu} dx^\mu dx^\nu = (\eta_{\mu\nu} + f l_\mu l_\nu) dx^\mu dx^\nu $$
where $\eta_{\mu\nu}$ is the flat Minkowski metric, $f$ is a scalar function:
$$ f = \frac{2 M r^3}{r^4 + a^2 z^2} $$
and $l_\mu$ is a null vector. In these coordinates, there is no singular coordinate point at the event horizon ($r = r_H$), allowing ray tracing to be calculated smoothly past $r_H$ without numerical blowing.

### Redshift & Doppler Boosting
The observed frequency shift of the accretion disk gas is modeled exactly:
$$ g = \frac{\nu_{\text{obs}}}{\nu_{\text{emit}}} = \frac{1}{U^0 (1 - p_i v^i / E)} $$
which automatically integrates gravitational time dilation and relativistic Doppler shifting.

---

## Installation

1. Make sure you have **Python 3.11** installed.
2. Install Taichi (configured for GPU backends like CUDA or Vulkan):
   ```bash
   pip install taichi
   ```

---

## Running the Visualizer

Start the simulation:
```bash
python main.py
```

### Controls & Shortcuts
* **Orbit Camera**: Left Mouse Button + Drag, or keys `A` (left) / `D` (right).
* **Zoom**: keys `W` (zoom in) / `S` (zoom out).
* **Pitch**: `UP` / `DOWN` arrow keys.
* **Cinematic Flyby**: Toggle "Cinematic Orbit Mode" in the GUI panel.
* **Capture Screenshot**: Press **`P`** to save an instant PNG screenshot to `screenshots/`.
* **Export Video**: Toggle "Video Frames Output Mode" in the GUI panel to save sequential frames to `recorded_frames/`.
* **Switch Rendering Overlays**: Press number keys **`1` to `7`**.

---

## Project Architecture

* `main.py`: Bootloader, GGUI window initializer, and main simulation loop.
* `renderer.py`: GPU ray-macer, volumetric accretion disk shaders, post-processing composite passes, and starfield generators.
* `metrics.py`: Kerr/Schwarzschild metrics, energy solvers, and relativistic redshift equations.
* `geodesic.py`: Dormand-Prince adaptive integrator and intersection checkers.
* `camera.py`: Smooth target-based camera flight controls and orbit physics.
* `ui.py`: ImGui scientific HUD telemetry panel and text references.
* `config.py`: Simulation options, mass, spin, bloom weights, and initial configurations.
* `test_physics.py`: Standing validation suite verifying conservation tolerances ($H=0$, $L_z$).

---

## Credits

* General Relativity equations formulated from *Misner, Thorne, and Wheeler (MTW) - Gravitation*.
* Kerr-Schild coordinate integration referencing *Viertel (2022) - Ray Tracing in Kerr Spacetime*.
* Developed as an interactive scientific visualization sandbox.
