# main.py
import taichi as ti
import time
from config import Config
from camera import Camera
from renderer import Renderer
from ui import UI

def main():
    # Initialize Taichi, prioritizing GPU backends (Vulkan, CUDA, Metal)
    # Falling back to CPU if no GPU available
    ti.init(arch=ti.gpu)
    
    # Initialize configuration settings
    config = Config()
    
    # Calculate initial ISCO radius (disk inner boundary) for the default spin
    config.disk_r_in = config.get_isco(config.a)
    
    # Create orbit camera, renderer, and user interface objects
    camera = Camera(config)
    renderer = Renderer(config)
    renderer.precompute_starfield()
    ui = UI(config)
    
    
    # Create GGUI Window
    window = ti.ui.Window(
        "General Relativistic Black Hole Ray Tracer",
        (config.width, config.height),
        vsync=True
    )
    canvas = window.get_canvas()
    
    # Scientific Loading Screen Sequence
    # Loop for 120 frames to simulate boot loader/compilation progress
    for frame in range(121):
        if not window.running:
            break
        progress = float(frame) / 120.0
        
        # Render loading bar on the GPU
        renderer.draw_loading_screen(progress)
        canvas.set_image(renderer.pixels_srgb)
        
        # Draw IMGUI loading statuses
        gui = window.get_gui()
        gui.begin("SYSTEM INITIALIZATION BOOTLOADER", 0.32, 0.38, 0.36, 0.24)
        gui.text("=======================================")
        gui.text("   E V E N T   H O R I Z O N   v1.1   ")
        gui.text("=======================================")
        
        if progress < 0.2:
            gui.text("STATUS: INITIALIZING CUDA GPU BACKEND...")
        elif progress < 0.45:
            gui.text("STATUS: SOLVING RADIAL KERR COEFFICIENTS...")
        elif progress < 0.7:
            gui.text("STATUS: PRECOMPUTING SPHERICAL STARFIELD HDR...")
        elif progress < 0.9:
            gui.text("STATUS: COMPILING DORMAND-PRINCE GEODESICS...")
        else:
            gui.text("STATUS: SYSTEM BOOT SUCCESSFUL! STARTING INTERFACE...")
            
        gui.text(f"BOOT PROGRESS: {int(progress * 100)}%")
        gui.end()
        window.show()
        
    # Performance and frame recording variables
    last_time = time.time()
    fps = 60.0
    frame_count = 0
    
    # Main simulation loop
    while window.running:
        current_time = time.time()
        dt = current_time - last_time
        last_time = current_time
        
        # Exponential moving average filter for FPS display stability
        if dt > 0.0:
            fps = 0.92 * fps + 0.08 / dt
            
        # Handle optional cinematic orbit mode
        if config.cinematic_mode:
            camera.target_phi += 0.12 * dt
            
        # Update camera position based on keyboard & mouse inputs
        camera.update(window, dt)
        
        # Key bindings for Scientific Overlay Modes
        if window.is_pressed('1'): config.render_mode = 1
        elif window.is_pressed('2'): config.render_mode = 2
        elif window.is_pressed('3'): config.render_mode = 3
        elif window.is_pressed('4'): config.render_mode = 4
        elif window.is_pressed('5'): config.render_mode = 5
        elif window.is_pressed('6'): config.render_mode = 6
        elif window.is_pressed('7'): config.render_mode = 7
        
        # Run ray-tracing and post-processing GPU kernels
        renderer.render(camera, config, current_time)
        
        # Draw the resulting LDR sRGB pixel buffer to screen
        canvas.set_image(renderer.pixels_srgb)
        
        # Render the UI overlay controls (passing the camera object for coordinates)
        ui.draw(window, fps, camera)
        
        # Save PNG screenshot when pressing 'P' (Picture)
        if window.is_pressed('p') or window.is_pressed('P'):
            import os
            from datetime import datetime
            os.makedirs("screenshots", exist_ok=True)
            filename = f"screenshots/bh_sim_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            ti.tools.image.write_image(renderer.pixels_srgb, filename)
            print(f"[EVENT HORIZON] Screenshot saved to: {filename}")
            
        # Save sequential frames if Video Recording mode is enabled
        if config.recording_mode:
            import os
            os.makedirs("recorded_frames", exist_ok=True)
            filename = f"recorded_frames/frame_{frame_count:05d}.png"
            ti.tools.image.write_image(renderer.pixels_srgb, filename)
            frame_count += 1
        
        # Refresh window
        window.show()

if __name__ == "__main__":
    main()
