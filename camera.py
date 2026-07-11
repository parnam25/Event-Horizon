# camera.py
import math
import taichi as ti

class Camera:
    def __init__(self, config):
        self.radius = config.cam_radius
        self.theta = config.cam_theta
        self.phi = config.cam_phi
        self.fov = config.cam_fov
        
        self.target_radius = self.radius
        self.target_theta = self.theta
        self.target_phi = self.phi
        
        self.mouse_sensitivity = config.cam_mouse_sensitivity
        self.cam_speed = config.cam_speed
        
        # State for mouse tracking
        self.prev_mouse_pos = None
        self.is_dragging = False

    def get_vectors(self):
        """
        Calculates the camera position and the camera local frame vectors (forward, right, up).
        All returned vectors are 3D coordinate vectors.
        """
        # Constrain theta to avoid gimbal lock at the poles
        theta = max(0.01, min(math.pi - 0.01, self.theta))
        phi = self.phi
        
        # Camera Position in Cartesian coordinates
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        sin_p = math.sin(phi)
        cos_p = math.cos(phi)
        
        pos = [
            self.radius * sin_t * cos_p,
            self.radius * sin_t * sin_p,
            self.radius * cos_t
        ]
        
        # Forward vector (pointing towards the origin (0, 0, 0))
        length = math.sqrt(pos[0]**2 + pos[1]**2 + pos[2]**2)
        forward = [-pos[0]/length, -pos[1]/length, -pos[2]/length]
        
        # Right vector = forward x (0, 0, 1) normalized
        # forward x (0, 0, 1) = (forward_y, -forward_x, 0)
        rx = forward[1]
        ry = -forward[0]
        rz = 0.0
        r_len = math.sqrt(rx**2 + ry**2)
        if r_len < 1e-5:
            # Fallback at poles
            rx, ry = 1.0, 0.0
            r_len = 1.0
        right = [rx / r_len, ry / r_len, rz / r_len]
        
        # Up vector = right x forward
        up = [
            right[1] * forward[2] - right[2] * forward[1],
            right[2] * forward[0] - right[0] * forward[2],
            right[0] * forward[1] - right[1] * forward[0]
        ]
        
        return pos, forward, right, up

    def update(self, window, dt):
        """
        Updates the camera orientation and distance based on keyboard and mouse inputs using smooth inertia.
        """
        # Keyboard inputs modify targets
        if window.is_pressed('w'):
            self.target_radius = max(3.5, self.target_radius - self.cam_speed * 10.0 * dt)
        if window.is_pressed('s'):
            self.target_radius = min(100.0, self.target_radius + self.cam_speed * 10.0 * dt)
            
        if window.is_pressed('a'):
            self.target_phi -= self.cam_speed * 4.0 * dt
        if window.is_pressed('d'):
            self.target_phi += self.cam_speed * 4.0 * dt
            
        if window.is_pressed(ti.ui.UP):
            self.target_theta = max(0.02, self.target_theta - self.cam_speed * 3.0 * dt)
        if window.is_pressed(ti.ui.DOWN):
            self.target_theta = min(math.pi - 0.02, self.target_theta + self.cam_speed * 3.0 * dt)

        # Mouse inputs for rotation modify targets
        curr_mouse_pos = window.get_cursor_pos() # returns (x, y) in [0, 1] range
        
        if window.is_pressed(ti.ui.LMB):
            if self.prev_mouse_pos is not None:
                dx = curr_mouse_pos[0] - self.prev_mouse_pos[0]
                dy = curr_mouse_pos[1] - self.prev_mouse_pos[1]
                
                # Update target orientation
                self.target_phi += dx * self.mouse_sensitivity * 2.0 * math.pi
                self.target_theta = max(0.02, min(math.pi - 0.02, self.target_theta - dy * self.mouse_sensitivity * math.pi))
            self.prev_mouse_pos = curr_mouse_pos
        else:
            self.prev_mouse_pos = None

        # Interpolate states towards target using exponential decay (framerate independent)
        decay = 1.0 - math.exp(-8.0 * dt)
        self.radius += (self.target_radius - self.radius) * decay
        self.theta += (self.target_theta - self.theta) * decay
        
        diff_phi = self.target_phi - self.phi
        diff_phi = (diff_phi + math.pi) % (2.0 * math.pi) - math.pi
        self.phi += diff_phi * decay
