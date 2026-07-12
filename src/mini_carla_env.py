"""
Mini CARLA environment for PPO training DEMO.
Uses current open town.
Shows vehicle in a separate camera window.
"""

import carla
import random
import time
import math
import pygame
import numpy as np

class MiniCarlaEnv:
    def __init__(self):
        # ---- CARLA ----
        self.client = carla.Client("127.0.0.1", 2000)
        self.client.set_timeout(5.0)
        self.world = self.client.get_world()
        self.map = self.world.get_map()
        self.blueprints = self.world.get_blueprint_library()

        # ---- ACTORS ----
        self.vehicle = None
        self.camera = None
        self.collision_sensor = None
        self.collision_happened = False

        # ---- PYGAME ----
        pygame.init()
        self.width = 800
        self.height = 450
        self.display = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("PPO Training View")

        self.clock = pygame.time.Clock()
        self.image = None

    # ================= RESET =================
    def reset(self):
        self._destroy_actors()
        self.collision_happened = False

        spawn_point = random.choice(self.map.get_spawn_points())
        vehicle_bp = self.blueprints.filter("vehicle.tesla.model3")[0]
        self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)

        # ---- CAMERA ----
        cam_bp = self.blueprints.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(self.width))
        cam_bp.set_attribute("image_size_y", str(self.height))
        cam_bp.set_attribute("fov", "90")

        cam_transform = carla.Transform(
            carla.Location(x=-6, z=3),
            carla.Rotation(pitch=-15)
        )

        self.camera = self.world.spawn_actor(
            cam_bp, cam_transform, attach_to=self.vehicle
        )
        self.camera.listen(lambda img: self._process_image(img))

        # ---- COLLISION SENSOR ----
        col_bp = self.blueprints.find("sensor.other.collision")
        self.collision_sensor = self.world.spawn_actor(
            col_bp, carla.Transform(), attach_to=self.vehicle
        )
        self.collision_sensor.listen(lambda e: self._on_collision(e))

        # Give initial throttle
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.4))
        time.sleep(0.5)

        return self._get_state()

    # ================= STEP =================
    def step(self, action):
        steer={0: -0.7, 1: 0.0, 2: 0.7}[action]
        control = carla.VehicleControl(throttle=0.4, steer=steer)

        # Hold action so steering is visible
        for _ in range(8):
            self.vehicle.apply_control(control)
            self._render()
            time.sleep(0.03)

        reward = 1.0
        done = False

        if self.collision_happened:
            reward = -50.0
            done = True

        state = self._get_state()
        return state, reward, done, {}


    # ================= STATE =================
    def _get_state(self):
        vel = self.vehicle.get_velocity()
        speed = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)

        loc = self.vehicle.get_location()
        yaw = self.vehicle.get_transform().rotation.yaw

        return [speed, loc.x, loc.y, yaw]

    # ================= IMAGE =================
    def _process_image(self, image):
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))
        rgb = array[:, :, :3][:, :, ::-1]
        self.image = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))

    # ================= RENDER =================
    def _render(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()

        if self.image is not None:
            self.display.blit(self.image, (0, 0))

        pygame.display.flip()
        self.clock.tick(30)

    # ================= COLLISION =================
    def _on_collision(self, event):
        self.collision_happened = True

    # ================= CLEANUP =================
    def _destroy_actors(self):
        if self.camera:
            self.camera.stop()
            self.camera.destroy()
            self.camera = None
        if self.collision_sensor:
            self.collision_sensor.stop()
            self.collision_sensor.destroy()
            self.collision_sensor = None
        if self.vehicle:
            self.vehicle.destroy()
            self.vehicle = None

    def close(self):
        self._destroy_actors()
        pygame.quit()
