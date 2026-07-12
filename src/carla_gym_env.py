# src/carla_gym_env.py
import os, time, math, random, threading
import numpy as np

import gym
from gym import spaces

import carla
import cv2

# small helper
def get_speed(vehicle):
    v = vehicle.get_velocity()
    return math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z)

class CarlaSimpleDrivingEnv(gym.Env):
    """
    Minimal Gym env for CARLA:
    - observation: [speed (m/s), heading_error (rad), distance_to_waypoint (m)]
    - action: [steer (-1..1), throttle (0..1)]
    - reward: forward_speed - 0.5*|heading_error| - 5*collision
    """
    metadata = {'render.modes': ['human']}

    def __init__(self, host='127.0.0.1', port=2000, timeout=10.0,
                 max_steps=500, render=False):
        super().__init__()
        self.host = host; self.port = port; self.timeout = timeout
        self.max_steps = max_steps
        self.render_mode = render

        # Action: steer (-1..1), throttle (0..1)
        self.action_space = spaces.Box(low=np.array([-1.0, 0.0], dtype=np.float32),
                                       high=np.array([1.0, 1.0], dtype=np.float32),
                                       dtype=np.float32)

        # Observation: speed, heading_error, distance_to_waypoint
        self.observation_space = spaces.Box(low=np.array([0.0, -math.pi, 0.0], dtype=np.float32),
                                            high=np.array([50.0, math.pi, 100.0], dtype=np.float32),
                                            dtype=np.float32)

        # CARLA client/world placeholders
        self.client = None
        self.world = None
        self.map = None
        self.vehicle = None
        self.collision_sensor = None
        self.camera = None
        self.collision_flag = False

        # spawn bookkeeping
        self._setup_client()
        self._bp_lib = self.world.get_blueprint_library()

        # render variables
        self._cv_window_name = 'CARLA_RL_VIEW'
        if self.render_mode:
            cv2.namedWindow(self._cv_window_name, cv2.WINDOW_NORMAL)

    def _setup_client(self):
        self.client = carla.Client(self.host, self.port)
        self.client.set_timeout(self.timeout)
        self.world = self.client.get_world()
        self.map = self.world.get_map()

    def _destroy_actors(self):
        if self.collision_sensor is not None:
            try: self.collision_sensor.destroy()
            except: pass
            self.collision_sensor = None
        if self.camera is not None:
            try: self.camera.stop(); self.camera.destroy()
            except: pass
            self.camera = None
        if self.vehicle is not None:
            try: self.vehicle.destroy()
            except: pass
            self.vehicle = None

    def reset(self):
        # cleanup previous
        self._destroy_actors()
        self.collision_flag = False
        self._step = 0

        # pick a random spawn point
        spawns = self.map.get_spawn_points()
        if len(spawns) == 0:
            raise RuntimeError("No spawn points in map")
        spawn = random.choice(spawns)

        # spawn vehicle
        veh_bp = random.choice(self._bp_lib.filter('vehicle.*'))
        self.vehicle = self.world.try_spawn_actor(veh_bp, spawn)
        if self.vehicle is None:
            # fallback: reuse existing actor? try repeatedly
            raise RuntimeError("Failed to spawn vehicle")

        # disable autopilot / traffic manager for agent control
        try:
            self.vehicle.set_autopilot(False)
        except Exception:
            pass

        # attach collision sensor
        coll_bp = self._bp_lib.find('sensor.other.collision')
        self.collision_sensor = self.world.spawn_actor(coll_bp, carla.Transform(), attach_to=self.vehicle)
        self.collision_sensor.listen(lambda event: self._on_collision(event))

        # optional camera for rendering
        if self.render_mode:
            cam_bp = self._bp_lib.find('sensor.camera.rgb')
            cam_bp.set_attribute('image_size_x', '320')
            cam_bp.set_attribute('image_size_y', '180')
            cam_bp.set_attribute('fov', '90')
            cam_transform = carla.Transform(carla.Location(x=1.5, z=2.0))
            self.camera = self.world.spawn_actor(cam_bp, cam_transform, attach_to=self.vehicle)
            self.camera.listen(lambda image: self._on_camera(image))

            self._last_camera_image = None

        # compute initial observation
        obs = self._get_obs()
        return obs

    def _on_collision(self, event):
        # simple flag; you could inspect event.normal_impulse
        self.collision_flag = True

    def _on_camera(self, image):
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))
        frame = array[:, :, :3][:, :, ::-1]  # BGRA->BGR
        self._last_camera_image = frame

    def _get_waypoint_ahead(self, distance=6.0):
        loc = self.vehicle.get_location()
        waypoint = self.map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        if waypoint is None:
            return None
        # advance by a few meters
        waypoints = waypoint.next(distance)
        if len(waypoints) > 0:
            return waypoints[0]
        return waypoint

    def _get_obs(self):
        speed = get_speed(self.vehicle)
        waypoint = self._get_waypoint_ahead(distance=6.0)
        if waypoint is None:
            heading_error = 0.0
            dist = 50.0
        else:
            wp_loc = waypoint.transform.location
            loc = self.vehicle.get_location()
            # heading to waypoint
            dx = wp_loc.x - loc.x
            dy = wp_loc.y - loc.y
            target_yaw = math.atan2(dy, dx)
            # vehicle yaw in radians
            vrot = self.vehicle.get_transform().rotation.yaw
            v_yaw = math.radians(vrot)
            # normalize
            heading_error = (target_yaw - v_yaw + math.pi) % (2*math.pi) - math.pi
            dist = math.sqrt(dx*dx + dy*dy)
        return np.array([speed, float(heading_error), float(dist)], dtype=np.float32)

    def step(self, action):
        self._step += 1
        steer = float(np.clip(action[0], -1.0, 1.0))
        throttle = float(np.clip(action[1], 0.0, 1.0))

        # apply control
        ctl = carla.VehicleControl()
        ctl.steer = steer
        ctl.throttle = throttle
        ctl.brake = 0.0
        self.vehicle.apply_control(ctl)

        # tick the world (synchronous mode would require different handling)
        time.sleep(0.05)  # small wait for action to take effect

        obs = self._get_obs()
        speed = obs[0]
        heading_err = abs(obs[1])

        # reward shaping
        reward = speed - 0.5 * heading_err
        if self.collision_flag:
            reward -= 5.0

        done = False
        info = {}
        if self.collision_flag:
            done = True
            info['reason'] = 'collision'
        if self._step >= self.max_steps:
            done = True
            info['reason'] = 'timeout'

        # optional render: show camera
        if self.render_mode and hasattr(self, '_last_camera_image') and self._last_camera_image is not None:
            frame = self._last_camera_image.copy()
            text = f"step:{self._step} speed:{speed:.2f} coll:{int(self.collision_flag)}"
            cv2.putText(frame, text, (8,16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
            cv2.imshow(self._cv_window_name, frame)
            cv2.waitKey(1)

        return obs, float(reward), done, info

    def render(self, mode='human'):
        return None

    def close(self):
        try:
            if self.camera: self.camera.stop(); self.camera.destroy()
        except: pass
        try:
            if self.collision_sensor: self.collision_sensor.stop(); self.collision_sensor.destroy()
        except: pass
        try:
            if self.vehicle: self.vehicle.destroy()
        except: pass
        if self.render_mode:
            cv2.destroyAllWindows()
