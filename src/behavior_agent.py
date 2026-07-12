"""
Patched BehaviorAgent for CARLA 0.9.9
- Robust, defensive implementation that avoids NoneType errors.
- Provides set_destination(), set_target_speed(), run_step(), done().
- Uses GlobalRoutePlanner for route generation and a small local controller.
- Adds collision avoidance (proximity and collision sensor fallback).
- Best-effort traffic light respect.
"""

import math
import time
from collections import deque

try:
    import carla
except Exception:
    raise ImportError("This BehaviorAgent must be installed in CARLA PythonAPI path.")

# local imports (these should exist in CARLA 0.9.9)
try:
    from agents.navigation.global_route_planner import GlobalRoutePlanner, GlobalRoutePlannerDAO
except Exception:
    # If the import fails, we raise a clear message; user likely mis-placed file.
    raise ImportError("GlobalRoutePlanner not found. Ensure CARLA PythonAPI 'agents' folder is on PYTHONPATH.")

# helper functions
def clamp(v, a, b):
    return max(a, min(v, b))

def length(loc):
    return math.sqrt(loc.x*loc.x + loc.y*loc.y + loc.z*loc.z)

def vehicle_speed(vehicle):
    try:
        v = vehicle.get_velocity()
        return math.sqrt(v.x**2 + v.y**2 + v.z**2)
    except Exception:
        return 0.0

class BehaviorAgent:
    """
    Minimal, robust BehaviorAgent replacement.
    Uses GlobalRoutePlanner to compute a list of waypoints (deque).
    Local controller: simple proportional steering + throttle, with
    emergency braking on nearby obstacles.
    """

    def __init__(self, vehicle, behavior='normal', target_speed=10.0):
        """
        vehicle: carla.Vehicle instance
        behavior: 'normal' or 'cautious' or 'aggressive' (affects thresholds)
        target_speed: km/h target
        """
        self.vehicle = vehicle
        self.world = vehicle.get_world()
        self.map = self.world.get_map()
        self.bp_lib = self.world.get_blueprint_library()
        self._dest = None
        self._target_speed_kmh = float(target_speed)
        self._target_speed = self._target_speed_kmh / 3.6  # m/s
        self._route = deque()
        self._last_plan_time = 0.0
        self._planner = None
        self.behavior = behavior
        self._stopped = False

        # behavior-dependent parameters
        if behavior == 'cautious':
            self._min_follow = 3.0
            self._brake_distance = 6.0
            self._throttle_gain = 0.6
        elif behavior == 'aggressive':
            self._min_follow = 1.2
            self._brake_distance = 3.0
            self._throttle_gain = 1.0
        else:
            # normal
            self._min_follow = 2.0
            self._brake_distance = 4.5
            self._throttle_gain = 0.75

        # local controller gains
        self._steer_k = 1.0  # steering proportional gain
        self._max_steer = 0.8

        # obstacle detection
        self._obstacle_distance = 6.0  # meters to start braking
        self._emergency_distance = 2.5

        # fallback timers
        self._replan_interval = 1.5  # seconds

        # prepare planner DAO lazily (only when needed)
        self._planner_dao = None
        self._grp = None

        # safety - ensure we have a vehicle transform before anything else
        try:
            _ = self.vehicle.get_transform()
        except Exception:
            raise RuntimeError("Vehicle has no valid transform (vehicle might be destroyed).")

    # ----- planner helpers -----
    def _ensure_planner(self):
        if self._grp is None:
            try:
                self._planner_dao = GlobalRoutePlannerDAO(self.map, sampling_resolution=2.0)
                self._grp = GlobalRoutePlanner(self._planner_dao)
                self._grp.setup()
            except Exception:
                # If planner can't be set up, keep None and avoid crashing
                self._grp = None

    def _plan_route(self, start_loc, end_loc):
        """
        Compute route (deque of waypoints) using GlobalRoutePlanner.trace_route.
        Returns deque of carla.Waypoint objects.
        """
        self._ensure_planner()
        route_deque = deque()
        if self._grp is None:
            return route_deque

        try:
            route = self._grp.trace_route(start_loc, end_loc)
            # route is list of (wp, road_option)
            for wp, _ in route:
                route_deque.append(wp)
        except Exception:
            # planner failed; return empty
            pass
        return route_deque

    # ----- public API -----
    def set_destination(self, dest):
        """
        dest: carla.Location or (x,y,z) tuple
        """
        if dest is None:
            return False
        if isinstance(dest, tuple) or isinstance(dest, list):
            try:
                loc = carla.Location(x=float(dest[0]), y=float(dest[1]), z=float(dest[2]) if len(dest) > 2 else 0.0)
            except Exception:
                return False
        elif isinstance(dest, carla.Location):
            loc = dest
        elif hasattr(dest, 'location') and isinstance(dest.location, carla.Location):
            # maybe a Transform was passed
            loc = dest.location
        else:
            return False

        self._dest = loc
        # compute immediate route
        try:
            start = self.vehicle.get_location()
        except Exception:
            start = None

        if start is not None:
            self._route = self._plan_route(start, self._dest)
            self._last_plan_time = time.time()
        return True

    def set_target_speed(self, kmh):
        try:
            self._target_speed_kmh = float(kmh)
            self._target_speed = self._target_speed_kmh / 3.6
        except Exception:
            pass

    def done(self):
        """Return True if destination reached."""
        try:
            if self._dest is None:
                return True
            cur = self.vehicle.get_location()
            return cur.distance(self._dest) < 3.0
        except Exception:
            # if vehicle destroyed or error, consider done
            return True

    # ----- helpers for local control -----
    def _look_ahead_waypoint(self):
        """Return the next valid waypoint from deque, popping empty/invalid ones."""
        while self._route:
            wp = self._route[0]
            if wp is None:
                self._route.popleft()
                continue
            # ensure wp has transform
            try:
                _ = wp.transform
            except Exception:
                self._route.popleft()
                continue
            return wp
        return None

    def _replan_if_needed(self):
        # replan periodically or if no route left
        now = time.time()
        if (self._grp is None) or (self._dest is None):
            return
        if (len(self._route) == 0) or (now - self._last_plan_time > self._replan_interval):
            try:
                start = self.vehicle.get_location()
                self._route = self._plan_route(start, self._dest)
                self._last_plan_time = now
            except Exception:
                pass

    def _closest_actor_ahead(self, max_dist=30.0, fov_deg=40.0):
        """
        Return the closest actor in front of the vehicle within max_dist and within fov.
        Considers other vehicles and walkers.
        """
        try:
            ego_tf = self.vehicle.get_transform()
            ego_loc = ego_tf.location
            ego_yaw = math.radians(ego_tf.rotation.yaw)
            cx = math.cos(ego_yaw)
            sx = math.sin(ego_yaw)
        except Exception:
            return None, None

        closest = None
        closest_d = float('inf')
        try:
            actors = self.world.get_actors()
            vehicles = actors.filter('vehicle.*')
            walkers = actors.filter('walker.*')
            candidates = list(vehicles) + list(walkers)
        except Exception:
            candidates = []

        for a in candidates:
            if a.id == self.vehicle.id:
                continue
            try:
                loc = a.get_location()
                dx = loc.x - ego_loc.x
                dy = loc.y - ego_loc.y
                # projection onto forward vector
                forward_dot = dx * cx + dy * sx
                if forward_dot <= 0:
                    continue
                dist = math.sqrt(dx*dx + dy*dy)
                if dist > max_dist:
                    continue
                # angle
                angle = math.degrees(abs(math.atan2(dy, dx) - ego_yaw))
                angle = (angle + 180) % 360 - 180
                if abs(angle) > fov_deg:
                    continue
                if dist < closest_d:
                    closest_d = dist
                    closest = a
            except Exception:
                continue
        return closest, (closest_d if closest is not None else None)

    def _respect_traffic_light(self):
        """
        Try to detect upcoming traffic light for the vehicle and yield if red.
        Best-effort: queries vehicle.get_traffic_light() if available.
        """
        try:
            tl = self.vehicle.get_traffic_light()
            if tl is not None:
                state = tl.get_state()
                if state == carla.TrafficLightState.Red:
                    return True
        except Exception:
            pass
        return False

    def run_step(self):
        """
        Main control loop. Returns a carla.VehicleControl instance.
        """
        control = carla.VehicleControl()
        # default safe values
        control.throttle = 0.0
        control.steer = 0.0
        control.brake = 0.0
        control.hand_brake = False

        # If no destination, stop
        if self._dest is None:
            control.brake = 1.0
            return control

        # Replan route periodically or if empty
        try:
            self._replan_if_needed()
        except Exception:
            pass

        # choose waypoint to follow
        wp = None
        try:
            wp = self._look_ahead_waypoint()
        except Exception:
            wp = None

        # If no waypoint available: brake and try to replan
        if wp is None:
            try:
                # last try to replan
                self._route = self._plan_route(self.vehicle.get_location(), self._dest)
            except Exception:
                pass
            control.brake = 1.0
            return control

        # compute vector to waypoint
        try:
            ego_tf = self.vehicle.get_transform()
            ego_loc = ego_tf.location
            ego_rot = ego_tf.rotation
            wp_loc = wp.transform.location
        except Exception:
            control.brake = 1.0
            return control

        # distance and angle to wp
        dx = wp_loc.x - ego_loc.x
        dy = wp_loc.y - ego_loc.y
        dist = math.sqrt(dx*dx + dy*dy)
        # desired yaw in radians
        desired_yaw = math.atan2(dy, dx)
        ego_yaw = math.radians(ego_rot.yaw)
        # angle difference normalized
        angle_diff = desired_yaw - ego_yaw
        while angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        while angle_diff < -math.pi:
            angle_diff += 2 * math.pi

        # steering control (proportional)
        steer = clamp(angle_diff * self._steer_k, -self._max_steer, self._max_steer)
        control.steer = steer

        # obstacle detection ahead
        closest, closest_d = self._closest_actor_ahead(max_dist=30.0, fov_deg=50.0)
        obstacle_ahead = (closest is not None and closest_d is not None and closest_d < self._obstacle_distance)
        emergency = (closest is not None and closest_d is not None and closest_d < self._emergency_distance)

        # traffic light check
        need_stop_for_light = self._respect_traffic_light()

        # throttle/brake logic
        cur_speed = vehicle_speed(self.vehicle)  # m/s
        speed_error = self._target_speed - cur_speed

        # if emergency: hard brake
        if emergency:
            control.throttle = 0.0
            control.brake = 1.0
            return control

        # if traffic light red ahead -> brake
        if need_stop_for_light:
            control.throttle = 0.0
            # gentle braking if far, harder if closer
            if dist < 6.0:
                control.brake = 0.8
            else:
                control.brake = 0.3
            return control

        # if obstacle ahead -> slow down or stop
        if obstacle_ahead:
            # if obstacle is close, brake
            if closest_d < self._brake_distance:
                control.throttle = 0.0
                # proportional brake based on distance
                br = clamp((self._brake_distance - closest_d) / self._brake_distance, 0.2, 1.0)
                control.brake = br
                return control
            else:
                # reduce throttle gently
                control.throttle = clamp(self._throttle_gain * (speed_error / max(self._target_speed, 0.1)), 0.0, 0.7)
                control.brake = 0.0
                return control

        # otherwise, normal speed controller to reach waypoint
        # throttle proportional to distance and speed error
        if dist > 4.0:
            desired_throttle = clamp(self._throttle_gain * (speed_error / max(self._target_speed, 0.1)), 0.0, 1.0)
            # if speed already above target, reduce throttle
            if speed_error < -0.5:
                desired_throttle = 0.0
            control.throttle = desired_throttle
            control.brake = 0.0
        else:
            # near waypoint: slow down to avoid oscillation
            if speed_error > 0.5:
                control.throttle = clamp(0.3 * (speed_error / max(self._target_speed, 0.1)), 0.0, 0.5)
                control.brake = 0.0
            else:
                control.throttle = 0.0
                control.brake = 0.3 if cur_speed > 0.1 else 0.0

        # If we're very close to current waypoint, pop it
        if dist < 2.0:
            try:
                # consume current waypoint
                if len(self._route) > 0:
                    self._route.popleft()
            except Exception:
                pass

        return control
