"""Stateful camera controller for an online physics and rendering session."""
import math

import numpy as np


def unit(value):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError('camera vector must be finite 3D')
    length = float(np.linalg.norm(vector))
    if length < 1e-9:
        raise ValueError('camera vector must be nonzero')
    return vector / length


def rotate(vector, axis, angle):
    return (vector * math.cos(angle) + np.cross(axis, vector) * math.sin(angle)
            + axis * np.dot(axis, vector) * (1 - math.cos(angle)))


class OrbitFollowCamera:
    """Sweep around moving body, with damped and bounded camera translation.

    Pose zero matches source camera. Later calls advance by simulated time,
    independent of render wall time, so replayed controls reproduce poses.
    """

    def __init__(self, camera, initial_state, *, arc_deg=12, period_s=5,
                 follow_time_s=.25, follow_limit_m=.5):
        values = (arc_deg, period_s, follow_time_s, follow_limit_m)
        if (not all(math.isfinite(value) for value in values) or
                not 0 <= arc_deg <= 30 or period_s <= 0 or
                follow_time_s < 0 or follow_limit_m < 0):
            raise ValueError('invalid camera motion parameters')
        self.origin = np.asarray(camera['position_m'], dtype=float)
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError('invalid source camera position')
        self.forward = unit(camera['forward'])
        self.up = unit(camera['up'])
        if abs(float(np.dot(self.forward, self.up))) > 1e-5:
            raise ValueError('source camera axes are not orthogonal')
        self.target_origin = np.asarray(initial_state[:3], dtype=float)
        if self.target_origin.shape != (3,) or not np.isfinite(self.target_origin).all():
            raise ValueError('invalid initial controlled body position')
        self.smoothed = self.target_origin.copy()
        self.arc = math.radians(arc_deg)
        self.period_s = period_s
        self.follow_time_s = follow_time_s
        self.follow_limit_m = follow_limit_m
        self.elapsed_s = 0.0
        self.first_frame_time_s = None
        self.frames = 0

    def update(self, state, delta_s):
        target = np.asarray(state[:3], dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError('invalid controlled body position')
        if not math.isfinite(delta_s) or delta_s <= 0:
            raise ValueError('camera delta must be positive')
        self.elapsed_s += delta_s
        if self.frames:
            alpha = (1.0 if self.follow_time_s == 0 else
                     1 - math.exp(-delta_s / self.follow_time_s))
            self.smoothed += alpha * (target - self.smoothed)
        else:
            self.first_frame_time_s = self.elapsed_s
        self.frames += 1
        displacement = self.smoothed - self.target_origin
        length = float(np.linalg.norm(displacement))
        if length > self.follow_limit_m:
            displacement *= self.follow_limit_m / length
        orbit_time_s = self.elapsed_s - self.first_frame_time_s
        angle = self.arc * math.sin(2 * math.pi * orbit_time_s / self.period_s)
        position = self.target_origin + rotate(self.origin - self.target_origin,
                                               self.up, angle) + displacement
        forward = rotate(self.forward, self.up, angle)
        return {'position_m': position.tolist(), 'forward': forward.tolist(),
                'up': self.up.tolist(), 'time_s': self.elapsed_s,
                'orbit_yaw_deg': math.degrees(angle)}
