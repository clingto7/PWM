"""Portable center-of-mass impulse actions, independent of any solver."""
import math


def obstacle_launch_speed(friction, travel_to_contact_m, minimum_speed_m_s):
    """Category-neutral default speed with room for rigid-body contact loss."""
    point_mass_speed = math.sqrt(2*friction*9.81*travel_to_contact_m+1.0)
    return min(15.0, 1.15*max(minimum_speed_m_s, point_mass_speed))


def has_swept_support(mask, cell_m, origin_x, start_xy, target_xy,
                      size_xy, yaw_rad, travel_m):
    """Check that a rigid footprint can reach a target without crossing unknown support."""
    cosine, sine = math.cos(yaw_rad), math.sin(yaw_rad)
    offsets = [(cosine * dx - sine * dy, sine * dx + cosine * dy)
               for dx in (-size_xy[0]/2, size_xy[0]/2)
               for dy in (-size_xy[1]/2, size_xy[1]/2)]
    direction = (target_xy[0]-start_xy[0], target_xy[1]-start_xy[1])
    distance = math.hypot(*direction)
    if distance <= 0 or cell_m <= 0:
        return False
    steps = max(1, math.ceil(max(0.0, travel_m) / (cell_m/2)))
    for step in range(steps+1):
        fraction = min(max(0.0, travel_m), distance) * step / (steps*distance)
        x = start_xy[0] + direction[0]*fraction
        y = start_xy[1] + direction[1]*fraction
        for dx, dy in offsets:
            i = round((x+dx-origin_x)/cell_m)
            j = round((y+dy)/cell_m)
            if not (0 <= j < mask.shape[0] and 0 <= i < mask.shape[1] and mask[j, i]):
                return False
    return True


def action_records(velocities, mass, initial_position):
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError('dynamic body mass must be positive and finite')
    result = {}
    for name, vector in velocities.items():
        if not isinstance(name, str) or not name or '/' in name or name in ('.', '..'):
            raise ValueError(f'invalid action name: {name}')
        if len(vector) != 3 or not all(math.isfinite(float(v)) for v in vector):
            raise ValueError(f'action {name}: expected finite 3D delta velocity')
        values = [float(v) for v in vector]
        speed = math.sqrt(sum(v*v for v in values))
        if speed <= 0:
            raise ValueError(f'action {name}: zero impulse')
        result[name] = {'delta_velocity_m_s': values,
                        'magnitude_n_s': mass * speed,
                        'direction': [v/speed for v in values],
                        'application_point': 'center_of_mass',
                        'application_point_world_m': list(initial_position),
                        'target_obstacle_id': None}
    if not result:
        raise ValueError('at least one action is required')
    return result
