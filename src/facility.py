import yaml
import math
import os

class Pose:
    def __init__(self, x, y, theta):
        self.x = float(x)
        self.y = float(y)
        self.theta = float(theta)

    def __repr__(self):
        return f"Pose(x={self.x}, y={self.y}, theta={self.theta})"

class IOStation:
    def __init__(self, station_id, x, y):
        self.id = station_id
        self.x = float(x)
        self.y = float(y)

    def __repr__(self):
        return f"IOStation(id={self.id}, x={self.x}, y={self.y})"

class Facility:
    def __init__(self, width, height, io_stations):
        self.width = float(width)
        self.height = float(height)
        self.io_stations = io_stations

    def __repr__(self):
        return f"Facility(w={self.width}, h={self.height}, io={self.io_stations})"

def rotate_point(px, py, cx, cy, theta_degrees):
    theta = int(round(theta_degrees)) % 360
    if theta == 0:
        return px, py
    elif theta == 90:
        return cx - (py - cy), cy + (px - cx)
    elif theta == 180:
        return cx - (px - cx), cy - (py - cy)
    elif theta == 270:
        return cx + (py - cy), cy - (px - cx)
    else:
        rad = math.radians(theta_degrees)
        cos_t = math.cos(rad)
        sin_t = math.sin(rad)
        dx = px - cx
        dy = py - cy
        rx = cx + dx * cos_t - dy * sin_t
        ry = cy + dx * sin_t + dy * cos_t
        return rx, ry

def transform_facility(facility, pose):
    """
    Transforms a facility shape and its IO stations based on a given pose.
    Rotation is centered at the top-left corner of the facility shape: (0.0, height).
    """
    w = facility.width
    h = facility.height
    cx = 0.0
    cy = h
    
    # 4 corners of the facility rect
    corners = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
    transformed_corners = []
    for px, py in corners:
        rx, ry = rotate_point(px, py, cx, cy, pose.theta)
        transformed_corners.append((rx + pose.x, ry + pose.y))
        
    xs = [c[0] for c in transformed_corners]
    ys = [c[1] for c in transformed_corners]
    
    transformed_io_stations = []
    for io in facility.io_stations:
        # Treat YAML coordinates as grid cell indices; convert to cell center (index + 0.5)
        # to ensure that rotation handles all coordinate states symmetrically.
        ox, oy = io.x + 0.5, io.y + 0.5
        rx, ry = rotate_point(ox, oy, cx, cy, pose.theta)
        transformed_io_stations.append(IOStation(io.id, rx + pose.x, ry + pose.y))
        
    return {
        'min_x': min(xs),
        'max_x': max(xs),
        'min_y': min(ys),
        'max_y': max(ys),
        'io_stations': transformed_io_stations
    }

def load_facilities_from_file(file_path):
    with open(file_path, 'r') as f:
        data = yaml.safe_load(f)
    
    facilities = []
    for item in data:
        io_stations = []
        if 'io_stations' in item and item['io_stations'] is not None:
            for io in item['io_stations']:
                io_stations.append(IOStation(io['id'], io['x'], io['y']))
        facilities.append(Facility(item['width'], item['height'], io_stations))
    return facilities

def load_facilities_from_file_with_repeat(file_path, repeat):
    facilities = load_facilities_from_file(file_path)
    repeated = []
    for i, fac in enumerate(facilities):
        for r in range(repeat):
            # Deep clone with unique IO ids
            new_io = []
            new_idx = len(repeated)
            for j, io in enumerate(fac.io_stations):
                new_io.append(IOStation(f"{new_idx}-{j}", io.x, io.y))
            repeated.append(Facility(fac.width, fac.height, new_io))
    return repeated

def load_flow_pair_from_file(file_path):
    with open(file_path, 'r') as f:
        data = yaml.safe_load(f)
    flows = []
    for item in data:
        flows.append((item['from'], item['to']))
    return flows
