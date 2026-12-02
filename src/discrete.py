import src.facility as facility
import math

CELL_SIZE = 1.0
GRID_SIZE = 18
WORKSPACE = 18.0
METERS_PER_CELL = 1.0

def scale_facility_to_grid(f):
    scale = 1.0 / METERS_PER_CELL
    w = f.width * scale
    h = f.height * scale
    io_stations = [
        facility.IOStation(io.id, io.x * scale, io.y * scale)
        for io in f.io_stations
    ]
    return facility.Facility(w, h, io_stations)

def scale_facilities_to_grid(facilities):
    return [scale_facility_to_grid(f) for f in facilities]

class GridPose:
    def __init__(self, x, y, rot):
        self.x = int(x)
        self.y = int(y)
        self.rot = int(rot) % 4

    def to_continuous_pose(self, grid_facility):
        h = grid_facility.height
        desired_x = float(self.x) * CELL_SIZE
        desired_y = float(self.y) * CELL_SIZE
        return facility.Pose(desired_x, desired_y - h, float(self.rot) * 90.0)

    def __repr__(self):
        return f"GridPose(x={self.x}, y={self.y}, rot={self.rot})"

def genes_to_grid_poses(genes):
    poses = []
    for i in range(0, len(genes), 3):
        poses.append(GridPose(genes[i], genes[i+1], genes[i+2]))
    return poses

def effective_size(f, rot):
    w = int(round(f.width / METERS_PER_CELL))
    h = int(round(f.height / METERS_PER_CELL))
    if rot % 2 == 0:
        return w, h
    else:
        return h, w

def is_bounds_valid(f, x, y, rot):
    w = int(round(f.width / METERS_PER_CELL))
    h = int(round(f.height / METERS_PER_CELL))
    
    if rot == 0:
        return (x + w <= GRID_SIZE) and (y >= h)
    elif rot == 1:
        return (x + h <= GRID_SIZE) and (y + w <= GRID_SIZE)
    elif rot == 2:
        return (x >= w) and (y + h <= GRID_SIZE)
    elif rot == 3:
        return (x + h <= GRID_SIZE) and (y + w <= GRID_SIZE)
    return False

def has_collision(facilities, poses):
    grid = [[False for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
    grid_facilities = scale_facilities_to_grid(facilities)
    
    for f_idx, (f, p) in enumerate(zip(facilities, poses)):
        gf = grid_facilities[f_idx]
        pose = p.to_continuous_pose(gf)
        transformed = facility.transform_facility(gf, pose)
        
        min_x = transformed['min_x']
        max_x_val = transformed['max_x']
        min_y = transformed['min_y']
        max_y_val = transformed['max_y']
        
        start_x = int(min_x / CELL_SIZE)
        end_x = int(math.ceil(max_x_val / CELL_SIZE))
        start_y = int(min_y / CELL_SIZE)
        end_y = int(math.ceil(max_y_val / CELL_SIZE))
        
        # Check boundaries first (out of workspace)
        if start_x < 0 or end_x > GRID_SIZE or start_y < 0 or end_y > GRID_SIZE:
            return True
            
        for x in range(start_x, end_x):
            for y in range(start_y, end_y):
                if grid[x][y]:
                    return True
                grid[x][y] = True
    return False

def to_continuous_layout(facilities, poses):
    grid_facilities = scale_facilities_to_grid(facilities)
    cposes = [
        p.to_continuous_pose(gf)
        for gf, p in zip(grid_facilities, poses)
    ]
    return {
        'workspace': (WORKSPACE, WORKSPACE),
        'facilities': grid_facilities,
        'poses': cposes
    }

def calculate_density_score(poses):
    if not poses:
        return 0.0
    n = float(len(poses))
    avg_x = sum(p.x for p in poses) / n
    avg_y = sum(p.y for p in poses) / n
    return sum(abs(p.x - avg_x) + abs(p.y - avg_y) for p in poses)
