import math
import src.facility as facility

def create_layout(layout, flow, resolution=1.0):
    workspace = layout['workspace']
    facilities = layout['facilities']
    poses = layout['poses']
    
    max_x = int(workspace[0] / resolution)
    max_y = int(workspace[1] / resolution)
    
    obstacles = set()
    
    for f, pose in zip(facilities, poses):
        transformed = facility.transform_facility(f, pose)
        
        min_x = transformed['min_x']
        max_x_val = transformed['max_x']
        min_y = transformed['min_y']
        max_y_val = transformed['max_y']
        
        start_x = int(min_x / resolution)
        end_x = int(math.ceil(max_x_val / resolution))
        start_y = int(min_y / resolution)
        end_y = int(math.ceil(max_y_val / resolution))
        
        for x in range(start_x, end_x):
            for y in range(start_y, end_y):
                if 0 <= x < max_x and 0 <= y < max_y:
                    obstacles.add((x, y))
                    
    def is_valid(x, y):
        if not (0 <= x < max_x and 0 <= y < max_y):
            return False
        if (x, y) in obstacles:
            return False
        return True

    def get_neighbors(x, y):
        candidates = [
            (x, y + 1),
            (x, y - 1),
            (x + 1, y),
            (x - 1, y)
        ]
        return [c for c in candidates if is_valid(c[0], c[1])]

    io_locations = {}
    for f, pose in zip(facilities, poses):
        transformed = facility.transform_facility(f, pose)
        for io in transformed['io_stations']:
            lx = int(math.floor(io.x / resolution))
            ly = int(math.floor(io.y / resolution))
            
            # Ensure IO station is within workspace boundaries
            if not (0 <= lx < max_x and 0 <= ly < max_y):
                return None
            
            if (lx, ly) in obstacles:
                neighbors = get_neighbors(lx, ly)
                if not neighbors:
                    return None
                io_locations[io.id] = neighbors[0]
            else:
                io_locations[io.id] = (lx, ly)
                
    agents = []
    for src_id, dst_id in flow:
        if src_id not in io_locations or dst_id not in io_locations:
            return None
        src_loc = io_locations[src_id]
        dst_loc = io_locations[dst_id]
        agents.append((src_loc, dst_loc))
        
    return {
        'obstacles': obstacles,
        'agents': agents,
        'io_locations': io_locations,
        'grid_size': (max_x, max_y)
    }
