
import heapq
from collections import deque
from global_map import FREE


def get_walkable_neighbors(cell, global_map):

    row, col = cell
    neighbors = []

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for dr, dc in directions:
        r = row + dr
        c = col + dc

        if r < 0 or r >= global_map.n_rows or c < 0 or c >= global_map.n_cols:
            continue

        if global_map.grid[r][c] == FREE:
            neighbors.append((r, c))

    return neighbors

def reachable_cells_with_distance(global_map, start):
    
    if start is None:
        return {}

    distances = {start: 0}
    queue = deque([start])

    while queue:
        current = queue.popleft()
        for neighbor in get_walkable_neighbors(current, global_map):
            if neighbor not in distances:
                distances[neighbor] = distances[current] + 1
                queue.append(neighbor)

    return distances

def find_path(global_map, start, goal):
    
    distances = {start: 0}        
    predecessors = {}             
    visited = set()                

    priority_queue = [(0, start)]

    while priority_queue:
        current_dist, current = heapq.heappop(priority_queue)

        if current in visited:
            continue
        visited.add(current)

        if current == goal:
            return reconstruct_path(predecessors, start, goal)

        for neighbor in get_walkable_neighbors(current, global_map):
            new_dist = current_dist + 1  

            if neighbor not in distances or new_dist < distances[neighbor]:
                distances[neighbor] = new_dist
                predecessors[neighbor] = current
                heapq.heappush(priority_queue, (new_dist, neighbor))

    return None

def reconstruct_path(predecessors, start, goal):
    
    path = [goal]
    current = goal

    while current != start:
        current = predecessors[current]
        path.append(current)

    path.reverse()
    return path