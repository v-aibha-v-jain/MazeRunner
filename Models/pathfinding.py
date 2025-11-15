import heapq
import numpy as np
from typing import List, Tuple, Optional


class AStarPathfinder:
    
    def __init__(self, grid_size: int = 10):
        self.grid_size = grid_size
        self.directions = [
            (0, 1),   # Right
            (1, 0),   # Down
            (0, -1),  # Left
            (-1, 0),  # Up
        ]
    
    def heuristic(self, pos: Tuple[int, int], goal: Tuple[int, int]) -> float:
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])
    
    def get_neighbors(self, pos: Tuple[int, int], grid: np.ndarray) -> List[Tuple[int, int]]:
        neighbors = []
        row, col = pos
        
        for dr, dc in self.directions:
            new_row, new_col = row + dr, col + dc
            
            if 0 <= new_row < self.grid_size and 0 <= new_col < self.grid_size:
                if grid[new_row, new_col] != 1:
                    neighbors.append((new_row, new_col))
        
        return neighbors
    
    def find_path(self, grid: np.ndarray, start: Tuple[int, int], 
                  goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        if grid[start[0], start[1]] == 1 or grid[goal[0], goal[1]] == 1:
            return None
        
        counter = 0
        open_set = [(0, counter, start)]
        counter += 1
        
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}
        
        came_from = {}
        
        closed_set = set()
        
        while open_set:
            current_f, _, current = heapq.heappop(open_set)
            
            if current in closed_set:
                continue
            
            if current == goal:
                return self.reconstruct_path(came_from, current)
            
            closed_set.add(current)
            
            for neighbor in self.get_neighbors(current, grid):
                if neighbor in closed_set:
                    continue
                
                tentative_g = g_score[current] + 1
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], counter, neighbor))
                    counter += 1
        
        return None
    
    def reconstruct_path(self, came_from: dict, current: Tuple[int, int]) -> List[Tuple[int, int]]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path
    
    def get_path_mask(self, path: Optional[List[Tuple[int, int]]]) -> np.ndarray:
        mask = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        
        if path is not None:
            for row, col in path:
                mask[row, col] = 1.0
        
        return mask


def test_pathfinding():
    pathfinder = AStarPathfinder(grid_size=10)
    
    grid = np.zeros((10, 10), dtype=np.int32)
    grid[2:8, 5] = 1
    
    start = (0, 0)
    goal = (9, 9)
    
    path = pathfinder.find_path(grid, start, goal)
    
    if path:
        print(f"Path found with {len(path)} steps:")
        print(path)
        
        visual = grid.copy().astype(str)
        for pos in path:
            visual[pos[0], pos[1]] = '*'
        visual[start[0], start[1]] = 'S'
        visual[goal[0], goal[1]] = 'G'
        
        print("\nVisualization:")
        for row in visual:
            print(' '.join(row))
    else:
        print("No path found!")


if __name__ == "__main__":
    test_pathfinding()
