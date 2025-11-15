import sys
import os
import numpy as np

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from Models.pathfinding import AStarPathfinder
from Models.neural_model import PathLearner


class MazeRunnerEngine:
    
    def __init__(self, grid_size: int = 10):
        self.grid_size = grid_size
        
        self.pathfinder = AStarPathfinder(grid_size)
        self.learner = PathLearner(grid_size)
        
        self.grid = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.start = (0, 0)
        self.goal = (9, 9)
        
        self.current_path = None
        self.current_heatmap = None
        
        self.total_updates = 0
        
        print(f"MazeRunner Engine initialized ({grid_size}x{grid_size})")
        
        self.update()
    
    def set_obstacle(self, row: int, col: int, is_obstacle: bool):
        if 0 <= row < self.grid_size and 0 <= col < self.grid_size:
            if (row, col) != self.start and (row, col) != self.goal:
                self.grid[row, col] = 1.0 if is_obstacle else 0.0
                self.update()
    
    def set_start(self, row: int, col: int):
        if 0 <= row < self.grid_size and 0 <= col < self.grid_size:
            if (row, col) != self.goal:
                self.grid[row, col] = 0.0
                self.start = (row, col)
                self.update()
    
    def set_goal(self, row: int, col: int):
        if 0 <= row < self.grid_size and 0 <= col < self.grid_size:
            if (row, col) != self.start:
                self.grid[row, col] = 0.0
                self.goal = (row, col)
                self.update()
    
    def update(self):
        grid_int = self.grid.astype(np.int32)
        self.current_path = self.pathfinder.find_path(grid_int, self.start, self.goal)
        
        self.current_heatmap = self.learner.predict_heatmap(self.grid, self.start, self.goal)
        
        if self.current_path is not None:
            path_mask = self.pathfinder.get_path_mask(self.current_path)
            loss = self.learner.train_step(self.grid, self.start, self.goal, path_mask, num_updates=3)
            self.total_updates += 1
            
            if self.total_updates % 5 == 0:
                self.learner.experience_replay(num_samples=3, num_updates=2)
            
            return loss
        
        return None
    
    def get_visualization_data(self) -> dict:
        return {
            'grid': self.grid.copy(),
            'start': self.start,
            'goal': self.goal,
            'path': self.current_path,
            'heatmap': self.current_heatmap,
            'stats': self.get_stats()
        }
    
    def get_stats(self) -> dict:
        model_stats = self.learner.get_model_stats()
        
        stats = {
            'total_updates': self.total_updates,
            'path_length': len(self.current_path) if self.current_path else 0,
            'path_exists': self.current_path is not None,
            'obstacles': int(np.sum(self.grid)),
            **model_stats
        }
        
        return stats
    
    def reset_grid(self):
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.update()
    
    def randomize_obstacles(self, density: float = 0.2):
        self.grid = (np.random.random((self.grid_size, self.grid_size)) < density).astype(np.float32)
        
        self.grid[self.start[0], self.start[1]] = 0.0
        self.grid[self.goal[0], self.goal[1]] = 0.0
        
        self.update()
    
    def save_model(self, filepath: str = 'maze_model.pth'):
        self.learner.save_model(filepath)
    
    def load_model(self, filepath: str = 'maze_model.pth'):
        self.learner.load_model(filepath)
        self.update()


def test_engine():
    print("=== Testing MazeRunner Engine ===\n")
    
    engine = MazeRunnerEngine(grid_size=10)
    
    print("Adding obstacles...")
    for i in range(3, 7):
        engine.set_obstacle(i, 5, True)
    
    print(f"\nInitial update...")
    loss = engine.update()
    print(f"Loss: {loss:.4f}" if loss else "No path found")
    
    stats = engine.get_stats()
    print(f"\nStats:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    if engine.current_path:
        print(f"\nPath found: {len(engine.current_path)} steps")
        print(f"Path: {engine.current_path[:5]}... (showing first 5)")
    
    if engine.current_heatmap is not None:
        print(f"\nHeatmap shape: {engine.current_heatmap.shape}")
        print(f"Heatmap range: [{engine.current_heatmap.min():.3f}, {engine.current_heatmap.max():.3f}]")
    
    print("\n=== Simulating 10 updates ===")
    for i in range(10):
        engine.randomize_obstacles(density=0.15)
        loss = engine.update()
        if loss:
            print(f"Update {i+1}: Loss = {loss:.4f}")
    
    final_stats = engine.get_stats()
    print(f"\nFinal Stats:")
    print(f"  Total updates: {final_stats['total_updates']}")
    print(f"  Avg recent loss: {final_stats['avg_recent_loss']:.4f}")
    print(f"  Total samples: {final_stats['total_samples']}")


if __name__ == "__main__":
    test_engine()
