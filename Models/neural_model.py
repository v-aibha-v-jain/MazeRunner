import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, List
import os


class PathPredictorCNN(nn.Module):
    
    def __init__(self, grid_size: int = 10):
        super(PathPredictorCNN, self).__init__()
        
        self.grid_size = grid_size
        
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 16, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(16, 1, kernel_size=1)
        
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.sigmoid(self.conv4(x))
        return x


class PathLearner:
    
    def __init__(self, grid_size: int = 10, learning_rate: float = 0.001):
        self.grid_size = grid_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = PathPredictorCNN(grid_size).to(self.device)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.BCELoss()
        
        self.training_samples = []
        self.losses = []
        self.max_samples = 100
        
        print(f"Model initialized on {self.device}")
        print(f"Total parameters: {sum(p.numel() for p in self.model.parameters())}")
    
    def encode_grid_state(self, grid: np.ndarray, start: Tuple[int, int], 
                         goal: Tuple[int, int]) -> torch.Tensor:
        obstacles = torch.tensor(grid, dtype=torch.float32)
        
        start_channel = torch.zeros_like(obstacles)
        start_channel[start[0], start[1]] = 1.0
        
        goal_channel = torch.zeros_like(obstacles)
        goal_channel[goal[0], goal[1]] = 1.0
        
        state = torch.stack([obstacles, start_channel, goal_channel], dim=0).unsqueeze(0)
        
        return state.to(self.device)
    
    def predict_heatmap(self, grid: np.ndarray, start: Tuple[int, int], 
                       goal: Tuple[int, int]) -> np.ndarray:
        self.model.eval()
        
        with torch.no_grad():
            state = self.encode_grid_state(grid, start, goal)
            heatmap = self.model(state)
            heatmap = heatmap.squeeze().cpu().numpy()
        
        return heatmap
    
    def train_step(self, grid: np.ndarray, start: Tuple[int, int], 
                  goal: Tuple[int, int], path_mask: np.ndarray, 
                  num_updates: int = 3) -> float:
        sample = (grid.copy(), start, goal, path_mask.copy())
        self.training_samples.append(sample)
        if len(self.training_samples) > self.max_samples:
            self.training_samples.pop(0)
        
        self.model.train()
        total_loss = 0.0
        
        for _ in range(num_updates):
            state = self.encode_grid_state(grid, start, goal)
            target = torch.tensor(path_mask, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)
            
            prediction = self.model(state)
            loss = self.criterion(prediction, target)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / num_updates
        self.losses.append(avg_loss)
        
        return avg_loss
    
    def experience_replay(self, num_samples: int = 5, num_updates: int = 2):
        if len(self.training_samples) < num_samples:
            return
        
        self.model.train()
        
        indices = np.random.choice(len(self.training_samples), 
                                  size=min(num_samples, len(self.training_samples)), 
                                  replace=False)
        
        for idx in indices:
            grid, start, goal, path_mask = self.training_samples[idx]
            
            for _ in range(num_updates):
                state = self.encode_grid_state(grid, start, goal)
                target = torch.tensor(path_mask, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)
                
                prediction = self.model(state)
                loss = self.criterion(prediction, target)
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
    
    def save_model(self, filepath: str):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'losses': self.losses,
            'num_samples': len(self.training_samples)
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        if not os.path.exists(filepath):
            print(f"Model file not found: {filepath}")
            return
        
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.losses = checkpoint['losses']
        print(f"Model loaded from {filepath}")
        print(f"Trained on {checkpoint['num_samples']} samples")
    
    def get_model_stats(self) -> dict:
        return {
            'total_samples': len(self.training_samples),
            'total_updates': len(self.losses),
            'avg_recent_loss': np.mean(self.losses[-10:]) if self.losses else 0.0,
            'min_loss': np.min(self.losses) if self.losses else 0.0
        }


def test_neural_model():
    learner = PathLearner(grid_size=10)
    
    grid = np.zeros((10, 10), dtype=np.float32)
    grid[3:7, 5] = 1
    
    start = (0, 0)
    goal = (9, 9)
    
    path_mask = np.zeros((10, 10), dtype=np.float32)
    path_mask[0, 0:6] = 1
    path_mask[0:10, 6] = 1
    
    print("\n=== Before Training ===")
    heatmap_before = learner.predict_heatmap(grid, start, goal)
    print(f"Prediction range: [{heatmap_before.min():.3f}, {heatmap_before.max():.3f}]")
    
    print("\n=== Training ===")
    for i in range(10):
        loss = learner.train_step(grid, start, goal, path_mask, num_updates=5)
        print(f"Iteration {i+1}, Loss: {loss:.4f}")
    
    print("\n=== After Training ===")
    heatmap_after = learner.predict_heatmap(grid, start, goal)
    print(f"Prediction range: [{heatmap_after.min():.3f}, {heatmap_after.max():.3f}]")
    print(f"\nPath cells avg confidence: {heatmap_after[path_mask == 1].mean():.3f}")
    print(f"Non-path cells avg confidence: {heatmap_after[path_mask == 0].mean():.3f}")
    
    stats = learner.get_model_stats()
    print(f"\n=== Model Stats ===")
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    test_neural_model()
