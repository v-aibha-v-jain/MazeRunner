import tkinter as tk
from tkinter import ttk
import numpy as np
from typing import Optional, List, Tuple
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt


class GridVisualizer:
    
    def __init__(self, canvas: tk.Canvas, grid_size: int = 10, cell_size: int = 50):
        self.canvas = canvas
        self.grid_size = grid_size
        self.cell_size = cell_size
        
        self.color_free = '#FFFFFF'
        self.color_obstacle = '#000000'
        self.color_start = '#00FF00'
        self.color_goal = '#FF0000'
        self.color_path = '#0000FF'
        
        self.cells = {}
        self.path_lines = []
        
        self._create_grid()
    
    def _create_grid(self):
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                x1 = col * self.cell_size
                y1 = row * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size
                
                rect = self.canvas.create_rectangle(
                    x1, y1, x2, y2,
                    fill=self.color_free,
                    outline='#CCCCCC',
                    width=1
                )
                self.cells[(row, col)] = rect
    
    def update_visualization(self, grid: np.ndarray, start: Tuple[int, int], 
                           goal: Tuple[int, int], path: Optional[List[Tuple[int, int]]] = None):
        for line in self.path_lines:
            self.canvas.delete(line)
        self.path_lines = []
        
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                rect = self.cells[(row, col)]
                
                if (row, col) == start:
                    color = self.color_start
                elif (row, col) == goal:
                    color = self.color_goal
                elif grid[row, col] == 1:
                    color = self.color_obstacle
                else:
                    color = self.color_free
                
                self.canvas.itemconfig(rect, fill=color)
        
        if path and len(path) > 1:
            for i in range(len(path) - 1):
                r1, c1 = path[i]
                r2, c2 = path[i + 1]
                
                x1 = c1 * self.cell_size + self.cell_size // 2
                y1 = r1 * self.cell_size + self.cell_size // 2
                x2 = c2 * self.cell_size + self.cell_size // 2
                y2 = r2 * self.cell_size + self.cell_size // 2
                
                line = self.canvas.create_line(
                    x1, y1, x2, y2,
                    fill=self.color_path,
                    width=3,
                    capstyle=tk.ROUND
                )
                self.path_lines.append(line)
    
    def get_cell_from_coords(self, x: int, y: int) -> Optional[Tuple[int, int]]:
        col = x // self.cell_size
        row = y // self.cell_size
        
        if 0 <= row < self.grid_size and 0 <= col < self.grid_size:
            return (row, col)
        return None


class HeatmapVisualizer:
    
    def __init__(self, parent_frame: tk.Frame, grid_size: int = 10):
        self.grid_size = grid_size
        
        self.figure = Figure(figsize=(5, 5), dpi=100)
        self.ax = self.figure.add_subplot(111)
        
        self.canvas = FigureCanvasTkAgg(self.figure, master=parent_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        
        self.im = None
        self._init_plot()
    
    def _init_plot(self):
        self.ax.set_title('Neural Network Heatmap', fontsize=12, fontweight='bold')
        self.ax.set_xlabel('Column')
        self.ax.set_ylabel('Row')
        self.ax.set_xlim(-0.5, self.grid_size - 0.5)
        self.ax.set_ylim(self.grid_size - 0.5, -0.5)
        self.ax.set_aspect('equal')
        
        for i in range(self.grid_size + 1):
            self.ax.axhline(i - 0.5, color='gray', linewidth=0.5, alpha=0.3)
            self.ax.axvline(i - 0.5, color='gray', linewidth=0.5, alpha=0.3)
        
        self.canvas.draw()
    
    def update_heatmap(self, heatmap: np.ndarray, start: Tuple[int, int], 
                      goal: Tuple[int, int]):
        if self.im is not None:
            self.im.remove()
        
        self.im = self.ax.imshow(
            heatmap,
            cmap='YlOrRd',
            interpolation='nearest',
            vmin=0,
            vmax=1,
            alpha=0.8,
            extent=[-0.5, self.grid_size - 0.5, self.grid_size - 0.5, -0.5]
        )
        
        self.ax.plot(start[1], start[0], 'go', markersize=15, markeredgecolor='black', markeredgewidth=2, label='Start')
        self.ax.plot(goal[1], goal[0], 'rs', markersize=15, markeredgecolor='black', markeredgewidth=2, label='Goal')
        
        if not hasattr(self, 'colorbar'):
            self.colorbar = self.figure.colorbar(self.im, ax=self.ax, fraction=0.046, pad=0.04)
            self.colorbar.set_label('Path Probability', rotation=270, labelpad=15)
        
        self.canvas.draw()
    
    def get_widget(self) -> tk.Widget:
        return self.canvas_widget


class StatsPanel:
    
    def __init__(self, parent_frame: tk.Frame):
        self.frame = tk.LabelFrame(parent_frame, text="Statistics", font=('Arial', 10, 'bold'), padx=10, pady=10)
        
        self.labels = {}
        stats_names = [
            ('path_length', 'Path Length:'),
            ('obstacles', 'Obstacles:'),
            ('total_updates', 'Training Updates:'),
            ('total_samples', 'Training Samples:'),
            ('avg_recent_loss', 'Avg Recent Loss:'),
        ]
        
        for i, (key, text) in enumerate(stats_names):
            label_text = tk.Label(self.frame, text=text, font=('Arial', 9), anchor='w')
            label_text.grid(row=i, column=0, sticky='w', pady=2)
            
            label_value = tk.Label(self.frame, text='0', font=('Arial', 9, 'bold'), anchor='w')
            label_value.grid(row=i, column=1, sticky='w', padx=(10, 0), pady=2)
            
            self.labels[key] = label_value
        
        self.status_label = tk.Label(self.frame, text='● Ready', font=('Arial', 9, 'bold'), 
                                     fg='green', anchor='w')
        self.status_label.grid(row=len(stats_names), column=0, columnspan=2, sticky='w', pady=(10, 0))
    
    def update_stats(self, stats: dict):
        for key, label in self.labels.items():
            if key in stats:
                value = stats[key]
                if isinstance(value, float):
                    label.config(text=f'{value:.4f}')
                else:
                    label.config(text=str(value))
        
        if stats.get('path_exists', False):
            self.status_label.config(text='● Path Found', fg='green')
        else:
            self.status_label.config(text='● No Path', fg='red')
    
    def get_frame(self) -> tk.Frame:
        return self.frame


def test_visualizer():
    root = tk.Tk()
    root.title("Visualizer Test")
    
    canvas = tk.Canvas(root, width=500, height=500, bg='white')
    canvas.pack(side=tk.LEFT, padx=10, pady=10)
    
    grid_viz = GridVisualizer(canvas, grid_size=10, cell_size=50)
    
    grid = np.zeros((10, 10))
    grid[3:7, 5] = 1
    
    start = (0, 0)
    goal = (9, 9)
    path = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (2, 6), (3, 6), (4, 6), (5, 6), (6, 6), (7, 6), (8, 6), (9, 6), (9, 7), (9, 8), (9, 9)]
    
    grid_viz.update_visualization(grid, start, goal, path)
    
    heatmap_frame = tk.Frame(root)
    heatmap_frame.pack(side=tk.LEFT, padx=10, pady=10)
    
    heatmap_viz = HeatmapVisualizer(heatmap_frame, grid_size=10)
    heatmap_viz.get_widget().pack()
    
    heatmap = np.random.random((10, 10))
    for r, c in path:
        heatmap[r, c] = 0.9
    
    heatmap_viz.update_heatmap(heatmap, start, goal)
    
    root.mainloop()


if __name__ == "__main__":
    test_visualizer()
