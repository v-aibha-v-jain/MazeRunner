import sys
import os
import tkinter as tk
from tkinter import ttk, messagebox

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from PyScripts.main import MazeRunnerEngine
from Frontend.visualizer import GridVisualizer, HeatmapVisualizer, StatsPanel


class MazeRunnerGUI:
    def __init__(self, root: tk.Tk, grid_size: int = 10):
        self.root = root
        self.grid_size = grid_size
        self.cell_size = 50
        
        self.engine = MazeRunnerEngine(grid_size)
        
        self.mode = 'obstacle'
        self.is_dragging = False
        
        self._setup_ui()
        self._bind_events()
        
        self.update_display()
        
        print("GUI initialized successfully")
    
    def _setup_ui(self):
        self.root.title("MazeRunner - Interactive Path Learning")
        self.root.geometry("1400x750")
        self.root.resizable(False, False)
        
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        left_panel = tk.Frame(main_frame, bg='#f0f0f0')
        left_panel.pack(side=tk.LEFT, padx=10)
        
        grid_title = tk.Label(left_panel, text="Interactive Grid", font=('Arial', 14, 'bold'), bg='#f0f0f0')
        grid_title.pack(pady=(0, 10))
        
        canvas_size = self.grid_size * self.cell_size
        self.grid_canvas = tk.Canvas(left_panel, width=canvas_size, height=canvas_size, bg='white', highlightthickness=2, highlightbackground='#333')
        self.grid_canvas.pack()
        
        self.grid_viz = GridVisualizer(self.grid_canvas, self.grid_size, self.cell_size)
        
        self._create_control_panel(left_panel)
        
        middle_panel = tk.Frame(main_frame, bg='#f0f0f0')
        middle_panel.pack(side=tk.LEFT, padx=10)
        
        heatmap_title = tk.Label(middle_panel, text="Neural Network Prediction", font=('Arial', 14, 'bold'), bg='#f0f0f0')
        heatmap_title.pack(pady=(0, 10))
        
        heatmap_frame = tk.Frame(middle_panel, bg='white', relief=tk.RAISED, borderwidth=2)
        heatmap_frame.pack()
        
        self.heatmap_viz = HeatmapVisualizer(heatmap_frame, self.grid_size)
        self.heatmap_viz.get_widget().pack()
        
        right_panel = tk.Frame(main_frame, bg='#f0f0f0')
        right_panel.pack(side=tk.LEFT, padx=10, fill=tk.Y)
        
        self.stats_panel = StatsPanel(right_panel)
        self.stats_panel.get_frame().pack(pady=10, fill=tk.X)
        
        self._create_instructions(right_panel)
    
    def _create_control_panel(self, parent):
        control_frame = tk.LabelFrame(parent, text="Controls", font=('Arial', 10, 'bold'), 
                                      padx=10, pady=10)
        control_frame.pack(pady=10, fill=tk.X)
        
        mode_label = tk.Label(control_frame, text="Edit Mode:", font=('Arial', 9))
        mode_label.grid(row=0, column=0, columnspan=2, sticky='w', pady=(0, 5))
        
        self.mode_var = tk.StringVar(value='obstacle')
        
        modes = [
            ('Toggle Obstacles', 'obstacle'),
            ('Move Start (Green)', 'start'),
            ('Move End (Red)', 'goal')
        ]
        
        for i, (text, mode) in enumerate(modes):
            rb = tk.Radiobutton(control_frame, text=text, variable=self.mode_var, 
                               value=mode, font=('Arial', 9),
                               command=self._on_mode_change)
            rb.grid(row=i+1, column=0, columnspan=2, sticky='w', pady=2)
        
        tk.Label(control_frame, text="", font=('Arial', 1)).grid(row=5, column=0)
        
        btn_clear = tk.Button(control_frame, text="Clear Grid", command=self.clear_grid,
                             font=('Arial', 9), bg='#ff9999', width=15)
        btn_clear.grid(row=6, column=0, columnspan=2, pady=5)
        
        btn_random = tk.Button(control_frame, text="Random Obstacles", command=self.random_obstacles,
                              font=('Arial', 9), bg='#99ccff', width=15)
        btn_random.grid(row=7, column=0, columnspan=2, pady=5)
        
        btn_save = tk.Button(control_frame, text="Save Model", command=self.save_model,
                            font=('Arial', 9), bg='#99ff99', width=15)
        btn_save.grid(row=8, column=0, columnspan=2, pady=5)
        
        btn_load = tk.Button(control_frame, text="Load Model", command=self.load_model,
                            font=('Arial', 9), bg='#ffff99', width=15)
        btn_load.grid(row=9, column=0, columnspan=2, pady=5)
    
    def _create_instructions(self, parent):
        instructions_frame = tk.LabelFrame(parent, text="Instructions", 
                                          font=('Arial', 10, 'bold'), 
                                          padx=10, pady=10)
        instructions_frame.pack(pady=10, fill=tk.BOTH, expand=True)
        
        instructions = [
            "🖱️ Click/Drag to edit grid",
            "",
            "🟩 Green = Start Position",
            "🟥 Red = End Position",
            "⬛ Black = Obstacles",
            "🔵 Blue Line = Computed Path",
            "",
            "🔥 Heatmap shows neural",
            "   network's predictions",
            "",
            "💡 Model learns from each",
            "   path computation",
            "",
            "📊 Watch loss decrease as",
            "   model improves!",
        ]
        
        for i, text in enumerate(instructions):
            label = tk.Label(instructions_frame, text=text, 
                           font=('Arial', 9), anchor='w', justify=tk.LEFT)
            label.pack(anchor='w', pady=2)
    
    def _bind_events(self):
        self.grid_canvas.bind('<Button-1>', self._on_click)
        self.grid_canvas.bind('<B1-Motion>', self._on_drag)
        self.grid_canvas.bind('<ButtonRelease-1>', self._on_release)
    
    def _on_mode_change(self):
        self.mode = self.mode_var.get()
    
    def _on_click(self, event):
        self.is_dragging = True
        self._handle_cell_interaction(event.x, event.y)
    
    def _on_drag(self, event):
        if self.is_dragging:
            self._handle_cell_interaction(event.x, event.y)
    
    def _on_release(self, event):
        self.is_dragging = False
    
    def _handle_cell_interaction(self, x: int, y: int):
        cell = self.grid_viz.get_cell_from_coords(x, y)
        
        if cell is None:
            return
        
        row, col = cell
        
        if self.mode == 'obstacle':
            current_state = self.engine.grid[row, col]
            self.engine.set_obstacle(row, col, current_state == 0)
            
        elif self.mode == 'start':
            self.engine.set_start(row, col)
            
        elif self.mode == 'goal':
            self.engine.set_goal(row, col)
        
        self.update_display()
    
    def update_display(self):
        viz_data = self.engine.get_visualization_data()
        
        self.grid_viz.update_visualization(
            viz_data['grid'],
            viz_data['start'],
            viz_data['goal'],
            viz_data['path']
        )
        
        if viz_data['heatmap'] is not None:
            self.heatmap_viz.update_heatmap(
                viz_data['heatmap'],
                viz_data['start'],
                viz_data['goal']
            )
        
        self.stats_panel.update_stats(viz_data['stats'])
        
        self.root.update_idletasks()
    
    def clear_grid(self):
        self.engine.reset_grid()
        self.update_display()
    
    def random_obstacles(self):
        self.engine.randomize_obstacles(density=0.2)
        self.update_display()
    
    def save_model(self):
        try:
            filepath = os.path.join(os.path.dirname(__file__), '..', 'Models', 'trained_model.pth')
            self.engine.save_model(filepath)
            messagebox.showinfo("Success", "Model saved successfully!")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save model: {str(e)}")
    
    def load_model(self):
        try:
            filepath = os.path.join(os.path.dirname(__file__), '..', 'Models', 'trained_model.pth')
            self.engine.load_model(filepath)
            self.update_display()
            messagebox.showinfo("Success", "Model loaded successfully!")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")


def main():
    root = tk.Tk()
    app = MazeRunnerGUI(root, grid_size=10)
    
    print("\n" + "="*50)
    print("MazeRunner Interactive Application")
    print("="*50)
    print("\nApplication ready! Start interacting with the grid.")
    print("The neural network will learn from each path computation.\n")
    
    root.mainloop()


if __name__ == "__main__":
    main()
