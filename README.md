# MazeRunner - Interactive Path Learning System

A real-time interactive application that combines A\* pathfinding with neural network learning to visualize how AI learns optimal path prediction.

## 🎯 Features

- **Interactive 10x10 Grid**: Click and drag to add/remove obstacles
- **Dynamic Start/Goal**: Reposition start (green) and goal (red) points anywhere
- **Real-time Pathfinding**: A\* algorithm computes optimal path instantly
- **Neural Network Learning**: Lightweight CNN learns to predict paths
- **Dual Visualization**: See computed path vs. AI prediction side-by-side
- **Live Training**: Model updates with every grid change
- **Progressive Learning**: Watch the heatmap improve as the model trains

## 📁 Project Structure

```
MazeRunner/
├── Frontend/
│   ├── gui.py              # Main GUI application
│   └── visualizer.py       # Grid and heatmap visualization
├── PyScripts/
│   └── main.py             # Core engine (pathfinding + learning)
├── Models/
│   ├── pathfinding.py      # A* algorithm implementation
│   ├── neural_model.py     # CNN model and training logic
│   └── trained_model.pth   # (generated) Saved model weights
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup Steps

1. **Navigate to project directory**:

   ```bash
   cd MazeRunner
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   python Frontend/gui.py
   ```

## 🎮 How to Use

### Interface Overview

The application has three main panels:

1. **Left Panel - Interactive Grid**

   - Green cell = Start position
   - Red cell = Goal position
   - Black cells = Obstacles
   - Blue line = Computed optimal path

2. **Middle Panel - Neural Network Heatmap**

   - Color intensity shows prediction confidence
   - Yellow/Red = High probability of being on path
   - Purple = Low probability

3. **Right Panel - Statistics & Controls**
   - Real-time training metrics
   - Model save/load options

### Controls

**Edit Modes**:

- **Toggle Obstacles**: Click/drag to add or remove obstacles
- **Move Start**: Click to reposition the start point (green)
- **Move Goal**: Click to reposition the goal point (red)

**Action Buttons**:

- **Clear Grid**: Remove all obstacles
- **Random Obstacles**: Generate random obstacle pattern
- **Save Model**: Save trained neural network weights
- **Load Model**: Load previously saved model

### Learning Behavior

1. **Initial State**: Heatmap shows random predictions (untrained)
2. **After 10-20 interactions**: Model learns basic obstacle avoidance
3. **After 50+ interactions**: Model predicts paths with 70-90% accuracy
4. **Watch the loss**: Decreases as model improves


```
┌─────────────────────────────────────────────────────────────┐
│                         USER INPUT                          │
│                    (Mouse clicks on GUI)                    │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                    Frontend/gui.py                          │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ MazeRunnerGUI.__init__()                             │   │
│  │  └─ Initializes MazeRunnerEngine (from PyScripts)    │   │
│  │  └─ Creates GridVisualizer & HeatmapVisualizer       │   │
│  └──────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ _handle_cell_interaction(x, y)                       │   │
│  │  └─ Converts pixel coords to grid coords             │   │
│  │  └─ Calls engine.set_obstacle/set_start/set_goal     │   │
│  │  └─ Triggers update_display()                        │   │
│  └──────────────────────────────────────────────────────┘   │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                   PyScripts/main.py                         │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ MazeRunnerEngine.__init__()                          │   │
│  │  ├─ AStarPathfinder(grid_size=10)                    │   │
│  │  ├─ PathLearner(grid_size=10, lr=0.001)              │   │
│  │  └─ self.grid = np.zeros((10,10))                    │   │
│  └──────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ set_obstacle(row, col, is_obstacle) ────┐            │   │
│  │ set_start(row, col) ────────────────────┼─→ update() │   │
│  │ set_goal(row, col) ─────────────────────┘            │   │
│  └──────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ update()  [CORE ORCHESTRATION]                       │   │
│  │  ├─ 1. pathfinder.find_path(grid, start, goal)       │   │
│  │  │     └─ Returns: List[(row,col)] or None           │   │
│  │  ├─ 2. learner.predict_heatmap(grid, start, goal)    │   │
│  │  │     └─ Returns: np.array(10,10) [0.0-1.0]         │   │
│  │  └─ 3. learner.train_step(grid, start, goal, mask)   │   │
│  │        └─ Updates neural network weights             │   │
│  └──────────────────────────────────────────────────────┘   │
└────────────┬───────────────────────┬────────────────────────┘
             │                       │
             ▼                       ▼
┌────────────────────────┐  ┌──────────────────────────────┐
│ Models/pathfinding.py  │  │  Models/neural_model.py      │
└────────────────────────┘  └──────────────────────────────┘
             │                       │
             ▼                       ▼
┌─────────────────────────────────────────────────────────────┐
│                    Frontend/visualizer.py                   │
│  ├─ GridVisualizer.update_visualization()                   │
│  └─ HeatmapVisualizer.update_heatmap()                      │
└─────────────────────────────────────────────────────────────┘
```

## 🧠 Technical Details

### Algorithms

**A\* Pathfinding**:

- Optimal shortest path algorithm
- Uses Manhattan distance heuristic
- Guarantees optimal solution if path exists

**Neural Network Architecture**:

```
Input: 10x10x3 (obstacles, start, goal)
  ↓
Conv2D(16) → ReLU
  ↓
Conv2D(32) → ReLU
  ↓
Conv2D(16) → ReLU
  ↓
Conv2D(1) → Sigmoid
  ↓
Output: 10x10 heatmap
```

**Training Strategy**:

- Online learning: Updates after each grid change
- Loss function: Binary Cross-Entropy
- Experience replay: Stores last 100 samples
- 3 gradient updates per new sample
- Periodic replay every 5 updates

### Key Technologies

| Component     | Technology    | Purpose                    |
| ------------- | ------------- | -------------------------- |
| GUI           | Tkinter       | Native Python UI framework |
| Pathfinding   | A\* Algorithm | Optimal path computation   |
| Neural Net    | PyTorch CNN   | Path prediction learning   |
| Visualization | Matplotlib    | Heatmap rendering          |
| Arrays        | NumPy         | Fast numerical operations  |

## 🔬 Testing Individual Components

Each module can be tested independently:

**Test Pathfinding**:

```bash
python Models/pathfinding.py
```

**Test Neural Model**:

```bash
python Models/neural_model.py
```

**Test Engine**:

```bash
python PyScripts/main.py
```

**Test Visualizer**:

```bash
python Frontend/visualizer.py
```

## 📊 Example Workflow

1. Start application
2. Add obstacles by clicking cells
3. Watch blue path update automatically
4. Observe heatmap gradually match the path
5. Move start/goal to see immediate recalculation
6. Check statistics to see training progress
7. Save model to preserve learning

## 🎓 Educational Value

This project demonstrates:

- **Pathfinding Algorithms**: Classic A\* implementation
- **Neural Networks**: Convolutional architecture for spatial data
- **Online Learning**: Real-time model training
- **Human-AI Interaction**: Direct manipulation interface
- **Visualization**: Dual-panel comparison of algorithm vs. learning

## 📝 Future Enhancements

- [ ] Grid size customization (15x15, 20x20)
- [ ] Different pathfinding algorithms (Dijkstra, BFS)
- [ ] Diagonal movement support
- [ ] Animation of A\* search process
- [ ] Multiple start/goal pairs
- [ ] Save/load grid configurations
- [ ] Export training history graphs


## 📄 License

MIT License - Feel free to use and modify for educational purposes.

---