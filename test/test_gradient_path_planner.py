import json
import pytest
import numpy as np
from pathlib import Path
import sys

# Ensure the source directory is in the path
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir / "src/components/plan/gradient"))

try:
    from gradient_path_planner import GradientPathPlanner
except ImportError:
    # Fallback for different execution environments
    sys.path.append(str(Path(__file__).parent.parent / "src/components/plan/gradient"))
    from gradient_path_planner import GradientPathPlanner

def test_gradient_path_planner_indexing_and_gradient(tmp_path):
    potential_file = tmp_path / "potential.json"
    
    # The map is 4 x 3 cells of 1 m from (0, 0)
    # Potential grows by 1 per meter in x direction, gradient is (1.0, 0.0)
    data = {
        "metadata": {
            "resolution": 1.0, 
            "width": 4, 
            "height": 3, 
            "origin": [0.0, 0.0]
        },
        "goal_pos": [3.5, 1.5],
        "potential_grid": [[0.0, 1.0, 2.0, 3.0]] * 3
    }
    
    with open(potential_file, "w") as f:
        json.dump(data, f)

    planner = GradientPathPlanner(str(potential_file), start=(0.5, 0.5))
    
    # Test _world_to_grid
    # Positions slightly left of or below origin should return None
    assert planner._world_to_grid(-0.5, 0.5) is None
    assert planner._world_to_grid(0.5, -0.5) is None
    # Position at origin center should return (0, 0)
    assert planner._world_to_grid(0.5, 0.5) == (0, 0)
    
    # Test _compute_gradient at boundaries
    # Left edge: (0.5, 1.5) should yield gradient (1.0, 0.0)
    grad_left = planner._compute_gradient(0.5, 1.5)
    assert grad_left[0] == pytest.approx(1.0)
    assert grad_left[1] == pytest.approx(0.0)
    
    # Right edge: (3.5, 1.5) should yield gradient (1.0, 0.0)
    grad_right = planner._compute_gradient(3.5, 1.5)
    assert grad_right[0] == pytest.approx(1.0)
    assert grad_right[1] == pytest.approx(0.0)
