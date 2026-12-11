"""Download + preprocess a challenge's exploration data WITHOUT connecting (no attempt used).
    GRID_MAP=slam uv run source/prep_final.py --challenge 8869523a7415
Afterwards the real run starts in seconds (same cache)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cli
from grid_agent_final5_ATTEMPT3 import GridAgent

if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None)
    args = parser.parse_args()
    data = cli.exploration_data(args, args.data)
    GridAgent(data)
    print("PREPROCESSING DONE - caches ready. Now run grid_agent_final5_ATTEMPT3.py with the same --challenge.")
