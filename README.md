# Visual Navigation in an Unseen Maze — Robot Perception (NYU, Fall 2026)

A robot sits in a maze it has never driven. It gets a 320×240 camera frame each step, four photos taken at the goal, and recorded exploration drives. It must drive to the goal pose and check in, scored on distance, heading and path efficiency (SPL).

This repo holds my grid-based agent for the **NYU ROB-GY 6203 Robot Perception** Visual Navigation Challenge (Prof. Chen Feng, AI4CE Lab). It was built as Team 10 with Shengxiang Jia. The course starter kit is [ai4ce/vis_nav_player](https://github.com/ai4ce/vis_nav_player).

## Results

| Challenge | Agent | Score | Steps | Distance | Heading | SPL |
|---|---|---|---|---|---|---|
| Mid-term (31×31 maze) | `grid_agent_slam_spl.py` | **9/10** | – | – | – | – |
| Final (41×41 maze), run `b435b7125aa1` | `grid_agent_final5_ATTEMPT3.py` | 6/10 | 3,208 | 0.05 m | 2° | 0.29 |

![Final map and planned route](figures/fig1_final_map_route.png)
![Final attempt 3: driven path](figures/fig2_attempt3_path.png)

## Method

**Mapping (offline, from the exploration drives)**
1. **Depth from one camera:** segment the floor by colour. The row where it ends in each column, together with the known camera height, gives the wall distance: a virtual laser scan.
2. **Heading and odometry:** wall directions give heading mod 90° (Manhattan world). Actions plus scan matching give each step.
3. **Loop closures and pose graph:** VLAD retrieves revisited places, SIFT + RANSAC verifies them, and GTSAM optimizes the trajectory with a robust Cauchy kernel.
4. **Grid SLAM refinement:** all frames are replayed through a particle filter against the wall map, and walls and openings vote on the 0.2 m grid.

**Navigation (live)**
1. **Find the goal:** match the 4 goal photos to exploration images (VLAD + RANSAC). The goal is ranked by how many goal photos agree.
2. **Localize:** Monte Carlo localization with 500 particles. The motion model learns this run's curve online, and each depth scan is scored on a likelihood field of the map. Far jumps (> 2 m) and far photo re-seeds are rejected, and the room is corrected when the camera sees a wall ahead.
3. **Plan:** Dijkstra over (room, heading) with costs in ticks. The agent re-plans when it sees an unexpected wall.
4. **Dock and check in:** the depth scans of the goal photos are overlaid on the live scan for the cm offset. A SIFT match test (≥ 20 matches) tells the real goal from a look-alike spot.

## What went wrong in the final, and what I'd change

- **Map misregistration:** only 92% of mapped poses fell inside the maze bounds (vs 99% on practice mazes). One region was misaligned, and the robot made detours there, which cost SPL.
- **Room-level localization:** in attempt 1, a false photo re-seed jumped the pose about 9 m and cost about 5,000 steps.
- **The lesson.** The teams that scored 10/10 used the maze's structure directly. Walls sit on a fixed lattice, so each frame's floor–wall line can snap the pose to millimetres inside a cell. They built the map only from exploration pieces that provably fit that lattice. Our agent already computed the same floor–wall scan; next time I would use it for lattice snapping instead of room-level particle filtering.

## Code map

| File | Role |
|---|---|
| `source/grid_agent_final5_ATTEMPT3.py` | Final-challenge agent (exact code of run `b435b7125aa1`) |
| `source/grid_agent_slam_spl.py` | Mid-term agent (9/10) |
| `source/scan.py`, `source/floorvo.py` | Floor/wall boundary → virtual laser scan; floor visual odometry |
| `source/vlad.py`, `source/my_agent.py` | VLAD retrieval, SIFT + RANSAC matching, topological graph |
| `source/gridmap.py`, `source/gridslam.py` | Pose graph (GTSAM), occupancy grid, grid-SLAM refinement |
| `source/pf.py`, `source/plan.py` | Monte Carlo localization; Dijkstra planner |
| `source/cli.py` | Command-line options and server connection (from the course starter kit) |
| `source/prep_final.py`, `source/goal_preview.py` | Build the map caches offline; preview the goal estimate |
| `source/render_map.py`, `source/render_run.py`, `source/map_quality.py` | Figures and map diagnostics |

## Running it

Requires [uv](https://docs.astral.sh/uv/) and a course API key in a `.env` file (`VIS_NAV_API_KEY=...`, never committed). GTSAM is also needed: `uv pip install gtsam`.

```bash
uv sync
# build the map caches offline (exploration data downloads to data/, caches to cache/)
uv run source/prep_final.py --challenge <challenge-id>
# final agent
AIM_DEG=6 GOAL_RANK=views GRID_MAP=slam GOAL_SPIN=0 uv run source/grid_agent_final5_ATTEMPT3.py --challenge <challenge-id>
# mid-term agent
GOAL_SPIN=0 GRID_MAP=slam uv run source/grid_agent_slam_spl.py --challenge <challenge-id>
```

Exploration data and map caches are not in this repo (hundreds of MB). They are downloaded or rebuilt at run time.
