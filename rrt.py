import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import random

ROBOT_WIDTH = 0.8
ROBOT_LENGTH = 1.2
X_LIMITS = (0, 20)
Y_LIMITS = (0, 20)
STEP_SIZE = 0.5
MAX_ITERS = 5000
GOAL_THRESHOLD = 0.8

def env_scattered():
    start = (2, 2, 0)
    goal = (18, 18, np.pi / 4)
    obstacles = [
        (5, 5, 2, 2),
        (8, 12, 3, 2),
        (12, 6, 2, 3),
        (15, 15, 2, 2),
        (10, 2, 1.5, 1.5),
        (3, 15, 2, 1)
    ]
    return start, goal, obstacles

def env_narrow():
    start = (2, 10, 0)
    goal = (18, 10, 0)
    obstacles = [
        (8, 0, 1, 8),
        (8, 12, 1, 8),
        (5, 5, 1, 10),
        (14, 5, 1, 10)
    ]
    return start, goal, obstacles

ENV = 2
if ENV == 2:
    start, goal, obstacles = env_narrow()
else:
    start, goal, obstacles = env_scattered()

def get_robot_corners(x, y, theta):
    dx = ROBOT_LENGTH / 2
    dy = ROBOT_WIDTH / 2
    corners = [[-dx, -dy], [dx, -dy], [dx, dy], [-dx, dy]]
    c = np.cos(theta)
    s = np.sin(theta)
    rotated = []
    for cx, cy in corners:
        rx = c * cx - s * cy + x
        ry = s * cx + c * cy + y
        rotated.append([rx, ry])
    return np.array(rotated)

def point_in_rect(px, py, rect):
    x, y, w, h = rect
    return x <= px <= x + w and y <= py <= y + h

def collision_check(x, y, theta):
    if x < X_LIMITS[0] or x > X_LIMITS[1]:
        return True
    if y < Y_LIMITS[0] or y > Y_LIMITS[1]:
        return True
    corners = get_robot_corners(x, y, theta)
    for corner in corners:
        for obs in obstacles:
            if point_in_rect(corner[0], corner[1], obs):
                return True
    return False

def distance(p1, p2):
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    dtheta = abs(p1[2] - p2[2])
    if dtheta > np.pi:
        dtheta = 2 * np.pi - dtheta
    return np.sqrt(dx**2 + dy**2 + 0.25 * dtheta**2)

def sample_random():
    if random.random() < 0.15:
        return goal
    for _ in range(50):
        x = random.uniform(X_LIMITS[0], X_LIMITS[1])
        y = random.uniform(Y_LIMITS[0], Y_LIMITS[1])
        theta = random.uniform(-np.pi, np.pi)
        if not collision_check(x, y, theta):
            return (x, y, theta)
    return goal

def find_nearest(nodes, target):
    best_idx = 0
    best_dist = distance(nodes[0], target)
    for i in range(1, len(nodes)):
        d = distance(nodes[i], target)
        if d < best_dist:
            best_dist = d
            best_idx = i
    return best_idx

def extend_tree(q_near, q_target):
    x0, y0, th0 = q_near
    x1, y1, th1 = q_target
    d = np.hypot(x1 - x0, y1 - y0)
    if d < 0.01:
        return None
    if d > STEP_SIZE:
        x1 = x0 + STEP_SIZE * (x1 - x0) / d
        y1 = y0 + STEP_SIZE * (y1 - y0) / d
    dth = th1 - th0
    if dth > np.pi:
        dth -= 2 * np.pi
    elif dth < -np.pi:
        dth += 2 * np.pi
    th1 = th0 + dth * min(1.0, STEP_SIZE / d)
    for i in range(11):
        t = i / 10
        x = x0 + t * (x1 - x0)
        y = y0 + t * (y1 - y0)
        th = th0 + t * (th1 - th0)
        if collision_check(x, y, th):
            return None
    return (x1, y1, th1)

print("Running RRT...")
nodes = [start]
parent = {0: None}

for i in range(MAX_ITERS):
    q_rand = sample_random()
    nearest_idx = find_nearest(nodes, q_rand)
    q_new = extend_tree(nodes[nearest_idx], q_rand)
    if q_new is not None:
        nodes.append(q_new)
        parent[len(nodes) - 1] = nearest_idx
        if distance(q_new, goal) < GOAL_THRESHOLD:
            print("Goal reached!")
            parent["goal"] = len(nodes) - 1
            break

path = []
if "goal" in parent:
    curr = parent["goal"]
    while curr is not None:
        path.append(nodes[curr])
        curr = parent[curr]
    path.reverse()
    print("Path found with", len(path), "points")
else:
    print("No path found")
    path = [start]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

ax1.set_xlim(X_LIMITS)
ax1.set_ylim(Y_LIMITS)
ax1.set_aspect('equal')
ax1.set_title("RRT Tree")

for obs in obstacles:
    rect = patches.Rectangle((obs[0], obs[1]), obs[2], obs[3], color='gray')
    ax1.add_patch(rect)

for i in range(len(nodes)):
    if parent.get(i) is not None:
        p1 = nodes[i]
        p2 = nodes[parent[i]]
        ax1.plot([p1[0], p2[0]], [p1[1], p2[1]], 'c-', lw=0.4, alpha=0.4)

if len(path) > 1:
    px = [p[0] for p in path]
    py = [p[1] for p in path]
    ax1.plot(px, py, 'r-', lw=2)

start_corners = get_robot_corners(*start)
goal_corners = get_robot_corners(*goal)
ax1.add_patch(patches.Polygon(start_corners, ec='green', fc='lightgreen'))
ax1.add_patch(patches.Polygon(goal_corners, ec='blue', fc='lightblue'))

for i in range(0, len(path), max(1, len(path)//15)):
    corners = get_robot_corners(path[i][0], path[i][1], path[i][2])
    ax1.add_patch(patches.Polygon(corners, ec='orange', fc='none', lw=1))

ax2.set_xlim(X_LIMITS)
ax2.set_ylim(Y_LIMITS)
ax2.set_aspect('equal')
ax2.set_title("Path Animation")

for obs in obstacles:
    rect = patches.Rectangle((obs[0], obs[1]), obs[2], obs[3], color='gray')
    ax2.add_patch(rect)

if len(path) > 1:
    px = [p[0] for p in path]
    py = [p[1] for p in path]
    ax2.plot(px, py, 'r--', lw=1)

robot_poly = patches.Polygon([[0, 0]], ec='darkgreen', fc='green')
ax2.add_patch(robot_poly)

def update(frame):
    if len(path) <= 1:
        return robot_poly,
    idx = min(int(frame * len(path) / 100), len(path) - 1)
    if idx < len(path) - 1:
        dx = path[idx + 1][0] - path[idx][0]
        dy = path[idx + 1][1] - path[idx][1]
        theta = np.arctan2(dy, dx)
    else:
        dx = path[idx][0] - path[idx - 1][0]
        dy = path[idx][1] - path[idx - 1][1]
        theta = np.arctan2(dy, dx)
    corners = get_robot_corners(path[idx][0], path[idx][1], theta)
    robot_poly.set_xy(corners)
    return robot_poly,

anim = FuncAnimation(fig, update, frames=101, interval=50, repeat=True)
plt.tight_layout()
plt.show()
