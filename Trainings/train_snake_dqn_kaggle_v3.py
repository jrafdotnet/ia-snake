import json
import math
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ==========================================
# CONFIGURACIÓN E HIPERPARÁMETROS DQN
# ==========================================
TILE_COUNT = 16
TOTAL_EPISODES = 12000
BATCH_SIZE = 128
MEMORY_SIZE = 50000
GAMMA = 0.95
LR = 0.001
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.9994
TARGET_UPDATE = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Entrenando en dispositivo: {device}")

# ==========================================
# ARQUITECTURA DE RED NEURONAL (MLP)
# ==========================================
class SnakeDQN(nn.Module):
    def __init__(self, input_size=16, hidden1=64, hidden2=32, output_size=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, output_size)
        )

    def forward(self, x):
        return self.net(x)

# ==========================================
# ENTORNO Y SENSORES CONTINUOS (16 ENTRADAS)
# ==========================================
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # Este, Sur, Oeste, Norte

def get_raycast_continuous(hx, hy, dx, dy, body_set):
    cx, cy = hx + dx, hy + dy
    dist = 0
    while 0 <= cx < TILE_COUNT and 0 <= cy < TILE_COUNT:
        dist += 1
        if (cx, cy) in body_set:
            return 1.0 / dist, 1.0
        cx += dx
        cy += dy
    return 1.0 / max(1, dist), 0.0

def count_free_space_ratio(sx, sy, body_set, max_check=64):
    if sx < 0 or sx >= TILE_COUNT or sy < 0 or sy >= TILE_COUNT or (sx, sy) in body_set:
        return 0.0
    visited = {(sx, sy)}
    queue = deque([(sx, sy)])
    count = 0
    while queue and count < max_check:
        cx, cy = queue.popleft()
        count += 1
        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if 0 <= nx < TILE_COUNT and 0 <= ny < TILE_COUNT:
                if (nx, ny) not in body_set and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append((nx, ny))
    return count / float(max_check)

def get_state_vector(snake, food, dir_idx):
    hx, hy = snake[0]
    body_set = set(snake[:-1])

    dx_f, dy_f = DIRS[dir_idx]
    dx_r, dy_r = DIRS[(dir_idx + 1) % 4]
    dx_b, dy_b = DIRS[(dir_idx + 2) % 4]
    dx_l, dy_l = DIRS[(dir_idx + 3) % 4]

    dx_fr, dy_fr = dx_f + dx_r, dy_f + dy_r
    dx_fl, dy_fl = dx_f + dx_l, dy_f + dy_l
    dx_br, dy_br = dx_b + dx_r, dy_b + dy_r
    dx_bl, dy_bl = dx_b + dx_l, dy_b + dy_l

    d_f, _  = get_raycast_continuous(hx, hy, dx_f, dy_f, body_set)
    d_fr, _ = get_raycast_continuous(hx, hy, dx_fr, dy_fr, body_set)
    d_r, _  = get_raycast_continuous(hx, hy, dx_r, dy_r, body_set)
    d_br, _ = get_raycast_continuous(hx, hy, dx_br, dy_br, body_set)
    d_bl, _ = get_raycast_continuous(hx, hy, dx_bl, dy_bl, body_set)
    d_l, _  = get_raycast_continuous(hx, hy, dx_l, dy_l, body_set)
    d_fl, _ = get_raycast_continuous(hx, hy, dx_fl, dy_fl, body_set)

    sp_f = count_free_space_ratio(hx + dx_f, hy + dy_f, body_set)
    sp_r = count_free_space_ratio(hx + dx_r, hy + dy_r, body_set)
    sp_l = count_free_space_ratio(hx + dx_l, hy + dy_l, body_set)

    fx, fy = food[0] - hx, food[1] - hy
    food_f = max(0.0, (fx * dx_f + fy * dy_f) / float(TILE_COUNT))
    food_r = max(0.0, (fx * dx_r + fy * dy_r) / float(TILE_COUNT))
    food_l = max(0.0, (fx * dx_l + fy * dy_l) / float(TILE_COUNT))
    food_b = max(0.0, (fx * dx_b + fy * dy_b) / float(TILE_COUNT))

    norm_len = len(snake) / float(TILE_COUNT * TILE_COUNT)
    danger_immediate = 1.0 if d_f == 1.0 else 0.0

    return np.array([
        d_f, d_fr, d_r, d_br, d_bl, d_l, d_fl,
        sp_f, sp_r, sp_l,
        food_f, food_r, food_l, food_b,
        norm_len, danger_immediate
    ], dtype=np.float32)

def generate_food(snake_set):
    while True:
        f = (random.randint(0, TILE_COUNT - 1), random.randint(0, TILE_COUNT - 1))
        if f not in snake_set:
            return f
# ==========================================
# ENTRENAMIENTO DQN CON EXPERIENCE REPLAY
# ==========================================
policy_net = SnakeDQN().to(device)
target_net = SnakeDQN().to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR)
criterion = nn.SmoothL1Loss()
memory = deque(maxlen=MEMORY_SIZE)

epsilon = EPSILON_START
scores = []
best_avg = 0.0

print("Iniciando entrenamiento DQN...")

for episode in range(1, TOTAL_EPISODES + 1):
    snake = [(8, 8), (7, 8), (6, 8), (5, 8)]
    dir_idx = 0
    score = 0
    frame_iter = 0
    food = generate_food(set(snake))
    state = get_state_vector(snake, food, dir_idx)
    done = False

    while not done:
        frame_iter += 1
        if random.random() < epsilon:
            action = random.randint(0, 2)
        else:
            with torch.no_grad():
                state_t = torch.from_numpy(state).unsqueeze(0).to(device)
                action = int(policy_net(state_t).argmax().item())

        if action == 1:
            dir_idx = (dir_idx + 1) % 4
        elif action == 2:
            dir_idx = (dir_idx + 3) % 4

        dx, dy = DIRS[dir_idx]
        hx, hy = snake[0][0] + dx, snake[0][1] + dy
        head = (hx, hy)

        old_dist = abs(snake[0][0] - food[0]) + abs(snake[0][1] - food[1])
        body_set = set(snake[:-1])

        if hx < 0 or hx >= TILE_COUNT or hy < 0 or hy >= TILE_COUNT or head in body_set or frame_iter > 80 * (score // 10 + 1):
            reward = -20.0
            done = True
            next_state = np.zeros(16, dtype=np.float32)
        elif head == food:
            snake.insert(0, head)
            score += 10
            reward = 25.0
            frame_iter = 0
            food = generate_food(set(snake))
            next_state = get_state_vector(snake, food, dir_idx)
        else:
            snake.insert(0, head)
            snake.pop()
            new_dist = abs(hx - food[0]) + abs(hy - food[1])
            reward = 0.15 if new_dist < old_dist else -0.25
            next_state = get_state_vector(snake, food, dir_idx)

        memory.append((state, action, reward, next_state, float(done)))
        state = next_state

        if len(memory) >= BATCH_SIZE:
            batch = random.sample(memory, BATCH_SIZE)
            states_b, actions_b, rewards_b, next_states_b, dones_b = zip(*batch)

            states_t = torch.from_numpy(np.array(states_b)).to(device)
            actions_t = torch.tensor(actions_b, dtype=torch.int64, device=device).unsqueeze(1)
            rewards_t = torch.tensor(rewards_b, dtype=torch.float32, device=device).unsqueeze(1)
            next_states_t = torch.from_numpy(np.array(next_states_b)).to(device)
            dones_t = torch.tensor(dones_b, dtype=torch.float32, device=device).unsqueeze(1)

            current_q = policy_net(states_t).gather(1, actions_t)
            with torch.no_grad():
                max_next_q = target_net(next_states_t).max(1)[0].unsqueeze(1)
                target_q = rewards_t + (GAMMA * max_next_q * (1.0 - dones_t))

            loss = criterion(current_q, target_q)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
    scores.append(score)

    if episode % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())

    if episode % 500 == 0:
        avg_score = sum(scores[-500:]) / 500.0
        print(f"Episodio {episode}/{TOTAL_EPISODES} | Promedio (500): {avg_score:.1f} | Max: {max(scores[-500:])} | Epsilon: {epsilon:.3f}")
        if avg_score > best_avg:
            best_avg = avg_score
            layers_data = []
            for layer in policy_net.net:
                if isinstance(layer, nn.Linear):
                    layers_data.append({
                        "weights": layer.weight.detach().cpu().numpy().tolist(),
                        "biases": layer.bias.detach().cpu().numpy().tolist()
                    })
            with open("dqn_weights_best.json", "w", encoding="utf-8") as f:
                json.dump({"architecture": "MLP", "inputSize": 16, "layers": layers_data, "avgScore": avg_score}, f)

layers_final = []
for layer in policy_net.net:
    if isinstance(layer, nn.Linear):
        layers_final.append({
            "weights": layer.weight.detach().cpu().numpy().tolist(),
            "biases": layer.bias.detach().cpu().numpy().tolist()
        })

with open("dqn_weights_final.json", "w", encoding="utf-8") as f:
    json.dump({"architecture": "MLP", "inputSize": 16, "layers": layers_final, "episodes": TOTAL_EPISODES}, f)

print("Entrenamiento finalizado. Archivos dqn_weights_best.json y dqn_weights_final.json guardados.")
