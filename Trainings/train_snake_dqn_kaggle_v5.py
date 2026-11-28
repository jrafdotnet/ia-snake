import json
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ==========================================
# CONFIGURACIÓN E HIPERPARÁMETROS DOUBLE DQN
# ==========================================
TILE_COUNT = 16
MAX_BOARD_CELLS = TILE_COUNT * TILE_COUNT
INPUT_SIZE = 19  # 16 originales + 3 señales de acceso a la cola (F, R, L)
TOTAL_EPISODES = 25000
BATCH_SIZE = 128
MEMORY_SIZE = 100000
GAMMA = 0.99
LR = 0.0005
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.99975
TARGET_UPDATE = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Entrenando en dispositivo: {device}")

# ==========================================
# ARQUITECTURA DE RED NEURONAL (MLP)
# ==========================================
class SnakeDQN(nn.Module):
    def __init__(self, input_size=INPUT_SIZE, hidden1=128, hidden2=128, hidden3=64, output_size=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, hidden3),
            nn.ReLU(),
            nn.Linear(hidden3, output_size)
        )

    def forward(self, x):
        return self.net(x)

# ==========================================
# ENTORNO Y SENSORES CONTINUOS (19 ENTRADAS)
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

def analyze_flood_and_tail(sx, sy, snake, food):
    """
    Evalúa desde una celda candidata (sx, sy) alrededor de la cabeza:
    1. Proporción de espacio libre alcanzable (flood-fill).
    2. Si existe un camino libre hacia la cola (que siempre avanza salvo al comer).
    Simula exactamente el estado del cuerpo tras dar ese paso.
    """
    if sx < 0 or sx >= TILE_COUNT or sy < 0 or sy >= TILE_COUNT:
        return 0.0, 0.0

    # Cuerpo ocupando celdas tras mover la cabeza a (sx, sy)
    # Si come, la cola no se mueve; si no come, la punta de la cola se libera.
    will_eat = (sx, sy) == food
    body_blocks = set(snake if will_eat else snake[:-1])

    if (sx, sy) in body_blocks:
        return 0.0, 0.0

    tail = snake[-1]
    visited = {(sx, sy)}
    queue = deque([(sx, sy)])
    count = 0
    can_reach_tail = 1.0 if (sx, sy) == tail else 0.0

    while queue:
        cx, cy = queue.popleft()
        count += 1
        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if 0 <= nx < TILE_COUNT and 0 <= ny < TILE_COUNT:
                if (nx, ny) == tail:
                    can_reach_tail = 1.0
                if (nx, ny) not in body_blocks and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append((nx, ny))

    return count / float(MAX_BOARD_CELLS), can_reach_tail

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

    sp_f, tail_f = analyze_flood_and_tail(hx + dx_f, hy + dy_f, snake, food)
    sp_r, tail_r = analyze_flood_and_tail(hx + dx_r, hy + dy_r, snake, food)
    sp_l, tail_l = analyze_flood_and_tail(hx + dx_l, hy + dy_l, snake, food)

    fx, fy = food[0] - hx, food[1] - hy
    food_f = max(0.0, (fx * dx_f + fy * dy_f) / float(TILE_COUNT))
    food_r = max(0.0, (fx * dx_r + fy * dy_r) / float(TILE_COUNT))
    food_l = max(0.0, (fx * dx_l + fy * dy_l) / float(TILE_COUNT))
    food_b = max(0.0, (fx * dx_b + fy * dy_b) / float(TILE_COUNT))

    norm_len = len(snake) / float(MAX_BOARD_CELLS)
    danger_immediate = 1.0 if sp_f == 0.0 else 0.0

    return np.array([
        d_f, d_fr, d_r, d_br, d_bl, d_l, d_fl,
        sp_f, sp_r, sp_l,
        tail_f, tail_r, tail_l,
        food_f, food_r, food_l, food_b,
        norm_len, danger_immediate
    ], dtype=np.float32)

def generate_food(snake_set):
    if len(snake_set) >= MAX_BOARD_CELLS:
        return None
    while True:
        f = (random.randint(0, TILE_COUNT - 1), random.randint(0, TILE_COUNT - 1))
        if f not in snake_set:
            return f

def export_model_json(model, filepath, extra_fields=None):
    layers_data = []
    for layer in model.net:
        if isinstance(layer, nn.Linear):
            layers_data.append({
                "weights": layer.weight.detach().cpu().numpy().tolist(),
                "biases": layer.bias.detach().cpu().numpy().tolist()
            })
    payload = {
        "architecture": "MLP",
        "inputSize": INPUT_SIZE,
        "layers": layers_data
    }
    if extra_fields:
        payload.update(extra_fields)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f)

def validate_model_json(filepath, expected_input=INPUT_SIZE, expected_output=3):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data.get("architecture") == "MLP", "Campo 'architecture' debe ser 'MLP'"
    assert data.get("inputSize") == expected_input, f"'inputSize' debe ser {expected_input}"
    layers = data.get("layers", [])
    assert len(layers) >= 1, "Debe existir al menos una capa en 'layers'"

    prev_dim = expected_input
    for idx, layer in enumerate(layers):
        weights = layer.get("weights")
        biases = layer.get("biases")
        assert isinstance(weights, list) and isinstance(biases, list), f"Capa {idx} mal formada"
        out_dim = len(biases)
        assert out_dim > 0 and len(weights) == out_dim, f"Dimensiones inconsistentes en capa {idx}"
        for row in weights:
            assert len(row) == prev_dim, f"Fila de pesos en capa {idx} con longitud {len(row)} != {prev_dim}"
        prev_dim = out_dim

    assert prev_dim == expected_output, f"Dimensión final {prev_dim} != {expected_output}"
    print(f"[OK] Validado {filepath} -> {len(layers)} capas ({expected_input} -> ... -> {expected_output})")

# ==========================================
# ENTRENAMIENTO DOUBLE DQN CON EXPERIENCE REPLAY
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

print("Iniciando entrenamiento Double DQN (v5 - Anti-Encierro y Acceso a Cola)...")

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
        # Guardar espacio libre disponible antes del movimiento
        prev_free_ratio = max(state[7], state[8], state[9])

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
        step_limit = 150 * (score // 10 + 1)

        if hx < 0 or hx >= TILE_COUNT or hy < 0 or hy >= TILE_COUNT or head in body_set or frame_iter > step_limit:
            reward = -25.0
            done = True
            next_state = np.zeros(INPUT_SIZE, dtype=np.float32)
        elif head == food:
            snake.insert(0, head)
            score += 10
            frame_iter = 0
            food = generate_food(set(snake))
            if food is None:
                reward = 100.0
                done = True
                next_state = np.zeros(INPUT_SIZE, dtype=np.float32)
            else:
                next_state = get_state_vector(snake, food, dir_idx)
                best_next_tail = max(next_state[10], next_state[11], next_state[12])
                best_next_sp = max(next_state[7], next_state[8], next_state[9])
                # Recompensa alta por comer, pero reducida si al comer queda encerrada sin ver su cola
                reward = 20.0
                if best_next_tail == 0.0 and (best_next_sp * MAX_BOARD_CELLS) < len(snake):
                    reward -= 12.0
        else:
            snake.insert(0, head)
            snake.pop()
            next_state = get_state_vector(snake, food, dir_idx)

            new_dist = abs(hx - food[0]) + abs(hy - food[1])
            reward = 0.08 if new_dist < old_dist else -0.10

            # Evaluar espacio libre y acceso a la cola tras moverse
            best_next_sp = max(next_state[7], next_state[8], next_state[9])
            best_next_tail = max(next_state[10], next_state[11], next_state[12])
            free_cells_after = best_next_sp * MAX_BOARD_CELLS

            # 1. Penalización por caída brusca de espacio libre al tomar un callejón
            space_drop = prev_free_ratio - best_next_sp
            if space_drop > 0.15:
                reward -= 3.5 * space_drop

            # 2. Penalización fuerte si queda aislada sin camino a la cola y sin espacio suficiente
            if best_next_tail == 0.0 and free_cells_after < len(snake) * 1.2:
                reward -= 6.0 * (1.0 - best_next_sp)
            elif best_next_tail == 1.0:
                reward += 0.03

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
                best_next_actions = policy_net(next_states_t).argmax(1).unsqueeze(1)
                next_q = target_net(next_states_t).gather(1, best_next_actions)
                target_q = rewards_t + (GAMMA * next_q * (1.0 - dones_t))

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
            export_model_json(policy_net, "dqn_weights_best.json", {"avgScore": best_avg, "episode": episode})
            validate_model_json("dqn_weights_best.json")

export_model_json(policy_net, "dqn_weights_final.json", {"episodes": TOTAL_EPISODES, "bestAvg": best_avg})
validate_model_json("dqn_weights_final.json")
print("Entrenamiento finalizado. Archivos dqn_weights_best.json y dqn_weights_final.json listos.")
