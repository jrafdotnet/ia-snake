import json
import random

# Detecta si está en Google Colab para la descarga automática
try:
    from google.colab import files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# ==========================================
# CONFIGURACIÓN Y HIPERPARÁMETROS EQUILIBRADOS
# ==========================================
TOTAL_EPISODES = 80000
TILE_COUNT = 16  # Matriz de 16x16
LOG_EVERY = 2000

alpha = 0.1             # Tasa de aprendizaje
gamma = 0.95            # Factor de descuento
epsilon = 1.0           # Exploración inicial
epsilon_decay = 0.00005 # Decaimiento constante
min_epsilon = 0.01

q_table = {}

# ==========================================
# ENTORNO Y RAY-CASTING
# ==========================================
def is_collision(head, snake):
    if head['x'] < 0 or head['x'] >= TILE_COUNT or head['y'] < 0 or head['y'] >= TILE_COUNT:
        return True
    for part in snake[:-1]:
        if part['x'] == head['x'] and part['y'] == head['y']:
            return True
    return False

def get_raycast_data(head, dir_x, dir_y, snake):
    curr = {'x': head['x'] + dir_x, 'y': head['y'] + dir_y}
    dist = 0
    hit_body = 0

    while 0 <= curr['x'] < TILE_COUNT and 0 <= curr['y'] < TILE_COUNT:
        dist += 1
        for part in snake[:-1]:
            if part['x'] == curr['x'] and part['y'] == curr['y']:
                hit_body = 1
                break
        if hit_body:
            break
        curr['x'] += dir_x
        curr['y'] += dir_y

    dist_category = 2
    if dist <= 1:
        dist_category = 0
    elif dist <= 3:
        dist_category = 1

    return dist_category, hit_body

def count_free_space(start_pt, snake):
    if is_collision(start_pt, snake):
        return 0
    visited = set()
    queue = [start_pt]
    visited.add((start_pt['x'], start_pt['y']))
    count = 0
    max_check = len(snake) + 5

    while queue and count < max_check:
        current = queue.pop(0)
        count += 1

        neighbors = [
            {'x': current['x'] + 1, 'y': current['y']},
            {'x': current['x'] - 1, 'y': current['y']},
            {'x': current['x'], 'y': current['y'] + 1},
            {'x': current['x'], 'y': current['y'] - 1}
        ]

        for n in neighbors:
            key = (n['x'], n['y'])
            if not is_collision(n, snake) and key not in visited:
                visited.add(key)
                queue.append(n)

    return count

def get_state(snake, food, dx, dy):
    head = snake[0]

    dir_f = {'x': dx, 'y': dy}
    dir_r = {'x': -dy, 'y': dx}
    dir_l = {'x': dy, 'y': -dx}

    pt_f = {'x': head['x'] + dir_f['x'], 'y': head['y'] + dir_f['y']}
    pt_r = {'x': head['x'] + dir_r['x'], 'y': head['y'] + dir_r['y']}
    pt_l = {'x': head['x'] + dir_l['x'], 'y': head['y'] + dir_l['y']}

    ray_f_dist, ray_f_body = get_raycast_data(head, dir_f['x'], dir_f['y'], snake)
    ray_r_dist, ray_r_body = get_raycast_data(head, dir_r['x'], dir_r['y'], snake)
    ray_l_dist, ray_l_body = get_raycast_data(head, dir_l['x'], dir_l['y'], snake)

    space_f = 1 if count_free_space(pt_f, snake) < len(snake) else 0
    space_r = 1 if count_free_space(pt_r, snake) < len(snake) else 0
    space_l = 1 if count_free_space(pt_l, snake) < len(snake) else 0

    # Posición RELATIVA de la comida (Producto Punto)
    food_dir_x = food['x'] - head['x']
    food_dir_y = food['y'] - head['y']

    food_f = 1 if (food_dir_x * dir_f['x'] + food_dir_y * dir_f['y']) > 0 else 0
    food_r = 1 if (food_dir_x * dir_r['x'] + food_dir_y * dir_r['y']) > 0 else 0
    food_l = 1 if (food_dir_x * dir_l['x'] + food_dir_y * dir_l['y']) > 0 else 0
    food_b = 1 if (food_dir_x * (-dir_f['x']) + food_dir_y * (-dir_f['y'])) > 0 else 0

    return f"{ray_f_dist}{ray_r_dist}{ray_l_dist}_{ray_f_body}{ray_r_body}{ray_l_body}_{space_f}{space_r}{space_l}_{food_f}{food_r}{food_l}{food_b}"

def get_q_values(state):
    if state not in q_table:
        q_table[state] = [0.0, 0.0, 0.0]
    return q_table[state]

def choose_action(state, current_epsilon):
    if random.random() < current_epsilon:
        return random.randint(0, 2)
    q_vals = get_q_values(state)
    max_val = max(q_vals)
    return q_vals.index(max_val)

def generate_food(snake):
    while True:
        food = {
            'x': random.randint(0, TILE_COUNT - 1),
            'y': random.randint(0, TILE_COUNT - 1)
        }
        if not any(part['x'] == food['x'] and part['y'] == food['y'] for part in snake):
            return food

# ==========================================
# BUCLE DE ENTRENAMIENTO
# ==========================================
print("Iniciando entrenamiento...")

scores_history = []

for episode in range(1, TOTAL_EPISODES + 1):
    snake = [
        {'x': 8, 'y': 8},
        {'x': 7, 'y': 8},
        {'x': 6, 'y': 8},
        {'x': 5, 'y': 8}
    ]
    dx, dy = 1, 0
    score = 0
    frame_iteration = 0
    food = generate_food(snake)
    game_over = False

    while not game_over:
        frame_iteration += 1
        state = get_state(snake, food, dx, dy)
        action = choose_action(state, epsilon)

        directions = [{'x': 1, 'y': 0}, {'x': 0, 'y': 1}, {'x': -1, 'y': 0}, {'x': 0, 'y': -1}]
        curr_idx = next(i for i, d in enumerate(directions) if d['x'] == dx and d['y'] == dy)
        if action == 1:
            curr_idx = (curr_idx + 1) % 4
        elif action == 2:
            curr_idx = (curr_idx + 3) % 4
        dx, dy = directions[curr_idx]['x'], directions[curr_idx]['y']

        head = {'x': snake[0]['x'] + dx, 'y': snake[0]['y'] + dy}

        # 1. MUERTE POR COLISIÓN O BUCLE INÚTIL
        if frame_iteration > 100 * (score // 10 + 1) or is_collision(head, snake):
            reward = -50.0
            game_over = True

        # 2. COMER COMIDA
        elif head['x'] == food['x'] and head['y'] == food['y']:
            snake.insert(0, head)
            score += 10
            reward = 50.0
            frame_iteration = 0
            food = generate_food(snake)

        # 3. MOVIMIENTO NORMAL (Penalización ligera de paso para evitar bucles)
        else:
            snake.insert(0, head)
            snake.pop()
            reward = -0.1

        # Ecuación de Bellman
        next_state = get_state(snake, food, dx, dy)
        old_q = get_q_values(state)[action]
        max_next_q = max(get_q_values(next_state))
        q_table[state][action] = old_q + alpha * (reward + gamma * max_next_q - old_q)

    if epsilon > min_epsilon:
        epsilon = max(min_epsilon, epsilon - epsilon_decay)

    scores_history.append(score)

    if episode % LOG_EVERY == 0:
        recent_avg = sum(scores_history[-500:]) / min(len(scores_history), 500)
        print(f"Episodio: {episode}/{TOTAL_EPISODES} | Promedio (últimos 500): {recent_avg:.1f} | Epsilon: {epsilon:.3f} | Estados: {len(q_table)}")

print("\n¡Entrenamiento completado!")

# Exportación del archivo JSON
export_data = {
    "qTable": q_table,
    "games": TOTAL_EPISODES,
    "epsilon": epsilon,
    "alpha": alpha
}

file_name = "qtable_colab.json"
with open(file_name, "w", encoding="utf-8") as f:
    json.dump(export_data, f)

if IN_COLAB:
    files.download(file_name)