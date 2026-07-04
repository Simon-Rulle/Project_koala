import numpy as np
import jax.numpy as jnp
import jax.random as jr
from pymdp.agent import Agent

# ==========================================
# 1. SETUP DIMENSIONS & MATRICES
# ==========================================
GRID_SIZE = 3
N_LOCS = GRID_SIZE * GRID_SIZE
N_FIRE_STATES = N_LOCS + 1  # 0-8: fire is at loc | 9: extinguished
N_STATES = N_LOCS * N_FIRE_STATES
N_ACTIONS = 5  # 0:Up, 1:Down, 2:Left, 3:Right, 4:Spray

def get_state_idx(drone_loc, fire_loc): 
    return drone_loc * N_FIRE_STATES + fire_loc

# Build complex logic in NumPy first
A0 = np.zeros((N_LOCS, N_STATES))
A1 = np.zeros((4, N_STATES)) 
B0 = np.zeros((N_STATES, N_STATES, N_ACTIONS))

for d in range(N_LOCS):
    for f in range(N_FIRE_STATES):
        s = get_state_idx(d, f)
        
        # --- A-Matrix (Sensors) ---
        A0[d, s] = 1.0  # Modality 0: Perfect GPS
        
        # Modality 1: Camera
        if f == 9: A1[0, s] = 1.0        # Extinguished
        elif d == f: A1[1, s] = 1.0      # Fire Here
        else:
            dr, dc = d // GRID_SIZE, d % GRID_SIZE
            fr, fc = f // GRID_SIZE, f % GRID_SIZE
            if max(abs(dr-fr), abs(dc-fc)) <= 1: 
                A1[2, s] = 1.0           # Smoke (adjacent)
            else: 
                A1[3, s] = 1.0           # Clear (too far)
                
        # --- B-Matrix (Physics) ---
        for a in range(N_ACTIONS):
            next_d, next_f = d, f
            dr, dc = d // GRID_SIZE, d % GRID_SIZE
            
            if a == 0 and dr > 0: next_d -= 3           # Up
            elif a == 1 and dr < 2: next_d += 3         # Down
            elif a == 2 and dc > 0: next_d -= 1         # Left
            elif a == 3 and dc < 2: next_d += 1         # Right
            elif a == 4 and d == f: next_f = 9          # Spray extinguishes fire
            
            next_s = get_state_idx(next_d, next_f)
            B0[next_s, s, a] = 1.0

# --- C-Matrix (Preferences) ---
C0 = np.zeros(N_LOCS)
C1 = np.array([4.0, 0.0, 0.0, 0.0])  # Strong drive to observe "Extinguished"

# --- D-Matrix (Prior Beliefs) ---
D0 = np.zeros(N_STATES)
for f in range(1, 9):  # Drone starts at 0, fire is hidden somewhere 1-8
    D0[get_state_idx(0, f)] = 1.0 / 8.0

# ------------------------------------------
# CAST TO JAX AND INIT AGENT
# ------------------------------------------
A = [jnp.array(A0), jnp.array(A1)]
B = [jnp.array(B0)]
C = [jnp.array(C0), jnp.array(C1)]
D = [jnp.array(D0)]

# Initialize the JAX-backend Agent
agent = Agent(A=A, B=B, C=C, D=D, policy_len=4)


# ==========================================
# 2. ACTIVE INFERENCE LOOP
# ==========================================
rng_key = jr.PRNGKey(42)

true_d = 0
true_f = 8  # Reality: Fire is hidden at the bottom-right

obs_names = ["Extinguished 💦", "FIRE HERE 🔥", "Smoke 💨", "Clear 🔍"]
act_names = ["Up", "Down", "Left", "Right", "SPRAY WATER"]

print("\n🚀 Starting JAX-Accelerated FireDrones Active Inference 🚀")

prior = agent.D

def print_grid(drone_loc, fire_loc, obs_cam):
    print("")
    for r in range(GRID_SIZE):
        row_str = ""
        for c in range(GRID_SIZE):
            loc = r * GRID_SIZE + c
            
            if fire_loc == 9 and loc == drone_loc:
                row_str += "[🚁💦]"
            elif loc == drone_loc and loc == fire_loc:
                row_str += "[🚁🔥]"
            elif loc == drone_loc:
                if obs_cam == 2:
                    row_str += "[🚁💨]"
                else:
                    row_str += "[ 🚁 ]"
            elif loc == fire_loc:
                row_str += "[ 🔥 ]"
            else:
                if fire_loc < 9:
                    fr, fc = fire_loc // GRID_SIZE, fire_loc % GRID_SIZE
                    if max(abs(r-fr), abs(c-fc)) <= 1:
                        row_str += "[ 💨 ]"
                    else:
                        row_str += "[ ⬜ ]"
                else:
                    row_str += "[ ⬜ ]"
        print("  " + row_str)
    print("")

for step in range(1, 15):
    # 1. Environment generates observations
    obs_gps = true_d
    if true_f == 9: obs_cam = 0
    elif true_d == true_f: obs_cam = 1
    else:
        dr, dc = true_d // GRID_SIZE, true_d % GRID_SIZE
        fr, fc = true_f // GRID_SIZE, true_f % GRID_SIZE
        obs_cam = 2 if max(abs(dr-fr), abs(dc-fc)) <= 1 else 3
        
    print(f"\n--- STEP {step} ---")
    print(f"📡 Sensors -> GPS: {obs_gps} | Camera: {obs_names[obs_cam]}")
    print_grid(true_d, true_f, obs_cam)
    
    if obs_cam == 0:
        print("✅ SUCCESS! Fire extinguished seamlessly with zero RL training episodes!")
        break
        
    # Standardize observations for JAX batching
    obs = [jnp.array([obs_gps]), jnp.array([obs_cam])]
    
    # 2. State Inference
    qs = agent.infer_states(obs, empirical_prior=prior)
    
    # 3. Policy Planning
    q_pi, neg_efe = agent.infer_policies(qs)
    
    # 4. Action Selection
    rng_key, action_key = jr.split(rng_key)
    keys = jr.split(action_key, agent.batch_size + 1)
    action_array = agent.sample_action(q_pi, rng_key=keys[1:])
    
    action = int(action_array[0, 0]) if action_array.ndim > 1 else int(action_array[0])
    print(f"🤖 Drone executes: {act_names[action]}")
    
    # 5. Propagate Beliefs for Next Turn
    prior = agent.update_empirical_prior(action_array, qs)
    
    # 6. Update World Dynamics
    dr, dc = true_d // GRID_SIZE, true_d % GRID_SIZE
    if action == 0 and dr > 0: true_d -= 3
    elif action == 1 and dr < 2: true_d += 3
    elif action == 2 and dc > 0: true_d -= 1
    elif action == 3 and dc < 2: true_d += 1
    elif action == 4 and true_d == true_f: true_f = 9
