import jax.numpy as jnp
from jax import random as jr
from pymdp.agent import Agent
import numpy as np

# ==========================================
# 1. DIMENSIONEN DES UNIVERSUMS DEFINIEREN
# ==========================================
num_states = [3, 4]
num_obs = [3]
num_controls = [1, 4]

# ==========================================
# 2. DIE GENERATIVEN MATRIZEN ERSTELLEN
# ==========================================

# A-Matrix
A_0_np = np.zeros((num_obs[0], num_states[0], num_states[1]))
A_0_np[0, :, 0] = 1.0 
A_0_np[1, 0, 1] = 1.0  
A_0_np[2, 1, 1] = 1.0  
A_0_np[2, 2, 1] = 1.0  
A_0_np[2, 0, 2] = 1.0  
A_0_np[1, 1, 2] = 1.0  
A_0_np[2, 2, 2] = 1.0  
A_0_np[2, 0, 3] = 1.0  
A_0_np[2, 1, 3] = 1.0  
A_0_np[1, 2, 3] = 1.0  

A = [jnp.array(A_0_np)]

# B-Matrix
B_0_np = np.zeros((num_states[0], num_states[0], num_controls[0]))
B_0_np[:, :, 0] = np.eye(num_states[0]) 

B_1_np = np.zeros((num_states[1], num_states[1], num_controls[1]))
for action_id in range(num_states[1]):
    B_1_np[action_id, :, action_id] = 1.0

B = [jnp.array(B_0_np), jnp.array(B_1_np)]

# C-Matrix
C = [jnp.array([0.0, 2.0, 0.0])]

# D-Matrix
D = [
    jnp.array([1/3, 1/3, 1/3]),
    jnp.array([1.0, 0.0, 0.0, 0.0])
]

# ==========================================
# 3. AGENT INITIALISIEREN & SIMULATION STARTEN
# ==========================================

rng_key = jr.PRNGKey(42)

agent = Agent(A=A, B=B, C=C, D=D, control_fac_idx=(1,))

true_ship_location = 2  
current_observation = 0 

print("Starte 3-Kacheln Mini-Schiffe-Versenken!")
print("Geheime Realität: Das Schiff versteckt sich auf Kachel 3.\n")

prior = agent.D

for turn in range(1, 4):
    print(f"--- RUNDE {turn} ---")
    
    obs = [jnp.array([current_observation])]
    qs = agent.infer_states(obs, empirical_prior=prior)
    
    # Da JAX batch-dimensionen hinzufügt:
    qs_loc = np.array(qs[0]).flatten()
    print(f"Überzeugung des Agenten: [Kachel 1: {qs_loc[0]:.2f}, Kachel 2: {qs_loc[1]:.2f}, Kachel 3: {qs_loc[2]:.2f}]")
    
    q_pi, neg_efe = agent.infer_policies(qs)
    
    rng_key, action_key = jr.split(rng_key)
    
    # Das split von action_key für batched sample_action ist: keys[1:]
    keys = jr.split(action_key, agent.batch_size + 1)
    action = agent.sample_action(q_pi, rng_key=keys[1:])
    
    # action hat typischerweise shape (batch_size, num_factors). Wir extrahieren die aktuelle Aktion.
    chosen_action = int(action[0, 1]) if action.ndim > 1 else int(action[1])
    
    action_names = ["Untätig", "Schlägt Kachel 1", "Schlägt Kachel 2", "Schlägt Kachel 3"]
    print(f"Agent entscheidet sich für: {action_names[chosen_action]}")
    
    # Wir benutzen noch unser Numpy A_array für die Simulation:
    observation_probs = A_0_np[:, true_ship_location, chosen_action]
    current_observation = np.argmax(observation_probs)
    
    obs_names = ["Nichts", "Treffer!", "Daneben!"]
    print(f"Schiedsrichter sagt: {obs_names[current_observation]}\n")
    
    if current_observation == 1:
        print("Spiel vorbei! Der Agent hat sein Ziel erreicht, da die Unsicherheit eliminiert wurde.")
        break
        
    prior = agent.update_empirical_prior(action, qs)
