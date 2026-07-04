# Project Koala

## Generative Models in pymdp

This project uses `pymdp` to build active inference agents. To use `pymdp`, you need to set up a **Generative Model**, which tells the agent how the world works.

The entire library relies on **lists of matrices** categorized into two independent systems:
1. **Hidden-State Factors (Latent causes):** Variables the agent can't directly see but wants to figure out (e.g., "Location", "Context", "Object Identity").
2. **Observation Modalities (Sensory channels):** The actual sensory data the agent receives (e.g., "Visual input", "Reward", "Touch").

### 1. The Observation Model (`A` Matrices)
The `A` matrices define how hidden states cause observations.
* **Format:** A list of matrices where `A[m]` represents the probability of observing modality `m` given the hidden states.
* **Example:** If your agent has two sensors—a Location Sensor and a Reward Sensor—you will define `A = [A_location, A_reward]`.

### 2. The Transition Model (`B` Matrices)
The `B` matrices define how the hidden states change over time and how the agent's actions affect them.
* **Format:** A list of matrices where `B[f]` represents the probability that factor `f` transitions to a new state given its previous state and the agent's action.
* **Example:** If the agent tracks its Location factor and a Context factor, you define `B = [B_location, B_context]`.

### 3. The Initial Beliefs (`D` Vectors)
The `D` vectors are the agent's prior beliefs about its starting state before it takes any action.
* **Format:** A list of vectors where `D[f]` represents the initial probability distribution over states for factor `f`.
* **Example:** `D = [D_location, D_context]`.

### 4. Preferences (`C` Vectors)
The `C` vectors define what the agent *wants* to happen. 
* **Format:** A list of vectors where `C[m]` represents the agent's preference (or target distribution) over the possible observations for modality `m`.
* **Example:** If you want the agent to seek rewards, you assign higher values to the reward observation in `C_reward`, resulting in `C = [C_location, C_reward]`.

---

### Basic Agent Loop Example

When you structure your code, you'll pass these lists into the agent. A minimal setup looks like this:

```python
from pymdp.agent import Agent

# 1. Define Observation Model
A = [A_location, A_reward] 

# 2. Define Transition Model
B = [B_location, B_context]

# 3. Define Preferences 
C = [C_location, C_reward] 

# 4. Define Initial Beliefs
D = [D_location, D_context]

# Initialize the agent
agent = Agent(A=A, B=B, C=C, D=D)
```

**At each step of your simulation loop, you just do three things:**
1. **Observe:** Give the agent its current observations to update its beliefs: `qs = agent.infer_states(observations)` (where observations is a list `[obs_loc, obs_reward]`)
2. **Think:** Let the agent infer its best policies: `q_pi, G = agent.infer_policies()`
3. **Act:** Ask the agent for its next action: `action = agent.sample_action()`
