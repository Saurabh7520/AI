import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

# ==========================================
# 1. BUILD THE NEURAL NETWORK ARCHITECTURE
# ==========================================
class AIBrain(nn.Module):
    def __init__(self):
        super(AIBrain, self).__init__()
        # Layer 1: Takes 4 sensory inputs from the environment
        # Layer 2 (Hidden): 16 Artificial Neurons to process the logic
        # Layer 3: Outputs 2 probabilities (Move Left vs Move Right)
        self.network = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),         # The activation function (sparks the neurons)
            nn.Linear(16, 2),
            nn.Softmax(dim=-1) # Converts outputs into percentages (e.g. 80% Left, 20% Right)
        )

    def forward(self, state):
        return self.network(state)

# ==========================================
# 2. SETUP THE WORLD & THE AGENT
# ==========================================
env = gym.make('CartPole-v1')
brain = AIBrain()
optimizer = optim.Adam(brain.parameters(), lr=0.01) # The tool that adjusts the weights

print("Neural Network initialized. Starting training...")

# ==========================================
# 3. THE TRAINING LOOP
# ==========================================
for episode in range(300): # Play 300 games
    state, info = env.reset()
    saved_log_probs = []
    rewards = []
    
    # Play one full game
    for step in range(200): # Try to survive for 200 frames
        # 1. AI looks at the state and guesses the best move
        state_tensor = torch.from_numpy(state).float()
        probabilities = brain(state_tensor)
        
        # 2. Pick an action based on those probabilities
        action_distribution = Categorical(probabilities)
        action = action_distribution.sample()
        
        # 3. Take the action in the game
        state, reward, terminated, truncated, info = env.step(action.item())
        
        # Save the AI's thought process and the reward it got
        saved_log_probs.append(action_distribution.log_prob(action))
        rewards.append(reward)
        
        if terminated or truncated:
            break

    # ==========================================
    # 4. BACKPROPAGATION (THE ACTUAL LEARNING)
    # ==========================================
    # Calculate the total score for this game
    total_score = sum(rewards)
    
    # Calculate the Loss (How wrong the AI's guesses were)
    policy_loss = []
    for log_prob in saved_log_probs:
        # If score is high, make these actions more likely. If low, less likely.
        policy_loss.append(-log_prob * total_score)
        
    policy_loss = torch.stack(policy_loss).sum()
    
    # Adjust the mathematical dials inside the Neural Network!
    optimizer.zero_grad()
    policy_loss.backward()
    optimizer.step()
    
    # Print progress every 50 games
    if episode % 50 == 0:
        print(f"Episode {episode} | AI Score: {total_score} frames survived")

env.close()

print("\nTraining Complete! Now let's watch the trained AI play...")

# ==========================================
# 5. WATCH THE TRAINED AI PLAY
# ==========================================
watch_env = gym.make('CartPole-v1', render_mode="human")
state, info = watch_env.reset()

for step in range(300):
    # The AI now uses its trained brain to balance the pole flawlessly
    state_tensor = torch.from_numpy(state).float()
    probabilities = brain(state_tensor)
    action = torch.argmax(probabilities).item() # Pick the highest probability
    
    state, reward, terminated, truncated, info = watch_env.step(action)
    if terminated or truncated:
        print(f"Final AI Run lasted {step} frames!")
        break

watch_env.close()