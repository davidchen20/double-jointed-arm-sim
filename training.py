import gymnasium as gym
import torch
import matplotlib.pyplot as plt
from DDPG import DDPG
from tqdm import tqdm

env = gym.make("Reacher-v5")
device = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 512
ACTOR_LEARNING_RATE = 1e-5
CRITIC_LEARNING_RATE = 1e-4
DISCOUNT_FACTOR = 0.99
TAU = 0.007

obs_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

agent = DDPG(device, obs_dim, action_dim, BATCH_SIZE, ACTOR_LEARNING_RATE, CRITIC_LEARNING_RATE, TAU, DISCOUNT_FACTOR)

NUM_EPISODES = 7500

for episode in tqdm(range(NUM_EPISODES)):
    state, info = env.reset()
    state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    done = False
    total_reward = 0
    while not done:
        action = agent.pick_action(state)

        obs, reward, terminated, truncated, info = env.step(action)

        action = torch.tensor(action, dtype=torch.float32, device=device).unsqueeze(0)
        reward = torch.tensor([reward], device=device)

        done = terminated or truncated

        if terminated:
            next_state = None
        else:
            next_state = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)

        agent.push_memory(state, action, next_state, reward, torch.tensor([done], device=device))

        state = next_state
        total_reward += reward

        agent.train()

        if done:
            agent.add_episode_reward(total_reward)
            agent.plot()
            break

print('Complete')
agent.plot(show_result=True)
plt.ioff()
plt.show()

agent.save_model()
