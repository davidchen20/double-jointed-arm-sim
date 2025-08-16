import gymnasium as gym
import torch 
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from DDPG import DDPG

env = gym.make("Reacher-v5", render_mode="rgb_array")
device = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 128
ACTOR_LEARNING_RATE = 0.001
CRITIC_LEARNING_RATE = 0.001
DISCOUNT_FACTOR = 0.99
TAU = 0.006

obs_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

agent = DDPG(device, obs_dim, action_dim, BATCH_SIZE, ACTOR_LEARNING_RATE, CRITIC_LEARNING_RATE, TAU, DISCOUNT_FACTOR)

agent.load_model()

frames = []
total_reward = 0
done = False

state, info = env.reset()

while not done:
    frames.append(env.render())
    # state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        action = agent.pick_action(state)
    
    # Step environment
    state, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    total_reward += reward

    print(reward)

env.close()
print("Total reward:", total_reward)

fig = plt.figure()
plt.axis('off')
im = plt.imshow(frames[0])

def update(frame):
    im.set_array(frame)
    return [im]

ani = animation.FuncAnimation(fig, update, frames=frames, interval=50, blit=True)
writer = animation.PillowWriter(fps=15,
                                bitrate=1800)
ani.save('demo_2.gif', writer=writer)
plt.show()