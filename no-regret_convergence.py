import numpy as np
import matplotlib.pyplot as plt

# Imports from existing modules
from colonel_blotto import ColonelBlottoGame
from no_regret import NoRegretAgent
from game_utils import compute_payoff_matrix

class BlottoTrainer:
    def __init__(self, S=5, N=3):
        # Use existing Game logic
        self.game = ColonelBlottoGame(S, N)
        self.num_actions = self.game.num_actions
        self.actions = self.game.actions
        self.payoff_matrix = compute_payoff_matrix(self.game)
        self.agent = None
        self.reset()

    def reset(self):
        self.agent = NoRegretAgent(self.num_actions)

    def compute_exploitability(self):
        avg_strategy = self.agent.get_average_strategy()
        expected_utilities = self.payoff_matrix @ avg_strategy
        return np.max(expected_utilities)

    def train(self, steps):
        for _ in range(steps):
            strategy = self.agent.get_strategy()
            my_action = np.random.choice(self.num_actions, p=strategy)
            other_action = np.random.choice(self.num_actions, p=strategy)
            
            payoff_vector = self.payoff_matrix[:, other_action]
            self.agent.update(my_action, other_action, payoff_vector)


NUM_RUNS = 5
ITERATIONS = 1000000
EVAL_INTERVAL = 25000

target_strategies = [
    (3, 2, 0), (3, 0, 2), (2, 3, 0), 
    (2, 0, 3), (0, 3, 2), (0, 2, 3),
    (3, 1, 1), (1, 3, 1), (1, 1, 3)
]

trainer = BlottoTrainer(S=5, N=3)
target_indices = []
for target in target_strategies:
    idx = trainer.actions.index(target)
    target_indices.append(idx)

checkpoints = np.arange(EVAL_INTERVAL, ITERATIONS + 1, EVAL_INTERVAL)
all_exploitabilities = []
strategy_history = np.zeros((NUM_RUNS, len(checkpoints), len(target_strategies)))

print(f"Running {NUM_RUNS} independent trials...")

for run in range(NUM_RUNS):
    trainer.reset()
    run_exploitability = []
    
    for t_idx, _ in enumerate(checkpoints):
        trainer.train(EVAL_INTERVAL)
        run_exploitability.append(trainer.compute_exploitability())
        current_avg_strat = trainer.agent.get_average_strategy()
        for s_i, action_idx in enumerate(target_indices):
            strategy_history[run, t_idx, s_i] = current_avg_strat[action_idx]
            
    all_exploitabilities.append(run_exploitability)
    print(f"Run {run+1} Complete. Final Exploitability: {run_exploitability[-1]:.5f}")


avg_exploitability = np.mean(all_exploitabilities, axis=0)
t = checkpoints
C = avg_exploitability[0] * np.sqrt(t[0])
theoretical_curve = C / np.sqrt(t)

# --- PLOT 1.1: EXPLOITABILITY (normal scale) ---
plt.figure(figsize=(12, 6))
for run_data in all_exploitabilities:
    plt.plot(checkpoints, run_data, color='blue', alpha=0.15, linewidth=1)
plt.plot(checkpoints, avg_exploitability, color='blue', linewidth=2, label='Average Exploitability')
plt.plot(t, theoretical_curve, color='red', linestyle='--', linewidth=2, label=r'Theoretical $O(1/\sqrt{t})$')

plt.xlabel('Iterations')
plt.ylabel('Exploitability (normal scale)')
plt.title('Convergence of Regret Matching in Colonel Blotto')
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.show()

# --- PLOT 1.2: EXPLOITABILITY (log scale) ---
plt.figure(figsize=(12, 6))
for run_data in all_exploitabilities:
    plt.plot(checkpoints, run_data, color='blue', alpha=0.15, linewidth=1)
plt.plot(checkpoints, avg_exploitability, color='blue', linewidth=2, label='Average Exploitability')
plt.plot(t, theoretical_curve, color='red', linestyle='--', linewidth=2, label=r'Theoretical $O(1/\sqrt{t})$')

plt.xscale('log')
plt.yscale('log')
plt.xlabel('Iterations')
plt.ylabel('Exploitability (log scale)')
plt.title('Convergence of Regret Matching in Colonel Blotto')
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.show()


# --- PLOT 2: STRATEGY CONVERGENCE (New) ---
avg_strat_history = np.mean(strategy_history, axis=0)

fig, axes = plt.subplots(3, 3, figsize=(15, 10))
fig.suptitle('Convergence of Top 9 Strategies to Equilibrium', fontsize=16)

axes_flat = axes.flatten()

for i, ax in enumerate(axes_flat):
    target_action = target_strategies[i]
    
    for run in range(NUM_RUNS):
        ax.plot(checkpoints, strategy_history[run, :, i], color='gray', alpha=0.3, linewidth=1)
    ax.plot(checkpoints, avg_strat_history[:, i], color='blue', linewidth=2, label='Mean Probability')
    
    target_prob = 1.0 / 9.0
    ax.axhline(target_prob, color='red', linestyle='--', linewidth=1.5, label='Target (1/9)')
    ax.set_title(f"Strategy {target_action}")
    ax.set_ylim(0, 0.25)
    ax.grid(True, linestyle='--', alpha=0.6)
    
    if i >= 6:
        ax.set_xlabel('Iterations')
    if i % 3 == 0:
        ax.set_ylabel('Probability')

handles, labels = axes_flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.95, 0.95))
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()