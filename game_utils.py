import numpy as np
import matplotlib.pyplot as plt

def compute_payoff_matrix(game):
    n = game.num_actions
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            matrix[i, j] = game.get_utility(i, j)
    return matrix

def calculate_exploitability(agent_pi, opponent_pi, payoff_matrix):
    expected_values_vector = payoff_matrix @ opponent_pi
    br_value = np.max(expected_values_vector)
    current_value = np.dot(agent_pi, expected_values_vector)
    return br_value - current_value

def train(game, agent1, agent2, iterations=100000):
    print(f"Game Loaded: {game.num_actions} valid strategies.")
    print(f"Training Agents for {iterations} iterations...")
    
    for _ in range(iterations):
        a1 = agent1.get_action()
        a2 = agent2.get_action()
        u1 = game.get_utility(a1, a2)
        u2 = -u1 
        agent1.update(a1, u1)
        agent2.update(a2, u2)

    return agent1, agent2

def train_with_logging(game, agent1, agent2, iterations=100000, log_every=1000):
    print(f"Training with logging for {iterations} iterations...")
    payoff_matrix = compute_payoff_matrix(game)
    exploitability_history = []
    
    for i in range(iterations):
        a1 = agent1.get_action()
        a2 = agent2.get_action()
        u1 = game.get_utility(a1, a2)
        u2 = -u1
        
        agent1.update(a1, u1)
        agent2.update(a2, u2)
        
        if i % log_every == 0:
            exp_1 = calculate_exploitability(agent1.pi, agent2.pi, payoff_matrix)
            exp_2 = calculate_exploitability(agent2.pi, agent1.pi, -payoff_matrix.T)
            avg_exploitability = (exp_1 + exp_2) / 2
            exploitability_history.append(avg_exploitability)

    return agent1, exploitability_history

def print_strategy(agent, game, top_n=8, Q=False):
    indices = np.argsort(agent.pi)[::-1]
    if Q:
        print(f"\n{'Probability':<12} | {'Q-Value':<10} | {'Allocation':<25}")
    else:
        print(f"\n{'Probability':<12} | {'Allocation':<25}")
    print("-" * 55)
    for i in range(min(top_n, game.num_actions)):
        idx = indices[i]
        alloc = game.actions[idx]
        prob = agent.pi[idx]
        if Q:
            q_val = agent.Q[idx]
            print(f"{prob:.4f}       | {q_val:+.4f}     | {str(alloc)}")
        else:
            print(f"{prob:.4f}       | {str(alloc)}")

def plot_convergence(history, log_every, title="Convergence", log_scale=True):
    plt.figure(figsize=(10, 6))
    x_axis = np.arange(len(history)) * log_every
    plt.plot(x_axis, history, label="NashConv / Exploitability")
    plt.xlabel("Iterations")
    plt.ylabel("Exploitability")
    plt.title(title)
    if log_scale:
        plt.yscale('log')
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend()
    plt.show()