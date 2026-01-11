import numpy as np
from colonel_blotto import ColonelBlottoGame
from game_utils import train_with_logging, print_strategy, plot_convergence

class AnnealedTwoTimescaleAgentDecay:
    def __init__(self, num_actions, mu_0=0.1, lambda_0=0.001, temperature=0.1, tau_decay=False):
        self.num_actions = num_actions
        self.Q = np.zeros(num_actions)
        self.pi = np.ones(num_actions) / num_actions

        self.mu_0 = mu_0
        self.mu_decay_exponent = 0.55       
        self.lambda_0 = lambda_0
        self.lambda_decay_exponent = 1.5
        if tau_decay:
            self.tau_0 = temperature
            self.tau_decay_exponent = 0.1
        else:
            self.tau = temperature
        
        self.t = 0

    def update(self, action_idx, reward, tau_decay=False):
        self.t += 1
        denom_base = (1 + 0.001 * self.t)
        
        # Anneal Rates
        current_mu = self.mu_0 / (denom_base ** self.mu_decay_exponent)
        current_lambda = self.lambda_0 / (denom_base ** self.lambda_decay_exponent)
        
        # Anneal Temperature
        if tau_decay:
            self.tau = self.tau_0 / (denom_base ** self.tau_decay_exponent)
            self.tau = max(self.tau, 1e-3) 

        # Update Q
        self.Q[action_idx] += current_mu * (reward - self.Q[action_idx])

        # Update Strategy
        smooth_best_response = self._get_smooth_best_response()
        self.pi = (1 - current_lambda) * self.pi + current_lambda * smooth_best_response
    
    def _get_smooth_best_response(self):
        max_q = np.max(self.Q)
        exponents = np.exp((self.Q - max_q) / self.tau)
        return exponents / np.sum(exponents)
    
    def get_action(self):
        self.pi /= np.sum(self.pi)
        return np.random.choice(self.num_actions, p=self.pi)

if __name__ == "__main__":
    game = ColonelBlottoGame(S=5, N=3)
    ITERATIONS = 1500000
    FREQ = 10000
    
    print("\n--- Annealed RL ---")
    agent1 = AnnealedTwoTimescaleAgentDecay(game.num_actions, mu_0=0.1, lambda_0=0.005)
    agent2 = AnnealedTwoTimescaleAgentDecay(game.num_actions, mu_0=0.1, lambda_0=0.005)
    trained_agent_1, history_1 = train_with_logging(game, agent1, agent2, iterations=ITERATIONS, log_every=FREQ)
    print_strategy(trained_agent_1, game, top_n=21, Q=True)
    plot_convergence(history_1, FREQ, title="RL: Exploitability over Time", log_scale=True)
    plot_convergence(history_1, FREQ, title="RL: Exploitability over Time", log_scale=False)

    print("\n--- Annealed RL (Tau Decay) ---")
    agent3 = AnnealedTwoTimescaleAgentDecay(game.num_actions, mu_0=0.1, lambda_0=0.005, tau_decay=True)
    agent4 = AnnealedTwoTimescaleAgentDecay(game.num_actions, mu_0=0.1, lambda_0=0.005, tau_decay=True)
    trained_agent_2, history_2 = train_with_logging(game, agent3, agent4, iterations=ITERATIONS, log_every=FREQ)
    print_strategy(trained_agent_2, game, top_n=21, Q=True)
    plot_convergence(history_2, FREQ, title="RL with Tau Decay: Exploitability over Time", log_scale=True)
    plot_convergence(history_2, FREQ, title="RL with Tau Decay: Exploitability over Time", log_scale=False)