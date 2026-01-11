import numpy as np
from colonel_blotto import ColonelBlottoGame

class TestAgent:
    def __init__(self, num_actions, mu, lamb, tau, mu_decay_exponent, lambda_decay_exponent):
        self.num_actions = num_actions
        self.Q = np.zeros(num_actions)
        self.pi = np.ones(num_actions) / num_actions

        self.mu_0 = mu
        self.mu_decay_exponent = mu_decay_exponent
        self.lambda_0 = lamb
        self.lambda_decay_exponent = lambda_decay_exponent
        self.tau = tau
       
        self.t = 0

    def update(self, action, reward):
        self.t += 1
        denom_base = (1 + 0.001 * self.t)

        # Anneal Rates
        current_mu = self.mu_0 / (denom_base ** self.mu_decay_exponent)
        current_lambda = self.lambda_0 / (denom_base ** self.lambda_decay_exponent)
        
        # Update Q
        self.Q[action] += current_mu * (reward - self.Q[action])
        
        # Update Strategy
        smooth_best_response = self._get_smooth_best_response()
        self.pi = (1 - current_lambda) * self.pi + current_lambda * smooth_best_response

    def _get_smooth_best_response(self):
        max_q = np.max(self.Q)
        exponents = np.exp((self.Q - max_q) / self.tau)
        return exponents / np.sum(exponents)

    def get_action(self):
        return np.random.choice(self.num_actions, p=self.pi/np.sum(self.pi))
    
def calculate_exploitability(agent, game):
    ev_against_strategies = np.zeros(game.num_actions)
    for opp_action in range(game.num_actions):
        ev = 0
        for my_action in range(game.num_actions):
            u_opp = -1 * game.get_utility(my_action, opp_action)
            ev += agent.pi[my_action] * u_opp
        ev_against_strategies[opp_action] = ev
    return np.max(ev_against_strategies)

def run_experiment(name, params_list, iterations=100000):
    game = ColonelBlottoGame()
    results = []
    
    print(f"--- Running Experiment: {name} with {iterations} iterations ---")
    print(f"{'Param Value':<15} | {'Exploitability':<15} | {'Status'}")
    
    for label, p in params_list:
        agent = TestAgent(
            game.num_actions, 
            mu=p['mu'], lamb=p['lamb'], tau=p['tau'], 
            decay_mu=p['d_mu'], decay_lambda=p['d_lamb']
        )
        opp = TestAgent(game.num_actions, p['mu'], p['lamb'], p['tau'], p['d_mu'], p['d_lamb'])
        
        for _ in range(iterations):
            a1 = agent.get_action(); a2 = opp.get_action()
            u = game.get_utility(a1, a2)
            agent.step(a1, u); opp.step(a2, -u)
            
        score = calculate_exploitability(agent, game)
        results.append((label, score))
        print(f"{str(label):<15} | {score:.5f}          | {'Converged' if score < 0.05 else 'Failed'}")
    print("-" * 50 + "\n")
    return results

if __name__ == "__main__":
    base_params = {'mu': 0.1, 'lamb': 0.01, 'tau': 0.1, 'd_mu': 0.55, 'd_lamb': 1.0}

    for iter in [200000, 1000000, 1500000]:
        # Test 1: Timescale Separation (Lambda)
        ts_params = []
        for l_val in [0.1, 0.05, 0.01, 0.001]:
            p = base_params.copy()
            p['lamb'] = l_val
            ts_params.append((f"Lambda={l_val}", p))
        run_experiment("Timescale Separation", ts_params, iterations=iter)

        # Test 2: Temperature (Tau)
        tau_params = []
        for t_val in [1.0, 0.5, 0.1, 0.05, 0.01]:
            p = base_params.copy()
            p['tau'] = t_val
            tau_params.append((f"Tau={t_val}", p))
        run_experiment("Temperature Sensitivity", tau_params, iterations=iter)

        # Test 3: Decay
        decay_params = []
        for d_val in [0.6, 1.0, 1.5]:
            p = base_params.copy()
            p['d_lamb'] = d_val
            decay_params.append((f"DecayExp={d_val}", p))
        run_experiment("Annealing Speed", decay_params, iterations=iter)