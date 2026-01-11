import numpy as np
from colonel_blotto import ColonelBlottoGame

class NoRegretAgent:
    def __init__(self, num_actions):
        self.num_actions = num_actions
        self.regret_sum = np.zeros(num_actions)
        self.strategy_sum = np.zeros(num_actions)
        self.strategy = np.zeros(num_actions)

    def get_strategy(self):
        self.strategy = np.maximum(self.regret_sum, 0)
        normalizing_sum = np.sum(self.strategy)

        if normalizing_sum > 0:
            self.strategy /= normalizing_sum
        else:
            self.strategy.fill(1.0 / self.num_actions)
        
        self.strategy_sum += self.strategy
        return self.strategy

    def get_action(self):
        strategy = self.get_strategy()
        return np.random.choice(self.num_actions, p=strategy)

    def update(self, my_action, other_action, payoff_matrix_row):
        current_utility = payoff_matrix_row[my_action]
        regrets = payoff_matrix_row - current_utility
        self.regret_sum += regrets

    def get_average_strategy(self):
        avg_strategy = np.zeros(self.num_actions)
        normalizing_sum = np.sum(self.strategy_sum)
        if normalizing_sum > 0:
            avg_strategy = self.strategy_sum / normalizing_sum
        else:
            avg_strategy.fill(1.0 / self.num_actions)
        return avg_strategy

if __name__ == "__main__":
    from game_utils import compute_payoff_matrix, print_strategy
    
    S, N = 5, 3
    game = ColonelBlottoGame(S, N)
    matrix = compute_payoff_matrix(game)
    
    agent1 = NoRegretAgent(game.num_actions)
    agent2 = NoRegretAgent(game.num_actions)
    
    iterations = 500000
    print(f"Training No-Regret Agents for {iterations} iterations...")
    
    for _ in range(iterations):
        strat1 = agent1.get_strategy()
        strat2 = agent2.get_strategy()

        a1 = np.random.choice(game.num_actions, p=strat1)
        a2 = np.random.choice(game.num_actions, p=strat2)
        
        agent1.update(a1, a2, matrix[:, a2])
        agent2.update(a2, a1, -matrix[a1, :])

    agent1.pi = agent1.get_average_strategy() 
    print_strategy(agent1, game, top_n=21, Q=False)