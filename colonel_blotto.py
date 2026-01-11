import itertools

class ColonelBlottoGame:
    def __init__(self, S=5, N=3):
        self.S = S
        self.N = N
        self.actions = self._generate_actions()
        self.num_actions = len(self.actions)
        self.payoff_cache = {}

    def _generate_actions(self):
        valid_actions = []
        for allocation in itertools.product(range(self.S + 1), repeat=self.N):
            if sum(allocation) == self.S:
                valid_actions.append(allocation)
        return valid_actions

    def get_utility(self, action_idx_1, action_idx_2):
        if (action_idx_1, action_idx_2) in self.payoff_cache:
            return self.payoff_cache[(action_idx_1, action_idx_2)]

        p1_alloc = self.actions[action_idx_1]
        p2_alloc = self.actions[action_idx_2]
        p1_score = sum(1 for i in range(self.N) if p1_alloc[i] > p2_alloc[i])
        p2_score = sum(1 for i in range(self.N) if p2_alloc[i] > p1_alloc[i])

        if p1_score > p2_score: u = 1
        elif p2_score > p1_score: u = -1
        else: u = 0
        
        self.payoff_cache[(action_idx_1, action_idx_2)] = u
        self.payoff_cache[(action_idx_2, action_idx_1)] = -u
        return u