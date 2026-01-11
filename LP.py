import numpy as np
from scipy.optimize import linprog
from collections import defaultdict
from colonel_blotto import ColonelBlottoGame
from game_utils import compute_payoff_matrix


def get_partition_groups(game):
    groups = defaultdict(list)
    for idx, action in enumerate(game.actions):
        partition_key = tuple(sorted(action, reverse=True))
        groups[partition_key].append(idx)
    return dict(groups)

def solve_bound(game):
    matrix = compute_payoff_matrix(game)
    groups = get_partition_groups(game)
    
    results = {}
    A_ub = -matrix.T
    b_ub = np.zeros(game.num_actions)

    A_eq = np.ones((1, game.num_actions))
    b_eq = np.array([1.0])

    bounds = [(0, None) for _ in range(game.num_actions)]

    for partition, indices in groups.items():
        c = np.zeros(game.num_actions)
        for idx in indices:
            c[idx] = 1.0

        res_min = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, 
                          bounds=bounds, method='highs')
        res_max = linprog(-c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, 
                          bounds=bounds, method='highs')

        min_val = res_min.fun if res_min.success else None
        max_val = -res_max.fun if res_max.success else None
        
        results[partition] = (min_val, max_val)

    return results

game = ColonelBlottoGame(S=5, N=3)
result = solve_bound(game)
for key, value in result.items():
    print(f"{key}: [{abs(value[0])}, {abs(value[1])}]")