"""
Day 108: Markov Decision Process
Topic: States, actions, transitions, rewards, Bellman equation
"""
import numpy as np

states = ['S0', 'S1', 'S2', 'S3', 'Terminal']
actions = ['A0', 'A1']

P = {
    ('S0', 'A0'): {'S1': 0.7, 'S2': 0.3},
    ('S0', 'A1'): {'S2': 0.8, 'S3': 0.2},
    ('S1', 'A0'): {'S3': 0.9, 'S0': 0.1},
    ('S1', 'A1'): {'Terminal': 1.0},
    ('S2', 'A0'): {'S1': 0.5, 'Terminal': 0.5},
    ('S2', 'A1'): {'S3': 0.6, 'S0': 0.4},
    ('S3', 'A0'): {'Terminal': 1.0},
    ('S3', 'A1'): {'S2': 0.3, 'Terminal': 0.7},
}

R = {
    ('S0', 'A0'): 0, ('S0', 'A1'): 1,
    ('S1', 'A0'): 2, ('S1', 'A1'): -1,
    ('S2', 'A0'): 3, ('S2', 'A1'): 0,
    ('S3', 'A0'): 5, ('S3', 'A1'): 1,
}

gamma = 0.9
V = {s: 0 for s in states}

print("Markov Decision Process (MDP):")
print(f"States: {states}, Actions: {actions}, gamma: {gamma}")

# --- Value Iteration ---
print("\nValue Iteration:")
for iteration in range(20):
    V_new = {}
    for s in states:
        if s == 'Terminal':
            V_new[s] = 0
            continue
        best = float('-inf')
        for a in actions:
            if (s, a) not in P:
                continue
            val = R.get((s, a), 0) + gamma * sum(p * V[sp] for sp, p in P[(s, a)].items())
            best = max(best, val)
        V_new[s] = best if best != float('-inf') else 0
    delta = max(abs(V[s] - V_new[s]) for s in states)
    V = V_new
    if iteration < 5 or iteration % 5 == 0:
        print(f"  Iter {iteration+1}: {dict((k, round(v, 3)) for k, v in V.items())}")
    if delta < 1e-6:
        print(f"  Converged at iteration {iteration+1}")
        break

# --- Optimal Policy ---
print("\nOptimal Policy:")
for s in states:
    if s == 'Terminal':
        continue
    best_a, best_v = None, float('-inf')
    for a in actions:
        if (s, a) not in P:
            continue
        v = R.get((s, a), 0) + gamma * sum(p * V[sp] for sp, p in P[(s, a)].items())
        if v > best_v:
            best_v, best_a = v, a
    print(f"  pi*({s}) = {best_a} (V={V[s]:.3f})")

print("\nKey: MDP = (S, A, P, R, gamma), Bellman equation is recursive")
print("Markov property: future depends only on current state, not history")
