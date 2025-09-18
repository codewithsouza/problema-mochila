# Implementações de Hill Climbing (HC), Simulated Annealing (SA) e Algoritmo Genético (AG), com Monte Carlo (100 execuções).

import random, math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Tuple, List
import pandas as pd, numpy as np

values = [60,100,120,90,30,70,40,160,20,50,110,85,95,200,55]
weights = [10,20,30,15,5,12,7,25,3,9,18,14,16,28,6]
capacity = 50
n_items = len(values)

@dataclass(frozen=True)
class Solution:
    bits: Tuple[int, ...]
    value: int
    weight: int

def eval_solution(bits: Tuple[int, ...]):
    v = sum(values[i] for i,b in enumerate(bits) if b)
    w = sum(weights[i] for i,b in enumerate(bits) if b)
    return v,w

def repair(bits: List[int]) -> List[int]:
    while True:
        total_w = sum(w for b,w in zip(bits, weights) if b)
        if total_w <= capacity: break
        idxs_on = [i for i,b in enumerate(bits) if b]
        if not idxs_on: break
        worst = min(idxs_on, key=lambda i: values[i]/weights[i])
        bits[worst] = 0
    return bits

def random_solution():
    bits = [random.randint(0,1) for _ in range(n_items)]
    bits = repair(bits)
    v,w = eval_solution(tuple(bits))
    return Solution(tuple(bits), v, w)

def neighbors_1flip(bits: Tuple[int, ...]):
    neigh = []
    for i in range(n_items):
        nb = list(bits)
        nb[i] = 1 - nb[i]
        nb = repair(nb)
        neigh.append(tuple(nb))
    return list(dict.fromkeys(neigh))

def hill_climbing(max_iter=300, seed=None):
    if seed is not None: random.seed(seed)
    current = random_solution()
    best = current
    iters = 0
    while iters < max_iter:
        iters += 1
        improved = False
        for nb in neighbors_1flip(current.bits):
            v,w = eval_solution(nb)
            if v > current.value:
                current = Solution(nb, v, w)
                improved = True
        if current.value > best.value: best = current
        if not improved: break
    return best

def simulated_annealing(T0=50.0, Tmin=0.1, alpha=0.95, passos_por_T=30, seed=None):
    if seed is not None: random.seed(seed)
    current = random_solution()
    best = current
    T = T0
    while T > Tmin:
        for _ in range(passos_por_T):
            i = random.randrange(n_items)
            nb = list(current.bits); nb[i] = 1 - nb[i]; nb = repair(nb); nb = tuple(nb)
            v_nb, w_nb = eval_solution(nb); delta = v_nb - current.value
            if delta >= 0 or random.random() < math.exp(delta / max(T,1e-9)):
                current = Solution(nb, v_nb, w_nb)
                if current.value > best.value: best = current
        T *= alpha
    return best

def init_population(pop_size=50):
    return [random_solution() for _ in range(pop_size)]

def tournament_selection(pop, k=3):
    return max(random.sample(pop, k), key=lambda s: s.value)

def one_point_crossover(p1, p2):
    point = random.randint(1, n_items-1)
    c1 = list(p1.bits[:point]) + list(p2.bits[point:])
    c2 = list(p2.bits[:point]) + list(p1.bits[point:])
    c1 = repair(c1); c2 = repair(c2)
    v1,w1 = eval_solution(tuple(c1)); v2,w2 = eval_solution(tuple(c2))
    return Solution(tuple(c1), v1, w1), Solution(tuple(c2), v2, w2)

def bit_flip_mutation(sol, p_mut=0.02):
    bits = list(sol.bits)
    for i in range(n_items):
        if random.random() < p_mut: bits[i] = 1 - bits[i]
    bits = repair(bits)
    v,w = eval_solution(tuple(bits))
    return Solution(tuple(bits), v, w)

def genetic_algorithm(pop_size=50, geracoes=120, p_cross=0.9, p_mut=0.02, k=3, elitismo=2, seed=None):
    if seed is not None: random.seed(seed)
    pop = init_population(pop_size)
    best = max(pop, key=lambda s: s.value)
    
    for _ in range(geracoes):
        new_pop = []
        # Elitismo
        elite = sorted(pop, key=lambda s: s.value, reverse=True)[:elitismo]
        new_pop.extend(elite)
        
        # Geração de filhos
        while len(new_pop) < pop_size:
            p1 = tournament_selection(pop, k)
            p2 = tournament_selection(pop, k)
            
            if random.random() < p_cross:
                c1, c2 = one_point_crossover(p1, p2)
            else:
                c1, c2 = p1, p2
            
            c1 = bit_flip_mutation(c1, p_mut)
            if len(new_pop) < pop_size:
                new_pop.append(c1)
            
            if len(new_pop) < pop_size:
                c2 = bit_flip_mutation(c2, p_mut)
                new_pop.append(c2)
        
        pop = new_pop
        gen_best = max(pop, key=lambda s: s.value)
        if gen_best.value > best.value:
            best = gen_best
    
    return best

def bits_to_items(bits): 
    return [i+1 for i,b in enumerate(bits) if b]

# Execução Monte Carlo (100x)
if __name__ == "__main__":
    print("=== EXECUÇÃO RÁPIDA ===")
    hc = hill_climbing()
    sa = simulated_annealing()
    ga = genetic_algorithm()
    
    print('HC:', hc.value, hc.weight, bits_to_items(hc.bits))
    print('SA:', sa.value, sa.weight, bits_to_items(sa.bits))
    print('AG:', ga.value, ga.weight, bits_to_items(ga.bits))
    
    print("\n=== MONTE CARLO (100 execuções) ===")
    def run_mc(n=100, seed_base=123):
        rows=[]
        for r in range(n):
            seed = seed_base + r
            rows.append(("HC", hill_climbing(seed=seed).value))
            rows.append(("SA", simulated_annealing(seed=seed).value))
            rows.append(("AG", genetic_algorithm(seed=seed).value))
        return rows
    
    rows = run_mc()
    acc = defaultdict(list)
    for a,v in rows: 
        acc[a].append(v)
    
    print("Resultados (média, máximo, desvio padrão):")
    for k,v in acc.items():
        mean_val, max_val, std_val = np.mean(v), np.max(v), np.std(v,ddof=1)
        print(f"{k}: ({mean_val:.2f}, {max_val}, {std_val:.2f})")
    
    #salvar resultados em CSV
    df_results = pd.DataFrame(rows, columns=['Algoritmo', 'Valor'])
    df_results.to_csv('resultados_monte_carlo.csv', index=False)
    print(f"\nResultados salvos em 'resultados_monte_carlo.csv'")
    
    # Resumo comparativo
    resumo = []
    for k,v in acc.items():
        resumo.append({
            'Algoritmo': k,
            'Média': np.mean(v),
            'Máximo': np.max(v),
            'Mínimo': np.min(v),
            'Desvio_Padrão': np.std(v,ddof=1)
        })
    
    df_resumo = pd.DataFrame(resumo)
    df_resumo.to_csv('resumo_comparativo.csv', index=False)
    print(f"Resumo comparativo salvo em 'resumo_comparativo.csv'")
