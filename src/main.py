import random
import time

import numpy as np
from utils import process_csv, split_dataset, create_gp_dataset
from grammatical_evolution import GrammaticalEvolution


process_csv("../data/data.csv", "../data/data.csv")
split_dataset("../data/data.csv")

X_train, y_train = create_gp_dataset("../data/train.csv", m=10)
X_test,  y_test  = create_gp_dataset("../data/test.csv",  m=10)


seeds = [884757, 169388, 561411, 973213, 612422, 121214, 899778, 216314, 591633, 474274]

for seed in seeds:
    print(f"\nSEED: {seed} ------------------------------\n")

    random.seed(seed)
    np.random.seed(seed)

    ge = GrammaticalEvolution(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        pop_size=1000,
        generations=100,
        crossover_rate=0.9,
        mutation_rate=0.1,
        min_depth=2,
        max_depth=8,
        codon_length=50,    
        tournament_size=4,
    )

    start = time.time()
    genome, expr, train_mse, test_mse = ge.run()
    runtime = time.time() - start

    print(f"\nRuntime: {runtime:.2f}s")
