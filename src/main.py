import random
import time

import numpy as np
from utils import process_csv, split_dataset, create_gp_dataset
from grammatical_evolution import GrammaticalEvolution

X_train, y_train = create_gp_dataset("../data/train.csv", m=10)
X_test,  y_test  = create_gp_dataset("../data/test.csv",  m=10)


# seeds = [121214, 884757, 881014, 343219, 563750, 293540, 682132, 108177, 914051]

seeds = [121214]


for seed in seeds:
    print(f"\nSEED: {seed} ------------------------------\n")

    random.seed(seed)
    np.random.seed(seed)

    ge = GrammaticalEvolution(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        pop_size=500,
        generations=75,
        crossover_rate=0.9,
        mutation_rate=0.1,
        min_depth=2,
        max_depth=6,
        codon_length=50,
        tournament_size=4,
        patience=10,
        similarity_threshold=0.9
    )

    start = time.time()
    genome, expr, train_mse, test_mse = ge.run()
    runtime = time.time() - start

    print(f"\nRuntime: {runtime:.2f}s")
