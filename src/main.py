import time
from utils import process_csv, split_dataset, create_gp_dataset, print_dataset
from grammatical_evolution import GrammaticalEvolution


process_csv("../data/data.csv", "../data/data.csv")
split_dataset("../data/data.csv")

X_train, y_train = create_gp_dataset("../data/train.csv", m=10)
X_test,  y_test  = create_gp_dataset("../data/test.csv",  m=10)

print_dataset(X_train, y_train)


ge = GrammaticalEvolution(
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
    pop_size=10,
    generations=50,
    crossover_rate=0.8,
    mutation_rate=0.1,
    min_depth=2,
    max_depth=6,
    codon_length=50,
    tournament_size=3,
)

start = time.time()
genome, expr, train_mse, test_mse = ge.run()
elapsed = time.time() - start

print(f"\nRuntime: {elapsed:.2f}s ({elapsed/60:.2f}m)")