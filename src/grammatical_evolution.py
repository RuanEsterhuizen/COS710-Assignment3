import random
import numpy as np

from fitness import Fitness
from genetic_operators import GeneticOperators
from initial_population_generation import InitialPopulationGeneration
from mapper import Mapper

N_CONSTANTS = 10


class GrammaticalEvolution:
    def __init__(self, X_train, y_train, X_test, y_test,
                 pop_size, generations, crossover_rate, mutation_rate,
                 min_depth, max_depth, codon_length, tournament_size):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test  = X_test
        self.y_test  = y_test

        self.pop_size        = pop_size
        self.generations     = generations
        self.crossover_rate  = crossover_rate
        self.mutation_rate   = mutation_rate
        self.min_depth       = min_depth
        self.max_depth       = max_depth
        self.codon_length    = codon_length
        self.tournament_size = tournament_size

        self._const_mean = float(np.mean(y_train))
        self._const_std  = float(np.std(y_train))

        self.mapper     = Mapper(2, 100)
        self.fitness    = Fitness()
        self.initial_population_generator = InitialPopulationGeneration(
            pop_size, min_depth, max_depth, codon_length
        )
        self.genetic_operators = GeneticOperators()

    def _make_constants(self) -> list[float]:
        """Sample N_CONSTANTS values from the training data distribution."""
        return [random.gauss(self._const_mean, self._const_std)
                for _ in range(N_CONSTANTS)]

    def _wrap(self, codons: list[int]) -> dict:
        return {"codons": codons, "constants": self._make_constants()}

    def _decode(self, genome: dict) -> str:
        try:
            expr = self.mapper.map_codons(genome["codons"], genome["constants"])
            return expr
        except Exception:
            return ""

    def population_fitness(self, genome: dict) -> float:
        try:
            expr = self._decode(genome)
            if not expr or not self.mapper.valid_expression(expr):
                return float("inf")
            return self.fitness.evaluate_fitness(expr, self.X_train, self.y_train)
        except Exception:
            return float("inf")

    def tournament_select(self, population: list, scores: list) -> dict:
        contestants = random.sample(range(len(population)), self.tournament_size)
        best = min(contestants, key=lambda i: scores[i])
        return population[best]

    def select_two_parents(self, population, scores):
        p1 = self.tournament_select(population, scores)
        for _ in range(10):
            p2 = self.tournament_select(population, scores)
            if p2["codons"] != p1["codons"]:
                return p1, p2
        return p1, p2


    def _crossover(self, g1: dict, g2: dict) -> tuple[dict, dict]:
        c1, c2 = self.genetic_operators.crossover(
            g1["codons"], g2["codons"], max_len=self.codon_length
        )
        const1 = [random.choice([a, b])
                  for a, b in zip(g1["constants"], g2["constants"])]
        const2 = [random.choice([a, b])
                  for a, b in zip(g1["constants"], g2["constants"])]
        return {"codons": c1, "constants": const1}, \
               {"codons": c2, "constants": const2}

    def _mutate(self, genome: dict) -> dict:
        new_codons    = self.genetic_operators.mutation(genome["codons"])
        new_constants = [
            c + random.gauss(0, self._const_std * 0.1) if random.random() < 0.3 else c
            for c in genome["constants"]
        ]
        return {"codons": new_codons, "constants": new_constants}

    def _diversity_ratio(self, exprs: list[str]) -> float:
        valid = [e for e in exprs if e and "<" not in e]
        if not valid:
            return 0.0
        return len(set(valid)) / len(valid)

    def _random_individual(self) -> dict:
        mapper = Mapper(2, 100)
        for _ in range(30):
            target_ops = random.randint(self.min_depth, self.max_depth)
            method     = random.choice(["grow", "full"])
            codons     = mapper.generate_genome(target_ops, method, self.codon_length)
            expr       = mapper.map_codons(codons)
            if "<" not in expr:
                return self._wrap(codons)
        return self._wrap([random.randint(0, 255) for _ in range(self.codon_length)])

    def run(self):
        raw_pop = self.initial_population_generator.initialize_population()
        population = [self._wrap(codons) for codons in raw_pop]
        print(f"Population initialized with {len(population)} individuals")

        best_genome = None
        best_score  = float("inf")

        for gen in range(self.generations):
            scores = [self.population_fitness(g) for g in population]
            exprs  = [self._decode(g) for g in population]

            best_idx    = min(range(len(scores)), key=lambda i: scores[i])
            best_genome = population[best_idx]
            best_score  = scores[best_idx]
            diversity   = self._diversity_ratio(exprs)

            print(
                f"Generation {gen:3d} | "
                f"Fitness: {best_score:.6f} | "
                f"Diversity: {diversity:.2f} | "
                f"Expression: {exprs[best_idx]}"
            )

            effective_mutation = self.mutation_rate
            if diversity < 0.3:
                effective_mutation = min(1.0, self.mutation_rate * 2.0)

            next_population = [best_genome]

            remaining      = self.pop_size - 1
            n_crossover    = round(remaining * self.crossover_rate)
            if n_crossover % 2 != 0:
                n_crossover -= 1
            n_reproduction = remaining - n_crossover

            children = []
            while len(children) < n_crossover:
                p1, p2 = self.select_two_parents(population, scores)
                c1, c2 = self._crossover(p1, p2)
                children.extend([c1, c2])
            children = children[:n_crossover]

            for _ in range(n_reproduction):
                children.append(self.tournament_select(population, scores).copy())

            n_mutate = round(len(children) * effective_mutation)
            for i in random.sample(range(len(children)), n_mutate):
                children[i] = self._mutate(children[i])

            progress   = gen / max(self.generations - 1, 1)
            min_cap    = max(1, round(0.05 * self.pop_size))
            max_cap    = max(1, round(0.50 * self.pop_size))
            max_copies = round(min_cap + progress * (max_cap - min_cap))

            expr_counts = {}
            for child in children:
                expr  = self._decode(child)
                count = expr_counts.get(expr, 0)
                if count < max_copies:
                    next_population.append(child)
                    expr_counts[expr] = count + 1
                else:
                    r = self._random_individual()
                    r_expr = self._decode(r)
                    next_population.append(r)
                    expr_counts[r_expr] = expr_counts.get(r_expr, 0) + 1

            population = next_population[:self.pop_size]

        best_expr  = self._decode(best_genome)
        test_score = self.fitness.evaluate_fitness(best_expr, self.X_test, self.y_test)
        print(f"\nBest solution: {best_expr}")
        print(f"Train MSE: {best_score:.6f}")
        print(f"Test  MSE: {test_score:.6f}")

        return best_genome, best_expr, best_score, test_score
