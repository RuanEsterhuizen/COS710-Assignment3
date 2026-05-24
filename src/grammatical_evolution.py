import random
import re
import numpy as np

from fitness import Fitness
from genetic_operators import GeneticOperators
from initial_population_generation import InitialPopulationGeneration
from mapper import Mapper

N_CONSTANTS = 10

_TOKEN_RE = re.compile(r'x\[\d+\]|C\[\d+\]|[-+]?\d+\.?\d*|[+\-*/(),]|abs|neg|div')


def _tokenise(expr: str) -> list[str]:
    return _TOKEN_RE.findall(expr)


def similarity_index(expr1: str, expr2: str, max_tokens: int = 50) -> float:
    t1 = _tokenise(expr1)[:max_tokens]
    t2 = _tokenise(expr2)[:max_tokens]
    n  = max(len(t1), len(t2))
    if n == 0:
        return 0.0
    matches = sum(a == b for a, b in zip(t1, t2))
    return matches / n


class GrammaticalEvolution:
    def __init__(self, X_train, y_train, X_test, y_test,
                 pop_size, generations, crossover_rate, mutation_rate,
                 min_depth, max_depth, codon_length, tournament_size,
                 patience, similarity_threshold):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test  = X_test
        self.y_test  = y_test

        self.pop_size            = pop_size
        self.generations         = generations
        self.crossover_rate      = crossover_rate
        self.mutation_rate       = mutation_rate
        self.min_depth           = min_depth
        self.max_depth           = max_depth
        self.codon_length        = codon_length
        self.tournament_size     = tournament_size
        self.patience    = patience
        self.similarity_threshold = similarity_threshold

        self.mapper     = Mapper(2, 100)
        self.fitness    = Fitness()
        self.initial_population_generator = InitialPopulationGeneration(
            pop_size, min_depth, max_depth, codon_length
        )
        self.genetic_operators = GeneticOperators()

    def _make_constants(self) -> list[float]:
        return [random.uniform(-1.0, 1.0) for _ in range(N_CONSTANTS)]

    def _wrap(self, codons: list[int]) -> dict:
        return {"codons": codons, "constants": self._make_constants()}

    def _decode(self, genome: dict) -> str:
        try:
            return self.mapper.map_codons(genome["codons"], genome["constants"])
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
        return population[min(contestants, key=lambda i: scores[i])]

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
        const1 = [random.choice([a, b]) for a, b in zip(g1["constants"], g2["constants"])]
        const2 = [random.choice([a, b]) for a, b in zip(g1["constants"], g2["constants"])]
        return {"codons": c1, "constants": const1}, {"codons": c2, "constants": const2}

    def _mutate(self, genome: dict) -> dict:
        return {"codons":    self.genetic_operators.mutation(genome["codons"]),
                "constants": genome["constants"]}

    def _diversity_ratio(self, exprs: list[str]) -> float:
        valid = [e for e in exprs if e and "<" not in e]
        return len(set(valid)) / len(valid) if valid else 0.0

    def _random_individual(self) -> dict:
        mapper = Mapper(2, 100)
        for _ in range(30):
            codons = mapper.generate_genome(
                random.randint(self.min_depth, self.max_depth),
                random.choice(["grow", "full"]),
                self.codon_length
            )
            if "<" not in mapper.map_codons(codons):
                return self._wrap(codons)
        return self._wrap([random.randint(0, 255) for _ in range(self.codon_length)])

    def _too_similar_to_explored(self, expr: str, explored_solutions: list[str]) -> bool:
        return any(
            similarity_index(expr, taboo) >= self.similarity_threshold
            for taboo in explored_solutions
        )

    def run(self):
        population = [self._wrap(c)
                      for c in self.initial_population_generator.initialize_population()]
        print(f"Population initialized with {len(population)} individuals")

        best_genome      = None
        best_score       = float("inf")
        best_expr        = ""
        stagnation_count = 0
        explored_solutions: list[str] = []

        for gen in range(self.generations):
            scores = [self.population_fitness(g) for g in population]
            exprs  = [self._decode(g) for g in population]

            best_idx      = min(range(len(scores)), key=lambda i: scores[i])
            gen_best_score = scores[best_idx]
            gen_best_expr  = exprs[best_idx]

            if gen_best_score < best_score:
                best_score       = gen_best_score
                best_genome      = population[best_idx]
                best_expr        = gen_best_expr
                stagnation_count = 0
            else:
                stagnation_count += 1

            print(
                f"Generation: {gen+1} | "
                f"Average MSE: {best_score:.6f} | "
                f"Solution: {best_expr}"
            )

            if stagnation_count >= self.patience:
                if best_expr and best_expr not in explored_solutions:
                    explored_solutions.append(best_expr)
                    print(f"Stagnation detected at generation {gen}")
                stagnation_count = 0 
            next_population = [best_genome]

            remaining = self.pop_size - 1
            n_crossover = round(remaining * self.crossover_rate)
            if n_crossover % 2 != 0:
                n_crossover -= 1
            n_reproduction = remaining - n_crossover

            children = []
            while len(children) < n_crossover:
                c1, c2 = self._crossover(*self.select_two_parents(population, scores))
                children.extend([c1, c2])
            children = children[:n_crossover]

            for _ in range(n_reproduction):
                children.append(self.tournament_select(population, scores).copy())

            n_mutate = round(len(children) * self.mutation_rate)
            for i in random.sample(range(len(children)), n_mutate):
                children[i] = self._mutate(children[i])

            progress   = gen / max(self.generations - 1, 1)
            max_copies = round(0.05 * self.pop_size + progress * 0.45 * self.pop_size)

            expr_counts = {}
            for child in children:
                expr  = self._decode(child)
                count = expr_counts.get(expr, 0)

                too_similar = (explored_solutions and
                               self._too_similar_to_explored(expr, explored_solutions))

                if count < max_copies and not too_similar:
                    next_population.append(child)
                    expr_counts[expr] = count + 1
                else:
                    r      = self._random_individual()
                    r_expr = self._decode(r)
                    next_population.append(r)
                    expr_counts[r_expr] = expr_counts.get(r_expr, 0) + 1

            population = next_population[:self.pop_size]

        test_score = self.fitness.evaluate_fitness(best_expr, self.X_test, self.y_test)
        print(f"\nBest expression: {best_expr}")
        print(f"Train MSE: {best_score:.6f}")
        print(f"Test MSE: {test_score:.6f}")

        return best_genome, best_expr, best_score, test_score
