import random

from fitness import Fitness
from genetic_operators import GeneticOperators
from initial_population_generation import InitialPopulationGeneration
from mapper import Mapper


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

        self.mapper = Mapper(2, 100)
        self.fitness = Fitness()
        self.initial_population_generator = InitialPopulationGeneration(
            pop_size, min_depth, max_depth, codon_length
        )
        self.genetic_operators = GeneticOperators()

    def population_fitness(self, genome: list[int]) -> float:
        try:
            expr = self.mapper.map_codons(genome)
            if not self.mapper.valid_expression(expr):
                return float("inf")
            return self.fitness.evaluate_fitness(expr, self.X_train, self.y_train)
        except (RuntimeError, Exception):
            return float("inf")

    def tournament_select(self, population: list, scores: list) -> list[int]:
        contestants = random.sample(range(len(population)), self.tournament_size)
        best = min(contestants, key=lambda i: scores[i])
        return population[best]

    def select_two_parents(self, population: list, scores: list) -> tuple[list[int], list[int]]:
        parent1 = self.tournament_select(population, scores)

        for _ in range(5):
            parent2 = self.tournament_select(population, scores)
            if parent2 is not parent1:
                return parent1, parent2

        return parent1, parent2

    def run(self):
        population = self.initial_population_generator.initialize_population()
        print(f"Population initialized with {len(population)} individuals")

        best_genome = None
        best_score  = float("inf")

        for gen in range(self.generations):
            scores = [self.population_fitness(g) for g in population]

            best_idx    = min(range(len(scores)), key=lambda i: scores[i])
            best_genome = population[best_idx]
            best_score  = scores[best_idx]
            print(
                f"Generation {gen:3d} | "
                f"Fitness: {best_score:.6f} | "
                f"Expression: {self.mapper.map_codons(best_genome)}"
            )

            next_population = [best_genome]  # elitism

            while len(next_population) < self.pop_size:
                parent1, parent2 = self.select_two_parents(population, scores)

                if random.random() < self.crossover_rate:
                    child1, child2 = self.genetic_operators.crossover(
                        parent1, parent2, max_len=self.codon_length
                    )
                else:
                    child1, child2 = parent1.copy(), parent2.copy()

                if random.random() < self.mutation_rate:
                    child1 = self.genetic_operators.mutation(child1)
                if random.random() < self.mutation_rate:
                    child2 = self.genetic_operators.mutation(child2)

                next_population.extend([child1, child2])

            population = next_population[:self.pop_size]

        # Evaluation on test set
        best_expr  = self.mapper.map_codons(best_genome)
        test_score = self.fitness.evaluate_fitness(best_expr, self.X_test, self.y_test)
        print(f"\nBest expression : {best_expr}")
        print(f"Train MSE       : {best_score:.6f}")
        print(f"Test  MSE       : {test_score:.6f}")

        return best_genome, best_expr, best_score, test_score
