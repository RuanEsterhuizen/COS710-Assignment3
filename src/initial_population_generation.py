
import random

from mapper import Mapper


class InitialPopulationGeneration:
    def __init__(self, pop_size:int, min_depth:int, max_depth:int, codon_length:int):
        self.pop_size = pop_size
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.codon_length = codon_length

    def initialize_population(self) -> list[list[int]]:
        population = []

        mapper = Mapper(2, 100)

        for i in range(self.pop_size):
            depth = self.min_depth + (i % (self.max_depth - self.min_depth + 1))
            method = "full" if i < self.pop_size // 2 else "grow"

            for _ in range(50):
                try:
                    codons = mapper.generate_genome(depth, method, self.codon_length)
                    expr = mapper.map_codons(codons)
                    if mapper.valid_expression(expr):
                        population.append(codons)
                        break
                except RuntimeError:
                    continue

        return population
