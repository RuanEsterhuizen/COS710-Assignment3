import random
from mapper import Mapper


class InitialPopulationGeneration:
    def __init__(self, pop_size: int, min_depth: int, max_depth: int, codon_length: int):
        self.pop_size = pop_size
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.codon_length = codon_length

    def _random_genome(self) -> list[int]:
        return [random.randint(0, 255) for _ in range(self.codon_length)]

    def _biased_genome(self, mapper: Mapper, depth: int, method: str):
        for _ in range(30):
            codons = mapper.generate_genome(depth, method, self.codon_length)

            expr = mapper.map_codons(codons)

            if "<expr>" in expr:
                continue

            if any(op in expr for op in ["+", "-", "*", "abs", "div", "neg"]):
                return codons

        return None

    def initialize_population(self) -> list[list[int]]:
        population = []
        mapper = Mapper(2, 100)

        for i in range(self.pop_size):

            depth = random.randint(self.min_depth, self.max_depth)
            method = random.choice(["grow", "full"])

            genome = self._biased_genome(mapper, depth, method)

            if genome is None:
                genome = self._random_genome()

            population.append(genome)

        return population