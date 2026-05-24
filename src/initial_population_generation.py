import random
from mapper import Mapper


class InitialPopulationGeneration:
    def __init__(self, pop_size: int, min_depth: int, max_depth: int, codon_length: int):
        self.pop_size     = pop_size
        self.min_ops      = 2           # no pure-variable individuals
        self.max_ops      = max_depth   # reuse max_depth as operator budget ceiling
        self.codon_length = codon_length

    def initialize_population(self) -> list[list[int]]:
        mapper   = Mapper(2, 100)
        levels   = list(range(self.min_ops, self.max_ops + 1))
        methods  = ["grow", "full"]
        bucket   = max(1, self.pop_size // (len(levels) * len(methods)))

        population = []
        for target_ops in levels:
            for method in methods:
                for _ in range(bucket):
                    genome = self._make_individual(mapper, target_ops, method)
                    population.append(genome)

        while len(population) < self.pop_size:
            target_ops = random.randint(self.min_ops, self.max_ops)
            method     = random.choice(methods)
            population.append(self._make_individual(mapper, target_ops, method))

        return population[:self.pop_size]

    def _make_individual(self, mapper: Mapper, target_ops: int, method: str) -> list[int]:
        import re
        _OP_RE = re.compile(r'[\+\-\*]|(?:abs|neg|div)\(')
        for _ in range(20):
            genome = mapper.generate_genome(target_ops, method, self.codon_length)
            expr   = mapper.map_codons(genome)
            if "<" not in expr and len(_OP_RE.findall(expr)) >= self.min_ops:
                return genome
        for _ in range(50):
            genome = mapper.generate_genome(target_ops, "full", self.codon_length)
            expr   = mapper.map_codons(genome)
            if "<" not in expr and len(_OP_RE.findall(expr)) >= self.min_ops:
                return genome
        return mapper.generate_genome(target_ops, "full", self.codon_length)
