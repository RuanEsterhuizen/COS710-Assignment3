
import random


class GeneticOperators:

    def crossover(genome1:list[int], genome2:list[int]) -> tuple[list[int]]:
        p1_start, p1_end = sorted(random.sample(range(len(genome1))), 2)
        p2_start, p2_end = sorted(random.sample(range(len(genome2))), 2)

        head1 = genome1[:p1_start]
        mid1 = genome1[p1_start:p1_end]
        tail1 = genome1[p1_end:]

        head2 = genome2[:p2_start]
        mid2 = genome2[p2_start:p2_end]
        tail2 = genome2[p2_end:]

        child1 = head1 + mid2 + tail1
        child2 = head2 + mid1 + tail2

        return child1, child2
    
    def mutation(genome:list[int], codon_size: int) -> list[int]:
        i = random.randrange(len(genome))
        child = genome.copy()
        child[i] = random.randint(0,codon_size-1)
        return child