
import random


class GeneticOperators:

    def crossover(parent1:list[int], parent2:list[int]) -> tuple[list[int]]:
        p1_start, p1_end = sorted(random.sample(range(len(parent1))), 2)
        p2_start, p2_end = sorted(random.sample(range(len(parent2))), 2)

        head1 = parent1[:p1_start]
        mid1 = parent1[p1_start:p1_end]
        tail1 = parent1[p1_end:]

        head2 = parent2[:p2_start]
        mid2 = parent2[p2_start:p2_end]
        tail2 = parent2[p2_end:]

        child1 = head1 + mid2 + tail1
        child2 = head2 + mid1 + tail2
    
        return child1, child2