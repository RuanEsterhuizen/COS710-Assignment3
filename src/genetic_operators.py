import random


class GeneticOperators:

    def crossover(self, g1, g2, max_len=None):
        if not g1 or not g2:
            return g1.copy(), g2.copy()

        if max_len is None:
            max_len = max(len(g1), len(g2))

        p1 = random.randint(0, len(g1) - 1)
        p2 = random.randint(0, len(g2) - 1)

        child1 = g1[:p1] + g2[p2:]
        child2 = g2[:p2] + g1[p1:]

        return child1[:max_len], child2[:max_len]

    def mutation(self, genome):
        child = genome.copy()
    
        for i in range(len(child)):
            if random.random() < 0.1:
                child[i] = (child[i] + random.randint(-20, 20)) % 256
    
        return child