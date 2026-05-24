import random


class GeneticOperators:

    def crossover(self, g1, g2, max_len=None):
        if not g1 or not g2:
            return g1.copy(), g2.copy()

        if max_len is None:
            max_len = max(len(g1), len(g2))

        len1, len2 = len(g1), len(g2)

        p1a = random.randint(0, len1 - 1)
        p1b = random.randint(p1a, len1 - 1)

        p2a = random.randint(0, len2 - 1)
        p2b = random.randint(p2a, len2 - 1)

        child1 = g1[:p1a] + g2[p2a:p2b] + g1[p1b:]
        child2 = g2[:p2a] + g1[p1a:p1b] + g2[p2b:]

        return child1[:max_len], child2[:max_len]

    def mutation(self, genome):
        child = genome.copy()

        for i in range(len(child)):
            if random.random() < 0.1:
                child[i] = (child[i] + random.randint(-20, 20)) % 256

        return child
