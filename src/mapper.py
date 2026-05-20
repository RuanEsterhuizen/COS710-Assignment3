import re

class Mapper:
    def __init__(self, max_wraps:int, max_expansions:int):
        self.grammar = self.load_bnf()
        self.max_wraps = max_wraps
        self.max_expansions = max_expansions

    def load_bnf(self):
        grammar = {}

        with open("grammar.bnf", "r") as f:
            for line in f:
                line = line.strip()

                if not line or "::=" not in line:
                    continue

                lhs, rhs = line.split("::=", 1)
                lhs = lhs.strip()

                productions = [
                    p.strip()
                    for p in rhs.split("|")
                ]

                grammar[lhs] = productions

        return grammar
    
    def map_codons(self, genome:list[int]) -> str:
        NON_TERMINAL_PATTERN = re.compile(r"<[^<>]+>")

        expression = "<expr>" #start symbol
        index = 0
        wraps = 0
        expansions = 0

        while expansions < self.max_expansions:
            non_terminals = NON_TERMINAL_PATTERN.findall(expression)

            if not non_terminals:
                break

            nt = non_terminals[0]

            if nt not in self.grammar:
                raise ValueError(f"Unknown non-terminal: {nt}")

            productions = self.grammar[nt]

            codon = genome[index]
            choice_index = codon % len(productions)

            chosen = productions[choice_index]

            expression = expression.replace(nt, chosen, 1)

            index += 1
            expansions += 1

            if index >= len(genome):
                index = 0
                wraps += 1

                if wraps > self.max_wraps:
                    raise RuntimeError("Exceeded wrapping limit")

        return expression


m = Mapper(2,100)
print(m.grammar)
print(m.map_codons([0, 2, 3, 1]))