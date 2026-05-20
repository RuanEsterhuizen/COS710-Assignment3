import re

import random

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
    
    def valid_expression(self, expr:str) -> bool:
        try:
            e = re.sub(r'x\[\d+\]', '1.0', expr)
            e = re.sub(r'(\S+)\s*div\s*(\S+)', r'div(\1,\2)', e)
            compile(e, "<string>", "eval")
            return True
        except SyntaxError:
            return False
        
    def unmod(self, k, n, codon_size):
        max_mult = (codon_size - 1 - k) // n
        multiplier = random.randint(0, max_mult)
        return k + n * multiplier
    
    def generate_genome(self, depth, method, codon_length=100, codon_size=256):
        NON_TERMINAL_PATTERN = re.compile(r"<[^<>]+>")
        expression = "<expr>"
        choices = []

        for _ in range(self.max_expansions):
            non_terminals = NON_TERMINAL_PATTERN.findall(expression)
            if not non_terminals:
                break

            nt = non_terminals[0]
            productions = self.grammar[nt]
            n = len(productions)

            terminal_only = [p for p in productions if not NON_TERMINAL_PATTERN.search(p)]
            must_terminate = depth <= 0 and terminal_only

            if must_terminate:
                chosen = random.choice(terminal_only)
            elif method == "full":
                recursive = [p for p in productions if NON_TERMINAL_PATTERN.search(p)]
                chosen = random.choice(recursive if recursive else productions)
            else:  # grow
                chosen = random.choice(productions)

            k = productions.index(chosen)
            choices.append((k, n))
            expression = expression.replace(nt, chosen, 1)
            depth -= 1

        codons = [self.unmod(k, n, codon_size) for k, n in choices]
        while len(codons) < codon_length:
            codons.append(random.randint(0, codon_size - 1))

        return codons