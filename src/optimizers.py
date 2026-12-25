"""Optimizers over genomes in [0, 1]^n: ask() returns a population, tell() its fitness and the archive of search.py."""
import numpy as np

SIGMA0 = 0.3  # initial step size around the unperturbed genome (0.5, ..., 0.5)


class CMAES:
    """CMA-ES with diagonal covariance (hundreds of genes, few hundred evaluations) on max_i f_i / threshold_i."""

    def __init__(self, n_genes: int, pop_size: int, thresholds: np.ndarray):
        import cma
        self.thresholds = thresholds
        np.random.uniform(size=n_genes)  # unused, keeps the random stream of the published results
        self.es = cma.CMAEvolutionStrategy([0.5] * n_genes, SIGMA0, {
            "bounds": [0, 1], "popsize": pop_size, "CMA_diagonal": True, "verbose": -9, "seed": np.random.randint(1, 2**31 - 1)})

    def ask(self) -> np.ndarray:
        self.genomes = np.asarray(self.es.ask())
        return self.genomes

    def tell(self, fitness: np.ndarray, archive: list) -> None:
        self.es.tell(list(self.genomes), (fitness * (1.0 / self.thresholds)).max(axis=1).tolist())


class RandomSearch:
    """Ablation control: samples the initial distribution of CMA-ES in every generation and never adapts it."""

    def __init__(self, n_genes: int, pop_size: int, thresholds: np.ndarray):
        self.shape = (pop_size, n_genes)
        np.random.uniform(size=n_genes)  # unused, keeps the random stream of the published results

    def ask(self) -> np.ndarray:
        return np.random.normal(0.5, SIGMA0, size=self.shape).clip(0, 1)

    def tell(self, fitness: np.ndarray, archive: list) -> None:
        pass


class NSGA2:
    """NSGA-II (pymoo) for the waveform baseline and as an ablation. The archive joins the survival selection.

    initial: first population; default: the initial distribution of CMA-ES."""

    def __init__(self, n_genes: int, pop_size: int, thresholds: np.ndarray, initial: np.ndarray = None):
        from pymoo.algorithms.moo.nsga2 import NSGA2 as PymooNSGA2
        from pymoo.core.problem import Problem
        from pymoo.core.termination import NoTermination
        if initial is None:
            initial = np.random.normal(0.5, SIGMA0, size=(pop_size, n_genes)).clip(0, 1)
        self.algorithm = PymooNSGA2(pop_size=pop_size, sampling=initial)
        self.algorithm.setup(Problem(n_var=n_genes, n_obj=len(thresholds), xl=0, xu=1), termination=NoTermination(),
                             seed=np.random.randint(2**31 - 1))

    def ask(self) -> np.ndarray:
        self.population = self.algorithm.ask()
        return self.population.get("X").clip(0, 1)

    def tell(self, fitness: np.ndarray, archive: list) -> None:
        from pymoo.core.population import Population
        self.population.set("F", fitness)
        elite = Population.new(X=np.array([c.genome for c in archive]), F=np.array([c.fitness for c in archive]))
        self.algorithm.tell(infills=Population.merge(self.population, elite))
