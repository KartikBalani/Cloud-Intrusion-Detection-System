import numpy as np


class CrowSearchOptimizer:
    """
    Crow Search Algorithm — a nature-inspired meta-heuristic optimizer.

    Core idea:
      Crows live in a flock. Each crow hides food (a good solution) in a
      secret location (its memory). Crows follow each other to discover
      better hiding spots, but sometimes a crow will notice it's being
      followed and fly to a random location to protect its cache.

    How we apply it to SVM tuning:
      - Each crow's position = [log10(C), log10(gamma)]
      - Fitness = SVM cross-validation accuracy at those parameters
      - After many iterations, the best position found is returned
      - We use log10 scale because C and gamma span many orders of magnitude
    """

    def __init__(self,
                 n_crows       = 20,
                 max_iter      = 50,
                 flight_length = 2.0,
                 aware_prob    = 0.1):
        """
        Parameters
        ----------
        n_crows       : number of crows in the flock (population size)
        max_iter      : how many rounds of movement to run
        flight_length : how far a crow moves toward another's memory (fl)
                        higher = faster convergence, risk of overshooting
        aware_prob    : probability a crow detects it's being followed (AP)
                        higher AP → more exploration (random jumps)
        """
        self.n_crows       = n_crows
        self.max_iter      = max_iter
        self.flight_length = flight_length
        self.aware_prob    = aware_prob

        # Search space boundaries in log10 scale
        # C     : 10^-2 = 0.01  →  10^3  = 1000
        # gamma : 10^-4 = 0.0001 → 10^1 = 10
        self.lower = np.array([-2.0, -4.0])
        self.upper = np.array([ 3.0,  1.0])

        # Results — populated after calling optimize()
        self.best_C       = None
        self.best_gamma   = None
        self.best_accuracy= 0.0
        self.history      = []   # Best fitness at each iteration

    # ----------------------------------------------------------------
    # Main method
    # ----------------------------------------------------------------
    def optimize(self, fitness_function):
        """
        Run the full CSA optimization loop.

        Parameters
        ----------
        fitness_function : callable(C, gamma) → float
            Should return cross-validated accuracy (higher = better).

        Returns
        -------
        best_C, best_gamma : floats (actual values, not log scale)
        """
        print("\n  [CSA] Initializing flock...")

        # ---- STEP A: Initialize crow positions randomly ----
        # Each row is one crow: [log10_C, log10_gamma]
        positions = self._random_positions(self.n_crows)

        # Memory = best position each crow has personally visited
        memory = positions.copy()

        # Evaluate the fitness of every crow's starting position
        print(f"  [CSA] Evaluating initial {self.n_crows} positions...")
        memory_fitness = np.array([
            fitness_function(*self._decode(memory[i]))
            for i in range(self.n_crows)
        ])

        # ---- STEP B: Main iteration loop ----
        for iteration in range(self.max_iter):

            for i in range(self.n_crows):
                # Pick a random crow j to follow toward its best memory
                j = np.random.randint(0, self.n_crows)

                # POSITION UPDATE EQUATION (core of CSA):
                if np.random.rand() >= self.aware_prob:
                    # Crow j did NOT detect crow i following it
                    # → crow i moves toward crow j's remembered best spot
                    random_factor = np.random.rand(2)
                    positions[i] = (
                        positions[i]
                        + random_factor
                        * self.flight_length
                        * (memory[j] - positions[i])
                    )
                else:
                    # Crow j IS aware — crow i jumps to a random position
                    positions[i] = self._random_positions(1)[0]

                # Clamp the new position to stay within the search space
                positions[i] = np.clip(positions[i], self.lower, self.upper)

                # Evaluate fitness at the new position
                C_new, g_new = self._decode(positions[i])
                new_fitness  = fitness_function(C_new, g_new)

                # MEMORY UPDATE: only save if this is better than before
                if new_fitness > memory_fitness[i]:
                    memory[i]          = positions[i].copy()
                    memory_fitness[i]  = new_fitness

            # Track the global best after each iteration
            best_idx = np.argmax(memory_fitness)
            self.history.append(memory_fitness[best_idx])

            # Print progress every 10 iterations
            if (iteration + 1) % 10 == 0 or iteration == 0:
                C_now, g_now = self._decode(memory[best_idx])
                print(f"  [CSA] Iter {iteration+1:3d}/{self.max_iter} | "
                      f"Best accuracy = {memory_fitness[best_idx]:.4f} | "
                      f"C = {C_now:.4f},  gamma = {g_now:.6f}")

        # ---- STEP C: Report the final best solution ----
        best_idx         = np.argmax(memory_fitness)
        self.best_C, self.best_gamma = self._decode(memory[best_idx])
        self.best_accuracy = memory_fitness[best_idx]

        print(f"\n  [CSA] Optimization complete!")
        print(f"        Best C      = {self.best_C:.5f}")
        print(f"        Best gamma  = {self.best_gamma:.7f}")
        print(f"        Best acc.   = {self.best_accuracy:.4f}")

        return self.best_C, self.best_gamma

    # ----------------------------------------------------------------
    # Private helpers
    # ----------------------------------------------------------------
    def _random_positions(self, n):
        """Generate n random positions uniformly within the search space."""
        return self.lower + np.random.rand(n, 2) * (self.upper - self.lower)

    def _decode(self, position):
        """Convert a log10-scale crow position to actual C and gamma values."""
        C     = 10 ** position[0]
        gamma = 10 ** position[1]
        return float(C), float(gamma)
