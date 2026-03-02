# Import libraries 
import math
import random
import statistics
import matplotlib.pyplot as plt

# Implementation of initialisation based on designed psuedocode inspired by Algorithm 2
def initialise(m, n, lower_bounds, upper_bounds, f):
    
    # m = number of points population to generate
    # n = number of dimensions for each point
    # lower_bounds = list/array of lower bound values for each dimension
    # upper_bounds = list/array of upper bound values for each dimension
    # f = objective function that computes the "fitness" or "cost" for each point
    
    population = [] # list to hold points (each point is a list of coordinates)
    values = [] # list to hold f(x) for each point
    
    # Sample m random points within the bounds
    for i in range(m):
        pt = []
        for k in range(n):
            # Generate random initialisation 
            pt.append(lower_bounds[k] + random.random()*(upper_bounds[k]-lower_bounds[k]))
        population.append(pt)
        # Evaluate initial fitness
        values.append(f(pt))
        # Identify best initial solution
    best_val = min(values)
    best_idx = values.index(best_val)
    return population, values, best_idx, best_val


# Implementation of local search based on designed psuedocode inspired by Algorithm 3
def local_search(population, values, LSITER, delta, lower_bounds, upper_bounds, f):
    
    # population = list of points
    # values = list of objective values for those points
    # LSITER = number of attempts for local improvement
    # delta = fraction used to calculate step_length
    # lower_bounds, upper_bounds = boundary constraints for each dimension
    # f = objective function
    
    m = len(population)
    n = len(population[0])
    # Calculate adaptive step size based on problem domain
    max_range = max(upper_bounds[d] - lower_bounds[d] for d in range(n))
    step_len = delta * max_range # Scale step by problem size
    
    for i in range(m):
        improved = False
        # Coordinate neighborhood search
        for k in range(n):
            rand_factor = random.random() # Random direction selector
            for b in range(LSITER):
                trial = population[i][:] # Copy current solution
                if random.random() > 0.5:   # Random directional movement
                    trial[k] += rand_factor * step_len # Move positive direction
                    if trial[k] > upper_bounds[k]: 
                        trial[k] = upper_bounds[k]
                else:
                    # Move negative direction
                    trial[k] -= rand_factor * step_len
                    if trial[k] < lower_bounds[k]:
                        trial[k] = lower_bounds[k]
            
                # Evaluate new position
                ftrial = f(trial)
                if ftrial < values[i]:
                    population[i] = trial
                    values[i] = ftrial
                    improved = True
                    break # Stop search on improvement
            if improved:
                break # Move to next particle
    
    # Update best value after local search
    best_val = min(values)
    best_idx = values.index(best_val)
    return population, values, best_idx, best_val


# Implementation of force calculation based on designed psuedocode inspired by Algorithm 4

def calcF(population, values):
    # population = list of points (each point is a solution)
    # values = f(x) for each point
    
    m = len(population)
    if m == 0:
        return []
    n = len(population[0])
    
    # Find best solution for charge 
    best_val = min(values)
    denom = sum((v - best_val) for v in values)
    
    # Calculate charges
    charges = [0.0]*m
    for i in range(m):
        if denom != 0:
            charges[i] = math.exp(-n*(values[i] - best_val)/denom) # Charges equation
        else:
            charges[i] = 1.0
    
    # Initialise force vectors
    forces = [[0.0]*n for _ in range(m)]
    
    # Calculate pairwise forces
    for i in range(m):
        for j in range(m):
            if i == j: # Skip self-interaction
                continue
            # Distance vector between particles
            diff = [population[j][d] - population[i][d] for d in range(n)]
            dist_sq = sum(dd*dd for dd in diff)
            if dist_sq == 0: # Avoid division by zero
                continue
            
            # Force magnitude 
            infl = (charges[i]*charges[j]) / dist_sq
            
            # Attraction/repulsion decision
            if values[j] < values[i]:
                # Attraction: move towards better solutions
                for d in range(n):
                    forces[i][d] += diff[d] * infl
            else:
               # Repulsion: move away from worse solutions
                for d in range(n):
                    forces[i][d] -= diff[d] * infl
    return forces

# Implementation of population movement based on designed psuedocode inspired by Algorithm 5

def move(population, forces, best_idx, lower_bounds, upper_bounds):
    
    # population = list of points
    # forces = list of force vectors for each point
    # best_index = index of best solution in the population
    # lower_bounds, upper_bounds = boundary constraints
    
    m = len(population)
    n = len(population[0])
    for i in range(m):
        if i == best_idx:
            continue
        
        # Random step size 
        lam = random.random()
        # Force magnitude normalization
        normF = math.sqrt(sum(ff*ff for ff in forces[i]))
        if normF == 0:
            continue
        # Dimension-wise movement calculation
        for d in range(n):
            unit = forces[i][d] / normF
            # Calculate maximum feasible movement
            if unit > 0:
                dist_up = upper_bounds[d] - population[i][d]
                population[i][d] += lam*unit*dist_up
            else:
                dist_low = population[i][d] - lower_bounds[d]
                population[i][d] += lam*unit*dist_low
            
            # Enforce boundary constraints
            if population[i][d] < lower_bounds[d]:
                population[i][d] = lower_bounds[d]
            elif population[i][d] > upper_bounds[d]:
                population[i][d] = upper_bounds[d]
    return population

# Implementation of core EMF function based on designed psuedocode inspired by Algorithm 1

def EMF(
    m, n, lower_bounds, upper_bounds, MAXITER, LSITER, delta, f, 
    # m = population
    # n = dimension
    # lower_bounds, upper_bounds = boundary constraints
    # MAXITER = maximum iteration 
    # LSITER = local search iteration
    # delta = fraction used to calculate step_length
    # f = objective function
    
    snapshot_interval=10,
    known_opt_pos=None,   
    known_opt_cost=None,   
):
   
    # Store population snapshots for visualisation
    if n == 2:
        # Store a list of snapshots: (population_copy, best_idx, iteration_number)
        snapshots = []
        
        population, values, best_idx, best_val = initialise(m, n, lower_bounds, upper_bounds, f)
        snapshots.append(( [p[:] for p in population], best_idx, 0 ))
        
        # Main optimisation loop
        iteration = 1
        while iteration <= MAXITER:
            # Global and local search cycle
            population, values, best_idx, best_val = local_search(population, values, LSITER, delta, lower_bounds, upper_bounds, f)
            # Force calculation
            forces = calcF(population, values)
            # Population movement
            population = move(population, forces, best_idx, lower_bounds, upper_bounds)
            
            # Snapshot collection for visualization
            if iteration % snapshot_interval == 0 or iteration == MAXITER:
                pop_copy= [p[:] for p in population]
                snapshots.append((pop_copy, best_idx, iteration))
            iteration += 1
        
        # Final best value evaluation
        best_final = float('inf')
        best_idx2 = None
        for i in range(len(population)):
            values[i] = f(population[i])
            if values[i] < best_final:
                best_final = values[i]
                best_idx2 = i
        
        return best_final, population[best_idx2], snapshots
    
    else:
        # Track best values per iteration
        best_each_iter = []
        
        population, values, best_idx, best_val = initialise(m,n,lower_bounds,upper_bounds,f)
        best_each_iter.append(best_val)
        
        iteration = 1
        while iteration <= MAXITER:
            population, values, best_idx, best_val = local_search(population, values, LSITER, delta, lower_bounds, upper_bounds,f)
            forces = calcF(population, values)
            population = move(population, forces, best_idx, lower_bounds, upper_bounds)
            
            # Track convergence progress
            curr_best = min(values)
            best_each_iter.append(curr_best)
            iteration += 1
        
        # Final best solution
        best_final = float('inf')
        best_idx2 = None
        for i in range(len(population)):
            values[i] = f(population[i])
            if values[i] < best_final:
                best_final = values[i]
                best_idx2 = i
        
        return best_final, population[best_idx2], best_each_iter



# Benchmark Test Functions

def f1_rosenbrock(x):
    return sum(100.0*(x[i+1] - x[i]**2)**2 + (x[i] - 1.0)**2
               for i in range(len(x)-1))

def f2_ackley(x):
    d = len(x)
    sum_sq = sum(xi*xi for xi in x)
    sum_cos = sum(math.cos(2.0*math.pi*xi) for xi in x)
    return -20.0*math.exp(-0.2*math.sqrt(sum_sq/d)) - math.exp(sum_cos/d) + 20.0 + math.e

def f3_rastrigin(x):
    return sum((xi**2) - 10.0*math.cos(2.0*math.pi*xi) + 10.0 for xi in x)

def f4_griewank(x):
    s = sum(xi*xi for xi in x)/4000.0
    p = 1.0
    for i, xi in enumerate(x, 1):
        p *= math.cos(xi / math.sqrt(i))
    return s - p + 1.0

def f5_weierstrass(x, a=0.5, b=3.0, kmax=20):
    d = len(x)
    total = 0.0
    for xi in x:
        inner = sum((a**k)*math.cos(2.0*math.pi*(b**k)*(xi+0.5)) for k in range(kmax+1))
        total += inner
    second = sum((a**k)*math.cos(math.pi*(b**k)) for k in range(kmax+1))
    return total - d*second

def f6_schwefel(x):
    return -sum(xi*math.sin(math.sqrt(abs(xi))) for xi in x)

def f7_shifted_sphere(x, shift=0.0, f_bias=-450.0):
    return sum((xi - shift)**2 for xi in x) + f_bias

def f8_shifted_schwefel12(x, shift=0.0, f_bias=-450.0):
    total = 0.0
    for i in range(len(x)):
        total += sum((x[j]-shift)**2 for j in range(i+1))
    return total + f_bias

def f9_shifted_rosenbrock(x, shift=0.0, f_bias=390.0):
    val = 0.0
    for i in range(len(x)-1):
        xi = x[i] - shift
        xn = x[i+1] - shift
        val += 100.0*(xn - xi**2)**2 + (xi - 1.0)**2
    return val + f_bias

def f10_shifted_rastrigin(x, shift=0.0, f_bias=-330.0):
    val = 0.0
    for xi in x:
        diff = xi - shift
        val += diff*diff - 10.0*math.cos(2.0*math.pi*diff) + 10.0
    return val + f_bias

def f11_step(x):
    return sum((math.floor(xi+0.5))**2 for xi in x)

def f12_penalized2(x):
    def u(t, a, k, m):
        if t > a:
            return k*((t-a)**m)
        elif t < -a:
            return k*((-t-a)**m)
        return 0.0
    d = len(x)
    total = (math.sin(3.0*math.pi*x[0]))**2
    for i in range(d-1):
        total += ((x[i]-1.0)**2)*(1.0 + (math.sin(3.0*math.pi*x[i+1]))**2)
    total += ((x[-1]-1.0)**2)*(1.0 + (math.sin(2.0*math.pi*x[-1]))**2)
    total *= 0.1
    for xi in x:
        total += u(xi, 10, 100, 4)
    return total

def f13_alpine(x):
    return sum(abs(xi*math.sin(xi) + 0.1*xi) for xi in x)


FUNCTIONS = [
    {
        "name": "F1_Rosenbrock",
        "fn": f1_rosenbrock,
        "dim": 2,
        "lb": -2.048,
        "ub": 2.048,
        "known_opt_pos": (1.0, 1.0),
        "known_opt_cost": 0.0
    },
    {
        "name": "F2_Ackley",
        "fn": f2_ackley,
        "dim": 2,
        "lb": -32.768,
        "ub": 32.768,
        "known_opt_pos": (0.0, 0.0),
        "known_opt_cost": 0.0
    },
    {
        "name": "F3_Rastrigin",
        "fn": f3_rastrigin,
        "dim": 2,
        "lb": -5.12,
        "ub": 5.12,
        "known_opt_pos": (0.0, 0.0),
        "known_opt_cost": 0.0
    },
    {
        "name": "F4_Griewank",
        "fn": f4_griewank,
        "dim": 2,
        "lb": -600.0,
        "ub": 600.0,
        "known_opt_pos": (0.0, 0.0),
        "known_opt_cost": 0.0
    },
    {
        "name": "F5_Weierstrass",
        "fn": f5_weierstrass,
        "dim": 2,
        "lb": -2.0,
        "ub": 2.0,
        "known_opt_pos": None,
        "known_opt_cost": None
    },
    {
        "name": "F6_Schwefel226",
        "fn": f6_schwefel,
        "dim": 2,
        "lb": -500.0,
        "ub": 500.0,
        "known_opt_pos": (420.9687, 420.9687),
        "known_opt_cost": -837.9655
    },
    {
        "name": "F7_ShiftedSphere",
        "fn": f7_shifted_sphere,
        "dim": 2,
        "lb": -100.0,
        "ub": 100.0,
        "known_opt_pos": None,
        "known_opt_cost": None
    },
    {
        "name": "F8_ShiftedSchwefel12",
        "fn": f8_shifted_schwefel12,
        "dim": 2,
        "lb": -100.0,
        "ub": 100.0,
        "known_opt_pos": None,
        "known_opt_cost": None
    },
    {
        "name": "F9_ShiftedRosenbrock",
        "fn": f9_shifted_rosenbrock,
        "dim": 2,
        "lb": -100.0,
        "ub": 100.0,
        "known_opt_pos": None,
        "known_opt_cost": 390.0
    },
    {
        "name": "F10_ShiftedRastrigin",
        "fn": f10_shifted_rastrigin,
        "dim": 2,
        "lb": -5.0,
        "ub": 5.0,
        "known_opt_pos": (0.0, 0.0),
        "known_opt_cost": -330.0
    },
    {
        "name": "F11_Step",
        "fn": f11_step,
        "dim": 2,
        "lb": -100.0,
        "ub": 100.0,
        "known_opt_pos": None,
        "known_opt_cost": 0.0
    },
    {
        "name": "F12_Penalized2",
        "fn": f12_penalized2,
        "dim": 2,
        "lb": -50.0,
        "ub": 50.0,
        "known_opt_pos": None,
        "known_opt_cost": None
    },
    {
        "name": "F13_Alpine",
        "fn": f13_alpine,
        "dim": 2,
        "lb": -10.0,
        "ub": 10.0,
        "known_opt_pos": (0.0, 0.0),
        "known_opt_cost": 0.0
    }
]



# Run each benchmark function and plot algorithm behaviour at different iterations

def run_and_plot_all():
    
  # Algorithm Parameters
    m = 20
    MAXITER = 60
    LSITER = 0 # To disable local search, set as 0
    delta = 0.15
    num_runs = 10
    
    results = []
    # Test benchmark functions
    for info in FUNCTIONS:
        fname = info["name"]
        fdim = info["dim"]
        fcall = info["fn"]
        lb_arr = [info["lb"]]*fdim
        ub_arr = [info["ub"]]*fdim
        known_pos = info["known_opt_pos"]
        known_cost = info["known_opt_cost"]
        
        # Defined number of runs
        run_vals = []
        for r in range(num_runs):
            try:
                best_val, best_pt, _ = EMF(m, fdim, lb_arr, ub_arr,
                                          MAXITER, LSITER, delta, fcall)
                run_vals.append(best_val)
            except NotImplementedError:
                run_vals.append(float('nan'))
        
        if all(math.isnan(rv) for rv in run_vals):
            avg_evals = 0
            avg_fx = float('nan')
            best_fx = float('nan')
        else:
            avg_fx = statistics.mean(run_vals)
            best_fx = min(run_vals)
            # approximate eval count ignoring local_search detail:
            avg_evals = m*(1+MAXITER)
        
        results.append({
            "Function": fname,
            "Avg evals": avg_evals,
            "Avg f(x)": avg_fx,
            "Best f(x)": best_fx,
            "Known opt": known_cost
        })
        
        
    # Display 2D scatter plots with iterations for each benchmark function
        try:
            final_val, final_pt, snapshot_data = EMF(
                m, fdim, lb_arr, ub_arr,
                MAXITER, LSITER, delta, fcall,
                snapshot_interval=10,
                known_opt_pos=known_pos,
                known_opt_cost=known_cost
            )
            
            if fdim == 2 and isinstance(snapshot_data, list):
                # snapshot_data list of (population, best_idx, iteration)
                for (pop_snap, b_idx, iter_label) in snapshot_data:
                    best_xy = pop_snap[b_idx]
                    
                    xs = [p[0] for p in pop_snap]
                    ys = [p[1] for p in pop_snap]
                    
                    plt.figure(figsize=(6,6))
                    plt.scatter(xs, ys, c='blue', edgecolors='k', label="Population")
                    plt.scatter(best_xy[0], best_xy[1],
                                c='magenta', s=120, marker='D',
                                edgecolors='black', label="Best point")
                    if known_pos is not None:
                        plt.scatter(known_pos[0], known_pos[1],
                                    c='red', s=120, marker='*',
                                    edgecolors='black', label="Global optimum")
                    
                    plt.title(f"{fname}: Iter={iter_label}")
                    plt.xlim(info["lb"], info["ub"])
                    plt.ylim(info["lb"], info["ub"])
                    plt.xlabel("x1")
                    plt.ylabel("x2")
                    plt.grid(True)
                    plt.legend()
                    plt.tight_layout()
                    plt.show()
            
        except NotImplementedError:
            pass
    
    # Print final table
    print("\nFINAL SUMMARY TABLE")
    print("-"*70)
    print("{:16s} {:>10s} {:>12s} {:>12s} {:>12s}".format(
        "Function", "AvgEvals", "Avg f(x)", "Best f(x)", "KnownOpt"
    ))
    
    # Return N/A if no known optimum
    def fmt_known_opt(val):
        if val is None:
            return "N/A"
        else:
            return f"{val:.4f}"
        
    # Results table formatting
    for row in results:
        known_str = fmt_known_opt(row["Known opt"])
        print("{:16s} {:10.0f} {:12.4f} {:12.4f} {:>12s}".format(
            row["Function"],
            row["Avg evals"],
            row["Avg f(x)"],
            row["Best f(x)"],
            known_str
        ))

if __name__=="__main__":
    run_and_plot_all()
