import numpy as np 
import matplotlib.pyplot as plt 

# definitions for sim 




def initialise_population(N):
    n_each = N // 3
    agents = np.array([0]*n_each + [1]*n_each + [2]*(N - 2*n_each))
    np.random.shuffle(agents)
    return agents

def make_payoff_matrix(s): 

    return np.array([
        [0, -s, 1],
        [1, 0, -s],
        [-s, 1, 0]
    ])


def get_payoff(agentIDX, agents, payoffMatrix):

    myStrat = agents[agentIDX]
    totalPayoff = 0 

    for i, opponentStrategy in enumerate(agents):
        if i == agentIDX:
            continue 
        totalPayoff += payoffMatrix[myStrat][opponentStrategy]

    
    return totalPayoff

def timestep(agents, payoffMatrix, w, N, s):

    i, j = np.random.choice(N, size = 2, replace = False)

    payoffA = get_payoff(i, agents, payoffMatrix)
    payoffB = get_payoff(j, agents, payoffMatrix)

    piMax = (N - 1) * (1 + s)

    p = 0.5 + w * (payoffA - payoffB) / (2* 4 * piMax)

    if np.random.random() < p:
        agents[j] = agents[i]


    return agents 

def run_simulation(N, s, w, timesteps):

    agents = initialise_population(N)
    payoffMatrix = make_payoff_matrix(s) 

    R = [] 
    P = [] 

    for t in range(timesteps):
        agents = timestep(agents, payoffMatrix, w, N, s) 

        R.append(np.sum(agents == 0))
        P.append(np.sum(agents == 1))


    return R, P

def plot_timeseries(R, P, s, w, timesteps, N):
    S = [N - R[t] - P[t] for t in range(timesteps)]
    t = range(timesteps)
    
    plt.figure(figsize=(10, 4))
    plt.plot(t, R, color='blue', label='Rock')
    plt.plot(t, P, color='red', label='Paper')
    plt.plot(t, S, color='green', label='Scissors')
    plt.xlabel('Time')
    plt.ylabel('Number of agents')
    plt.title(f'Population over time (s={s}, w={w})')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'timeseries_s{s}_w{w}.png')
    plt.show()


def plot_phase_plane(R, P, s, w, N):
    plt.figure(figsize=(6, 6))
    plt.plot(R, P, color='purple', linewidth=0.5, alpha=0.7)
    plt.scatter(R[0], P[0], color='green', zorder=5, label='Start')
    plt.scatter(R[-1], P[-1], color='red', zorder=5, label='End')
    plt.xlabel('Rock')
    plt.ylabel('Paper')
    plt.title(f'Phase plane trajectory (s={s}, w={w})')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'phaseplane_s{s}_w{w}.png')
    plt.show()


def main(): 
    N = 100
    timesteps = 5000

    sValues = [0.5, 1.0, 1.5]
    wValues = [0.01, 0.1, 0.5]

    for s in sValues:
        for w in wValues:
            print(f"Running simulation with s={s}, w={w}...")
            R, P = run_simulation(N, s, w, timesteps)

            S = N - R[-1] - P[-1]
            print(f"  Final counts → R: {R[-1]}, P: {P[-1]}, S: {S}")

            plot_timeseries(R, P, s, w, timesteps, N)
            plot_phase_plane(R, P, s, w, N)

if __name__ == "__main__":
    main()
