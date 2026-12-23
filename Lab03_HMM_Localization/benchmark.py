"""Full acceptance benchmark: five epsilon levels x 400 runs x 40 scans."""
from time import perf_counter
from config import EPS_VALUES, N_RUNS, N_STEPS, DEFAULT_SEED
from experiments import monte_carlo

if __name__ == '__main__':
    start = perf_counter()
    data = monte_carlo(EPS_VALUES, N_RUNS, N_STEPS, DEFAULT_SEED)
    elapsed = perf_counter() - start
    print(f'{len(data)} eps x {N_RUNS} runs x {N_STEPS} scans = {elapsed:.2f} seconds')
    print('eps     error@1 error@40 path_acc@1 path_acc@40')
    for eps, item in data.items():
        print(f'{eps:.2f}    {item["avg_error"][0]:8.3f} '
              f'{item["avg_error"][-1]:8.3f} {item["avg_path_acc"][0]:10.3f} '
              f'{item["avg_path_acc"][-1]:11.3f}')
