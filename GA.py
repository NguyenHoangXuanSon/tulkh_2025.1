import random
import time
import itertools
from collections import defaultdict, deque

INITIAL_POPULATION_SIZE = 10
MAX_POPULATION_SIZE = 50
MAX_GENERATION = 200
STUCK_GENERATION_LIMIT = 50
FIND_NEIGHBOR_TRY = 100
CHANGE_TEAM_TRY = 100
TIME_LIMIT = 10 

def read_input():
    # n tasks, q precedence constraints
    n, q = map(int, input().split())

    Q = []
    for _ in range(q):
        i, j = map(int, input().split())
        Q.append((i-1, j-1))

    d = list(map(int, input().split()))
    m = int(input())
    s = list(map(int, input().split()))

    c = int(input())
    C = {}  # (task, team) -> cost
    task_and_team = defaultdict(list)  # task -> list of teams
    for _ in range(c):
        i, j, cost = map(int, input().split())
        task = i - 1
        team = j - 1
        C[(task, team)] = cost
        if team not in task_and_team[task]:
            task_and_team[task].append(team)

    return n, q, Q, d, m, s, c, C, task_and_team

def nodes_in_cycles(edges, n):
    """Return set of nodes that are part of any directed cycle in edges.
       edges: list of (u,v)
       n: number of tasks (used to initialize nodes)
    """
    graph = defaultdict(list)
    for u, v in edges:
        graph[u].append(v)

    visited = [0] * n  # 0=unseen,1=visiting,2=done
    in_cycle = set()

    def dfs(u, stack):
        visited[u] = 1
        stack.append(u)
        for v in graph[u]:
            if visited[v] == 0:
                dfs(v, stack)
            elif visited[v] == 1:
                # found a back edge -> cycle
                # add cycle nodes from v..end
                try:
                    idx = stack.index(v)
                    in_cycle.update(stack[idx:])
                except ValueError:
                    pass
        stack.pop()
        visited[u] = 2

    for node in range(n):
        if visited[node] == 0:
            dfs(node, [])

    return in_cycle

def propagate_dependent_tasks(initial_set, edges):
    """Given an initial set of nodes to remove, also remove all nodes that (transitively) depend on them."""
    graph = defaultdict(list)  # u -> list of v where (u->v)
    indeg = defaultdict(int)
    for u, v in edges:
        graph[u].append(v)
        indeg[v] += 1

    to_remove = set(initial_set)
    q = deque(initial_set)
    while q:
        u = q.popleft()
        for v in graph.get(u, []):
            if v not in to_remove:
                to_remove.add(v)
                q.append(v)
    return to_remove


def calculate_result(results, duration, Cost):
    """results: list of (task, team, start_time)
       Returns: (task_count, completion_time, cost)
    """
    if results is None:
        return 0, float('inf'), float('inf')
    task_count = len(results)
    completion_time = 0
    cost = 0
    for task, team, start_time in results:
        completion_time = max(completion_time, start_time + duration[task])
        cost += Cost.get((task, team), 10**12)  # huge cost if missing
    return task_count, completion_time, cost

def compare_results(r1, r2, d, C):
    """Return True if r1 is better than r2 according to your lexicographic criteria."""
    if r1 is None:
        return False
    if r2 is None:
        return True
    t1, ct1, cost1 = calculate_result(r1, d, C)
    t2, ct2, cost2 = calculate_result(r2, d, C)
    if t1 != t2:
        return t1 > t2
    if ct1 != ct2:
        return ct1 < ct2
    return cost1 < cost2

def calculate_start_time(pre_results, duration, team_start_time, Q, pre_tasks):
    """
    Given an ordered list pre_results of (task, team) pairs (order = attempt order),
    schedule tasks when their predecessors are completed and the assigned team is available.
    Return list of (task, team, start_time) for scheduled tasks in the order they were scheduled.
    """
    # copy inputs so we don't mutate caller's lists
    todo = list(pre_results)
    scheduled = {}
    results = []
    team_available = team_start_time.copy()
 
    progress = True
    while progress and todo:
        progress = False
        new_todo = []
        for task, team in todo:
            if task in scheduled:
                continue  # already done (duplicate in ordering)
            # check predecessors
            preds = pre_tasks.get(task, [])
            preds_done = True
            preds_complete_time = 0
            for p in preds:
                if p not in scheduled:
                    preds_done = False
                    break
                preds_complete_time = max(preds_complete_time, scheduled[p])
            if not preds_done:
                new_todo.append((task, team))
                continue
            # can schedule now: start at max(team available, preds_complete_time)
            start_time = max(team_available.get(team, 0), preds_complete_time)
            results.append((task, team, start_time))
            completion = start_time + duration[task]
            scheduled[task] = completion
            team_available[team] = completion
            progress = True
        todo = new_todo
    # return list of scheduled tasks (not those left unscheduled)
    return results


def feasible_result(Q, d, s, C, pre_tasks_map, task_and_team_map):
    """
    Create a random (task, team) ordering for all tasks that have at least one team,
    then compute start times. Return scheduled results (may exclude tasks that never become schedulable).
    """
    # available tasks: tasks that have at least one team
    tasks = list(task_and_team_map.keys())
    random.shuffle(tasks)
    pre_results = []
    for t in tasks:
        teams = task_and_team_map[t]
        if not teams:
            continue
        team = random.choice(teams)
        pre_results.append((t, team))
    # team start times s -> dict
    team_start_time = {i: s[i] for i in range(len(s))}
    return calculate_start_time(pre_results, d, team_start_time, Q, pre_tasks_map)


def crossover(parent_1, parent_2, d, s, Q, pre_tasks_map):
    """
    parents are lists of (task, team, start_time).
    We'll extract (task,team) order, do one-point crossover on task order but keep task uniqueness.
    """
    p1 = [(t, tm) for (t, tm, _) in parent_1]
    p2 = [(t, tm) for (t, tm, _) in parent_2]
    # ensure unique tasks in each parent sequence (they should be)
    def make_child(a, b):
        # take first half of a by task, then fill missing tasks in order from b
        half = len(a) // 2
        chosen = []
        chosen_tasks = set()
        for pair in a[:half]:
            if pair[0] not in chosen_tasks:
                chosen.append(pair)
                chosen_tasks.add(pair[0])
        for pair in b:
            if pair[0] not in chosen_tasks:
                chosen.append(pair)
                chosen_tasks.add(pair[0])
        return chosen

    child1_pre = make_child(p1, p2)
    child2_pre = make_child(p2, p1)
    team_start_time = {i: s[i] for i in range(len(s))}
    child1 = calculate_start_time(child1_pre, d, team_start_time, Q, pre_tasks_map)
    child2 = calculate_start_time(child2_pre, d, team_start_time, Q, pre_tasks_map)
    return child1, child2

def mutation(parent, task_and_team_map, d, s, Q, pre_tasks_map):
    """
    Try to swap two positions and/or change the assigned team for one task.
    If no valid neighbor found after tries, return None.
    """
    orig = [(t, tm) for (t, tm, _) in parent]
    if not orig:
        return None
    for _ in range(FIND_NEIGHBOR_TRY):
        pre = orig.copy()
        # swap
        if len(pre) >= 2:
            i, j = random.sample(range(len(pre)), 2)
            pre[i], pre[j] = pre[j], pre[i]
        # change a team's assignment for one random task if possible
        for __ in range(CHANGE_TEAM_TRY):
            idx = random.randrange(len(pre))
            task, old_team = pre[idx]
            possible = task_and_team_map.get(task, []).copy()
            if len(possible) <= 1:
                continue
            possible = [t for t in possible if t != old_team]
            if not possible:
                continue
            new_team = random.choice(possible)
            pre[idx] = (task, new_team)
            break
        team_start_time = {i: s[i] for i in range(len(s))}
        new_result = calculate_start_time(pre, d, team_start_time, Q, pre_tasks_map)
        if new_result:
            return new_result
    return None

def GA(n, Q, d, m, s, C, pre_tasks_map, task_and_team_map):
    start_time_GA = time.time()
    best_result = feasible_result(Q, d, s, C, pre_tasks_map, task_and_team_map)

    population = [best_result]
    # init population
    for _ in range(INITIAL_POPULATION_SIZE - 1):
        population.append(feasible_result(Q, d, s, C, pre_tasks_map, task_and_team_map))
        if time.time() - start_time_GA > TIME_LIMIT:
            break

    stuck_generation = 0
    generation = 0
    while generation < MAX_GENERATION and (time.time() - start_time_GA) < TIME_LIMIT:
        # evaluate and pick top half (by your ordering)
        population = [p for p in population if p is not None]
        population_sorted = sorted(population, key=lambda x: (-calculate_result(x, d, C)[0],
                                                              calculate_result(x, d, C)[1],
                                                              calculate_result(x, d, C)[2]))
        num_best = max(len(population_sorted) // 2, 2)
        best_population = population_sorted[:num_best]

        # crossover
        new_pop = population_sorted[:]  # keep old
        for _ in range(num_best):
            if len(best_population) < 2:
                break
            p1, p2 = random.sample(best_population, 2)
            c1, c2 = crossover(p1, p2, d, s, Q, pre_tasks_map)
            if c1:
                new_pop.append(c1)
            if c2:
                new_pop.append(c2)
            if time.time() - start_time_GA > TIME_LIMIT:
                break

        # mutation
        for _ in range(num_best):
            p = random.choice(best_population)
            mchild = mutation(p, task_and_team_map, d, s, Q, pre_tasks_map)
            if mchild:
                new_pop.append(mchild)
            if time.time() - start_time_GA > TIME_LIMIT:
                break

        population = new_pop

        # update best_result
        pre_best = best_result
        population_with_best = population + [best_result] if best_result else population
        population_with_best = [p for p in population_with_best if p is not None]
        pop_sorted = sorted(population_with_best, key=lambda x: (-calculate_result(x, d, C)[0],
                                                                 calculate_result(x, d, C)[1],
                                                                 calculate_result(x, d, C)[2]))
        if pop_sorted:
            best_result = pop_sorted[0]
        if pre_best == best_result:
            stuck_generation += 1
        else:
            stuck_generation = 0
        if stuck_generation >= STUCK_GENERATION_LIMIT:
            break

        # trim population
        if len(population) > MAX_POPULATION_SIZE:
            population = random.sample(population, INITIAL_POPULATION_SIZE)

        generation += 1

    return best_result

if __name__ == "__main__":
    random.seed(8)
    n, q, Q, d, m, s, c, C, task_and_team = read_input()

    # find cycles and remove tasks in cycles and all dependent tasks
    cycle_nodes = nodes_in_cycles(Q, n)
    remove_set = propagate_dependent_tasks(cycle_nodes, Q)

    # tasks without any team
    tasks_with_teams = set(task_and_team.keys())
    tasks_without_team = set(range(n)) - tasks_with_teams
    remove_set.update(propagate_dependent_tasks(tasks_without_team, Q))

    # build available tasks set and rebuild pre_tasks for those tasks
    available_tasks = [t for t in range(n) if t not in remove_set and t in task_and_team]
    pre_tasks_map = {t: [] for t in available_tasks}
    for u, v in Q:
        if u in available_tasks and v in available_tasks:
            pre_tasks_map[v].append(u)

    # filter C to only available tasks
    C_filtered = {k: v for k, v in C.items() if k[0] in available_tasks}

    # make task_and_team map only for available tasks
    task_and_team_map = {t: task_and_team[t] for t in available_tasks}

    # run GA
    result = GA(n, Q, d, m, s, C_filtered, pre_tasks_map, task_and_team_map)

    # Output
    if result is None:
        print(0)
    else:
        print(len(result))
        for task, team, start_time in result:
            print(task+1, team+1, start_time)
        print("Summary:", calculate_result(result, d, C_filtered))
