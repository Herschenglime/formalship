# Methods

How the planners work, and where they go beyond the course this project was written for (EEL 5934,
*Formal Methods in Robotics & AI*, University of Florida, Fall 2026).

The first part is the course's pipeline. The numbered sections cover everything we added or changed:
what the course does, what we do, why it is valid, and where it is tested. "B&K" is the course
textbook, Baier & Katoen, *Principles of Model Checking* (MIT Press, 2008).

## The course's pipeline

The mission is `(¬bad) U done`. *Bad* means hitting a mine, being captured, being overloaded or being
stranded without fuel. *Done* means every cargo is delivered and the ship is home.

| Step | What it computes | Lecture | Code |
|---|---|---|---|
| Product MDP | States (cell, fuel, cargo status, enemy cells). The cargo status is the state of the mission's automaton | 15 | `ProductMDP` |
| Win(G ¬bad) | States from which failure can be avoided forever | 15 | `invariance_region` |
| Attr(F) | States from which the mission succeeds with probability 1, by the nested fixed point over APre(X, Y) | 13 | `almost_sure_attractor` |
| MaxSat | Outside Attr(F): the policy with the highest probability of success | 14 | `maxsat` |
| Softmax, min-fuel | Inside Attr(F): the least fuel, using only actions that keep success certain | 15 | `softmax_policy`, `min_fuel_policy` |
| Switching policy | The inside policy in Attr(F), the MaxSat policy outside | 14 | `switching_policy` |

Sections 1 to 6 extend this pipeline. Sections 7 to 9 cover hidden threats, starting from the belief
MDP of Lecture 17.

## 1. MaxSat: breaking ties by progress

**Course.** Solve the reduced MDP without discounting and act greedily on its value.

**Ours.** Among the actions with the best value, pick one that can move a step closer to Attr(F),
where distance is measured using best-valued actions only.

**Why.** An action can have the best value and still never reach the target. Waiting is the usual
example: its value equals the state's own value. The proof of B&K Lemma 10.102 (pp. 852–853) builds an
optimal policy the same way, choosing at distance *n* an optimal action that can lead to distance
*n* − 1.

**Effect.** With a 15-unit tank, where success cannot be guaranteed, a plain greedy choice never
finished a mission. With the tie-break, simulated success matches the predicted 98.4%.

**Code and tests.** `solvers.maxsat`; `tests/test_product.py::TestMaxSat`.

## 2. Softmax: a temperature limit

**Course.** Replace the maximum by a log-sum-exp at temperature τ over the safe actions, without
discounting.

**Ours.** The same, with the reward equal to minus the fuel spent. The solver raises an error if it
does not converge, and `softmax_tau_bound` gives a temperature below which it always does.

**Why.** The softmax adds a bonus of at most τ ln|A_safe(s)| per step, and every step costs at least
one unit of fuel. If the bonus is always smaller than the cost, a policy that never finishes has value
−∞, which is the condition under which undiscounted problems like this converge (Bertsekas and
Tsitsiklis, "An analysis of stochastic shortest path problems", *Mathematics of Operations Research*
16(3), 1991). With 5 actions the limit is 1/ln 5 ≈ 0.62. Above it, looping forever can look profitable.
The limit is sufficient, not necessary.

**Code and tests.** `solvers.softmax_policy`, `solvers.softmax_tau_bound`;
`tests/test_product.py::TestSoftmax`.

## 3. Stopping early when only a threshold matters

**Course.** Run value iteration until it converges.

**Ours.** To answer "is the best probability at least *x*?", stop as soon as the current value reaches
*x*. Only the map generator uses this, to accept or reject maps. Reported values always come from the
full computation.

**Why.** Started from 0, the values only increase, and they converge to the true probability from
below (B&K p. 854). So every intermediate value is a lower bound.

**Code and tests.** `solvers.reaches_floor`; `tests/test_course_examples.py`.

## 4. Attr(F), computed incrementally

**Course.** Each round evaluates APre over all states.

**Ours.** Each round looks only at the predecessors of the states added in the previous round. The
course's version is kept as `almost_sure_attractor_reference`.

**Why.** Within one outer pass Y is fixed, so the set of actions that surely stay in Y is fixed too. A
state that was not added in the previous round has no such action leading into the states added before
it. It can only be added now because of an edge into the newest states. So both versions add the same
states in every round, and give the same Attr(F), ranks and policy. B&K Algorithm 45 (pp. 859–860) also
works from predecessor lists.

**Effect.** On the default map with two 3×3 patrol zones (308,674 states), 42.6 s became 1.95 s.

**Code and tests.** `solvers.almost_sure_attractor`; `tests/test_attractor.py`.

## 5. Factored product MDP

**Course.** List every reachable product state and store its transitions.

**Ours.** `FactoredProductMDP` stores one matrix for the ship (cell, fuel, cargo), one small matrix per
enemy, and which combinations mean capture. The solvers only multiply by the transition matrix, and
that product is computed from the parts.

**Why.** Given the action, the ship and each enemy move independently. The probability of a joint move
is therefore the product of the separate probabilities. Whether the result is a failure, a success or
an ordinary state depends only on where everything ends up. On the states of the explicit product, the
two agree exactly. The factored version also contains some states that can never be reached, so its
state counts are larger.

**Effect.** On the same map, building takes 0.2 s instead of 71 s, and stores 35 thousand entries
instead of 19 million. This is what makes 16×16 maps with two patrols practical.

**Code and tests.** `mdp/factored.py`; `tests/test_factored.py`.

## 6. Choosing home after solving

**Course.** The map fixes the initial state and the goal.

**Ours.** The map generator picks the home port last, so that the mission can be guaranteed. It first
solves one MDP in which every candidate is a home, then solves exactly only for the candidates that
win there.

**Why.** A policy that surely wins with home *h* also wins when more cells count as home: every move it
makes is still available, and its goal is still a goal. So a candidate that loses the combined problem
loses its own. The reverse is not true, which is why the exact solve is needed.

**Code and tests.** `mapgen._choose_home`;
`tests/test_factored.py::test_union_attractor_contains_every_winning_start`.

## 7. Hidden threats: an exact belief

The radar problem is a POMDP: the ship does not see the threats. It can spend fuel and a step to scan
the 5×5 square around it, and a scan finds each threat in range with probability 0.85.

**Course.** Update the belief with Bayes' rule after every step: predict, then correct.

**Ours, for patrolling enemies.** Each enemy's patrol area is known and its position in it is hidden.
One filter per enemy holds the chance of every position. It predicts with the enemy's movement and
corrects with the scan, and with the fact that the ship was not captured. This is the course's update,
applied to each enemy separately, which is exact because they move independently. Patrol areas may not
overlap, so a report can always be matched to one enemy.

**Ours, for mines and still enemies.** The ship knows how many there are. They can be in any water cell
that is not a port or a patrol area. Each cell has a weight, starting at 1:

- a scan that covers the cell and finds nothing multiplies its weight by the chance of a miss, 0.15;
- a detection makes the cell certain;
- surviving in a cell sets the weight of a mine there to 0, and of an enemy anywhere in capture range.

Complete layouts are drawn with probability proportional to the product of their cells' weights.

**Why.** Every layout starts equally likely and these threats do not move, so the probability of a
layout is proportional to the probability of everything seen so far given that layout. Scan reports are
independent between cells, so that is a product with one factor per cell. A dynamic program over the
cells draws sets of a fixed size from this distribution exactly.

**Code and tests.** `pomcp/belief.py`; `tests/test_pomcp.py::TestBelief` compares it with Bayes' rule
worked out by hand and with a full enumeration, and `TestPatrols` compares it with where the enemies
really were over 150 missions.

## 8. One hidden patrol: solving the belief MDP

**Course.** A POMDP is an MDP whose state is the belief. Solving it exactly is intractable in general,
because beliefs are continuous (Lecture 17).

**Ours.** With one hidden patrol and everything else known, the problem is small enough to solve almost
exactly. A state is the ship's cell, fuel and cargo, and the chance of the enemy being in each of its
patrol cells. We store values for beliefs in steps of 1/8, interpolate in between, and run value
iteration. With a 5-cell patrol that is 495 beliefs for each of about 4,700 ship states.

**Objective.** Finishing after *t* steps is worth 0.99^*t*, and losing the ship is worth 0. Nothing else
is rewarded. Choices are limited to actions that keep the known part in Win(G ¬bad), so the ship never
runs out of fuel, overloads or hits a mine. **There is no rule for scanning.** It is chosen where the
information improves what comes next.

**Why it can be trusted.** The value of a POMDP is convex in the belief, so interpolating between
stored beliefs can only overestimate it. The computed value is therefore an upper bound on what any
policy can achieve (Lovejoy, "Computationally Feasible Bounds for Partially Observed Markov Decision
Processes", *Operations Research* 39(1), 1991). Simulating the policy gives what it actually achieves.
When the two agree, the policy is close to optimal.

**Limits.**

- **Size.** The grid grows quickly with every hidden thing. A second patrol of 4 cells would multiply it
  by 165.
- **The grid has to be fine enough for the discount.** The discount says how much the ship values time,
  and so how much risk it accepts to finish sooner. If the grid is too coarse, the overestimate between
  stored beliefs makes waiting look better than it is, and the ship stalls. The gap between bound and
  simulation shows when this happens. We use 0.99 and steps of 1/8. 1,000 missions each:

  | Discount | Belief steps | Completed | Simulated value | Upper bound |
  |---|---|---|---|---|
  | 0.99 | 1/4 | 12% (70% ran out of time) | 0.040 | 0.273 |
  | **0.99** | **1/8** | **70%** | **0.263** | **0.261** |
  | 0.99 | 1/12 | 70% | 0.264 | 0.257 |
  | 0.98 | 1/8 | 65% | 0.101 | 0.100 |
  | 0.995 | 1/8 | 59% (16% ran out of time) | 0.344 | 0.439 |
  | 0.995 | 1/12 | 75% | 0.437 | 0.429 |

  A simulated value slightly above the bound is sampling error. A more patient ship completes more
  missions, so 70% is the best for this discount, not the most any policy could complete.

**Code and tests.** `belief_mdp/`; `tests/test_belief_mdp.py` checks the belief update against the
separate one used by POMCP, the values against the Bellman equation worked out from the rules, and the
bound against simulation.

## 9. Threats hidden anywhere: POMCP

When mines and enemies can be anywhere, there are billions of possible layouts, and no grid can hold
the belief. We sample instead. The planner is POMCP (Silver and Veness, "Monte-Carlo Planning in Large
POMDPs", NeurIPS 2010), which Lecture 17 lists as a way to scale up.

Before every step, it simulates the mission 400 times, up to 30 steps ahead. Each simulation draws the
threats from the belief. The results are kept in a tree, which branches on each action and on what the
radar reports. The ship then takes the action with the best average result. With enough simulations,
this approaches the best policy for its reward, up to that horizon.

**Choosing actions in a simulation.** Inside the tree, the planner has to balance trying what has worked
so far against trying actions it knows little about. It uses UCT (Upper Confidence bounds applied to
Trees), which picks the action with the highest

&nbsp;&nbsp;&nbsp;&nbsp;Q(a) + c · √(ln N / N(a))

Q(a) is the average result of action *a* so far, N(a) is how often it was tried, and N is the number of
visits to this point in the tree. The second term is large for actions that were rarely tried, so every
action gets a chance, and most simulations go to the promising ones. The constant *c* sets how much to
explore. Once a simulation leaves the tree, a simple rule picks the actions (see Guidance).

**Reward.** Rewards are discounted by 0.95 per step.

| Event | Reward |
|---|---|
| Finishing the mission | +300 |
| Captured, on a mine, or overloaded | −100 |
| Stranded | −80 |
| Each pickup | +25 |
| Each delivery | +50 |
| Every step | −1 |
| Each unit of fuel used by a move or a wait | −0.08 |
| Each unit of fuel used by a scan | −0.35 |
| Waiting, unless it adds fuel | −2.5 |

Silver and Veness choose rewards the same way: their Pac-Man gets −1 per step, +10 per food pellet and
−100 for dying. We set the exploration constant *c* to 100, on the scale of these rewards, as they
recommend.

**Guidance.** They also add domain knowledge, which they call preferred actions, and report results
with and without it. So do we (`--no-guidance`). Ours has two parts:

- simulated missions head for the next port, and scan 12% of the time, instead of acting at random;
- each move closer to finishing the mission earns 10, and each move away costs 10. This depends only on the moves left, so going
  back and forth earns nothing. It can still change which policy is best.

**Rules.** These limit the actions the planner may choose:

- **Fuel.** Only actions that leave enough fuel to reach a refuel port if every move is rough. On a
  known map this is Win(G ¬stranded) from the course, used as a shield. Here it is not a guarantee,
  because a newly found mine can cut off the way to that port. If no action qualifies, the rule is
  dropped for that step.
- **Known threats.** Found mines and the capture range of found still enemies are never entered,
  because the mission would surely end there. Detected patrols are not blocked: they move on.
- **Scans.** At most 3 from the same cell. This is our own limit.

Unlike the fully observable planner, this one offers **no guarantee**. Almost-sure winning in a POMDP
needs other methods, such as Junges, Jansen and Seshia, "Enforcing Almost-Sure Reachability in POMDPs"
(arXiv 2007.00085).

**Where it falls short.** With still threats, what the ship learns stays true, so "keep going and avoid
what you have found" is nearly always right, and rough estimates are enough. With patrols, the ship has
to time its crossings. Crossing now and waiting a step often have almost the same value, and the noise
of sampling is larger than the difference. Without guidance, the search never finished a mission at this
budget.

**Code and tests.** `pomcp/planner.py`, `pomcp/simulate.py`; `tests/test_pomcp.py`.
