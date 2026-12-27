# When should a frozen gait spend its one correction?

**Design note at `9862e7a`.** A robot may benefit from seeing eight more
ticks even if every late rescue was also feasible earlier. It needs to
*choose* the rescue. Measure the benefit of observing those ticks while
holding the execution time fixed, then compare it with the physical cost of
delaying execution. [Statistics and pilot](STATISTICS.md) gives testable
contrasts. This is a proposed experiment. The [closed campaign](../cda/DECISIONS.md)
and its reserved splits 109–111 stay unchanged.

## A finite-horizon stopping POMDP

Draw one scenario from a specified target law. A key fixes exogenous
variation shared across methods and both controllers. At a control boundary
let the hidden state include time, physical integration state, contact and
actuator parameters, external disturbance state, actor memory, last executed
action, correction budget, failure flag and the accumulators needed for
scoring. Augment with any latent variables needed to generate future noise.
A simulator snapshot is a training instrument. The policy sees only the
authorized observation and action history, public clock and, if declared,
controller identity. It cannot query the scenario key, onset, force,
post-decision observations or counterfactual rewards.

Write $\mathcal F_i$ for this information through opportunity $t_i$ and
$b_i$ for the conditional law of the hidden state. Along a wait, propagate
$b_i$ under the unmodified actor to $t_{i+1}$, then condition on the newly
observed path. In kernel notation, for wait dynamics and observations
$K_i(dx',do\mid x)$, the next belief is the conditional distribution of
$x'$ given $o$ under $\int b_i(dx)K_i(dx',do\mid x)$. This includes
failure before the next decision. Time and remaining budget are public.
The simulator enforces the terminal mask outside the selector. The model
receives no preview of whether a later probe will be live. This defines a
partially observable Markov decision process (POMDP).
A finite sensor window is generally an approximation to this belief.
In particular the two [ten-frame inputs](../../src/liteworld/cc/sim.py)
at 82 and 90 overlap by two frames. Retain the earlier window and append
the eight new frames for a nested-information comparison. Replacing the
first window with the second can *lose* information.

Use a fixed finite bank $A$ with $0$ meaning **retire**, i.e. commit to
the native gait through the endpoint. A nonzero choice starts one bounded
maneuver immediately, consumes the budget and hands back to the same frozen
actor with memory updated on the executed history. **Wait** keeps the
option alive and applies no edit. Define $Y_i(a)$ on the unedited prefix
as endpoint reward after committing to $a$ at $t_i$, including any action
charge exactly once. For recovery use binary sustained success with zero
charge. For a secondary utility use [the simulator score](../../src/liteworld/cc/sim.py)
including its 0.02 per-edit charge. After failure force retirement and
score the actual prescribed tail. For success its value is zero. Define
unavailable late choices to execute retirement on those paths. Consequently
$Y_i(0)=Y_j(0)$ pathwise for all probes on the same unedited trajectory.
A separate cost $k_i\ge0$ in reward units prices waiting for one more
observation, if applicable. Physical degradation already in $Y$ must not
be charged twice.

With $E_i$ conditional on $\mathcal F_i$ on that trajectory, set

$$
Q_i(a)=E_i Y_i(a),\qquad S_i=\max_{a\in A}Q_i(a),\qquad
V_m=S_m,\qquad V_i=\max\{S_i,\ E_i V_{i+1}-k_i\}.
$$

Here $k_i$ is known now or the conditional expected incremental cost.
On failed paths remove the wait option. The recursion follows by partitioning
policies by their first decision. A stopping rule gets at most $S_i$ now,
a waiting rule gets at most the conditional optimal tail less cost, and
measurable finite maximizers attain both by backward induction. Prefer
retirement, then bank order on action ties and stop on a stop/wait tie.
The first stop is a stopping time. Equivalently subtract
$B_i=E_iY_i(0)$ everywhere and regress gains relative to no-op. The tower
property gives $E_i B_{i+1}=B_i$, so waiting compares with *future optimal
gain*, even when current abstention has zero gain. This equivalence requires
the same continuation and retained information. Under binary success
and the same conditioning, maximizing expected paired gain, maximizing
success and minimizing failure give the same population ranking. A
learned difference can come from estimation, calibration or thresholds.

More than one edit changes the problem. After each edit propagate to the
next allowed decision under that edit, update budget, memory and belief,
and evaluate the continuation **there**. A table of single edits on frozen
prefixes identifies the one-stop problem. It lacks the later histories
needed for that extension.

## Isolate the value of the observation

At a live penultimate probe $i$, let $j=i+1$ be the last probe. Compare
committing now to an action *for later execution* with choosing it after
seeing the new signal. Both use the identical late roll-in, failure
fallback, feedback implementation and action set. Define

$$
M_a=E_jY_j(a),\quad L_i=\max_a E_i Y_j(a),\quad
I_i=E_i\max_a M_a-L_i,\quad D_i=S_i-L_i.
$$

$D_i$ is the signed loss of acting later with the same information.
It can be negative if a later pulse is better aligned. With
$C_i=E_iV_j-k_i$, add and subtract $L_i$ to obtain

$$
C_i-S_i=I_i-D_i-k_i,\qquad V_i-S_i=[I_i-D_i-k_i]_+ .
$$

Thus net indifference occurs exactly at $I_i=D_i+k_i$. A positive
information value can coexist with strictly optimal immediate action.
For earlier stages add $E_i(V_j-S_j)$ to the right side inside the
positive part and to the continuation difference. This extra option
value vanishes exactly when further waiting offers no strict improvement
almost surely conditional on the current history.

**Proof and equality.** Choose any current maximizer $a_0$ of $E_iY_j(a)$.
By nested information and the tower property,

$$
I_i=E_i[\max_a M_a-M_{a_0}]\ge0.
$$

Equality holds iff a common late maximizer, chosen using current information,
is optimal almost surely given the current history. Necessity follows
because the integrand is nonnegative and sufficiency by substitution.
In equality every current maximizer works up to null sets. Ties can change
the reported action without creating value. Different posteriors, high
prediction accuracy or lower entropy alone prove nothing about strictness.
For an unchanged decision problem with a pure observation cost $k$ the
net gain from mandatory sensing is $I_i-k$, zero iff $I_i=k$. Optional
sensing gains zero whenever $I_i\le k$. With just retire and one correction,
let $g=E_j[Y_j(1)-Y_j(0)]$. Then
$I_i=E_i(\max(g,0))-\max(E_i g,0)$.
It is strictly positive precisely when both strict signs occur with
positive conditional probability.

For a different comparison, a gate choosing between two **fixed causal**
experts with conditional net values $s,c$ gains
$E\max(s,c)-\max(Es,Ec)=(E|s-c|-|E(s-c)|)/2$ over the best constant
route. This follows from the formula for the maximum of two numbers.
Equality to zero means one weakly dominates almost surely. An imperfect
gate loses exactly $E[|s-c|\,1\{\text{wrong route}\}]$ relative to this
best observable gate. The sign of a *realized* branch difference can be
a noisy label. Use the conditional mean difference, with mistakes near a
tie costing less.

**Hindsight ceiling.** At the late clock,
$0\le I_i\le E_i\max_a Y_j(a)-L_i$ by another conditional maximum
inequality. The upper bound is tight iff a late-information choice is a
realized maximizer almost surely. Maximizing over both time and action on
each simulator key is still more privileged. With zero waiting cost it
bounds attainable success for this bank. Its excess over the best
*fixed-clock hindsight* can be zero even with valuable information.

For example, suppose two equiprobable hidden directions require opposite
actions. No-op fails. At either clock the correct action succeeds and the
other fails. Only the late observation reveals direction. Both hindsight
maxima are one, $S_i=L_i=1/2$ and $I_i=1/2$. Now let a fraction $p$ fail
independently during the wait. Then $L_i=I_i=(1-p)/2$, $D_i=p/2$ and the
advantage of waiting is $1/2-p-k_i$. Dropping failed waits would hide the
sign reversal. Conversely, a perfect direction sensor has zero decision
value if the same action works for both directions.

## Learning a continuation and bounding regret

Fit late actions on training keys. On **different** keys execute that
frozen late rule on the unedited late history and look up its realized
reward, including forced failures. Regress this reward less wait cost
(or the paired difference from an early rule) on **early** information.
Split by whole key or cross-fit all nuisance steps, including normalization
and threshold selection. Refit only as prespecified. An out-of-fold target
evaluates the corresponding trained tail, potentially weaker than a refit.
Using $\max_a Y_j(a)$ trains a clairvoyant continuation. Maximizing noisy
fitted scores on the same labels can also bias the target upward.
[The pilot](STATISTICS.md) freezes the experts before training the gate.

Two useful error statements clarify the scope.

1. If $\widehat Q_i$ approximates **optimal** decision values including
   wait with pointwise maximum absolute error $e_i(h)$, a greedy decision
   loses at most $2e_i(h)$ in optimal action value. Insert both estimates
   between the true optimum and the chosen value, and use estimated
   optimality. Expanding the remaining regret only on waits gives
   $V_1^*-V_1^{\hat\pi}\le 2E_{\hat\pi}\sum_{i\ \mathrm{reached}}e_i(H_i)$
   after averaging initial histories. Gaps strictly above $2e_i$ cannot
   be reversed. Uniform error $\epsilon$ yields $2m\epsilon$. Violation
   of history sufficiency or estimation on unsupported roll-ins can make
   the errors large.
2. For a two-clock rule with a **frozen greedy** late expert, suppose early
   stop scores and its actual continuation score have error at most
   $\epsilon_1$ and late action scores have error at most $\epsilon_2$.
   Replacing the optimal late policy by the expert reduces the early
   maximum by at most $2\epsilon_2$ by the same greedy argument and
   monotonicity of max. Early selection then costs at most
   $2\epsilon_1$. For a gate between frozen experts add the experts'
   approximation loss separately. A scalar contrast estimate $\hat d$
   for $d=c-s$ incurs routing regret at most $E|\hat d-d|$, since a
   wrong sign implies $|d|\le|\hat d-d|$.

These are performance comparisons under the stated reward and observations.
A margin, safety filter or coverage constraint can change the comparator.
A bound versus a filtered class gives no unrestricted safety guarantee.

## Relation to prior work

| Starting point | Consequence for this test |
| --- | --- |
| [Kaelbling, Littman & Cassandra, POMDPs](https://www.sciencedirect.com/science/article/abs/pii/S000437029800023X) and [Longstaff & Schwartz, least-squares continuation](https://people.math.ethz.ch/~hjfurrer/teaching/LongstaffSchwartzAmericanOptionsLeastSquareMonteCarlo.pdf) | Belief-state control and simulation regression for stopping are established. Here exercise selects a feedback maneuver with delayed, partially observed consequences. |
| [Expected value of sample information](https://www.degruyterbrill.com/document/doi/10.1515/em-2021-0012/html) and [early time-series classification](https://arxiv.org/abs/2005.09945) | Information and delay cost already trade off in decision theory. Here delaying the same command changes its physical payoff. A fixed delay penalty alone misses $D_i$. |
| [Hoque et al., ThriftyDAgger](https://arxiv.org/abs/2109.08273) | Risk and novelty can gate scarce interventions. Compare to a risk trigger with the same opportunity budget. High failure risk need not predict a beneficial edit. |
| [LiteWorld timing audit](../cda/timing_review.md) and [earlier recovery study](../recovery/PAPER.md) | Timing, branch acquisition and abstention already have local precedents. The open question is whether learned waiting beats both fixed clocks and a competitive causal selector at equal cost. |

No priority claim follows from the recursion, inequality or learning recipe.
A positive result would concern the declared simulation, information set,
actuator limits, bank, clocks and continuation.
