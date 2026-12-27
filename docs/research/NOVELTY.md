# Does sensitivity buy better decisions per simulator step?

**Verdict · Proposal only, 27 December 2026.** A broad priority claim for sensitivity-weighted resets, reachable-state branching or optimal intervention timing is untenable. A narrower question remains worth testing. For a frozen quadruped gait with one bounded correction, does spending a fixed simulation budget on histories where **the choice changes the outcome** improve held-out recovery over equally funded active and curriculum baselines?

[Evidence grades and literature matrix](RELATED_WORK.md) · [References](references.bib) · [Prior LiteWorld results](../../README.md)

## What the comparison must distinguish

| Proposed element | Closest prior mechanism | Remaining empirical question |
|---|---|---|
| Restore a state visited by a real simulator prefix | [Local simulator access](https://arxiv.org/abs/2404.15417v2) and [UFLP](https://arxiv.org/abs/2301.12579v2) already revisit observed states, including uncertainty-based selection. [BaRC](https://arxiv.org/abs/1806.06161v2) reasons backwards from goals using approximate dynamics. | Does selecting within the same forward-reached bank improve over random or uncertain prefixes? Report exactly which behavior reached them. |
| Focus on hard but solvable resets | [SFL](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1d0ed12c3fda52f2c241a0cebcf739a6-Abstract-Conference.html), [SGS](https://arxiv.org/abs/2610.12465v1) and [AlphaNIST](https://arxiv.org/abs/2610.13354v1) use intermediate success. [LP-ACRL](https://arxiv.org/abs/2601.17428v1) estimates progress. | Does action dependence add information once baseline risk, time, fault, success and learning progress are controlled? |
| Pay more for consequential decisions | [Karino et al.](https://arxiv.org/abs/2008.11332v2) use action-value variance. [VIPER](https://arxiv.org/abs/1805.08328v2) reweights examples by potential loss. [Rollout sampling](https://arxiv.org/abs/0805.2027v2), pp. 7–8, even allocates new simulations using action gaps and counts. | Does a cheap **pre-query** proxy improve label allocation beyond gap, uncertainty and simple post hoc reweighting? |
| Combine reach frequency, loss and timing | [Gramacy and Ludkovski](https://arxiv.org/abs/1309.3832v2), Eqs. 15–16, weight wrong stop/continue decisions by absolute timing value under the stopped process. They adaptively place simulations near the boundary. [CODA](https://arxiv.org/abs/2612.28610v1), §4.1.1, gives the single-override Bellman comparison explicitly. | Can a history-limited selector estimate the benefit of acting now versus retaining the option, without future observations or privileged fault information? |
| Compare interventions from a common history | [RESCUE](https://arxiv.org/abs/2610.13516v1), [Li](https://arxiv.org/abs/2607.21867v1), [Wang](https://arxiv.org/abs/2612.40820v1) and [LiteWorld](../cc/PAPER.md) all use counterfactual branches. | Does an allocation effect persist in closed loop against strong fixed, frequency-matched, risk and feedback choices? |

The [previous timing experiment](../cda/timing_review.md) found four extra MoE-CTS137 hindsight saves in 32 sustained-force keys by moving one scheduled decision from tick 90 to 82. The force-validation learner averaged −0.35 pp versus frozen control on 48 fresh keys. The [larger campaign](../cda/DECISIONS.md) failed its competitive gate. These findings motivate testing acquisition and timing separately. They supply no positive result for either new method. Reserved sets 109–111 stay closed.

## Three ways a sensitivity claim can fail

**1. The score is a success curriculum in disguise.** At one restored checkpoint let $Y_a$ be a binary endpoint under action $a$ and the frozen tail. For deterministic branches and fixed reference probabilities $w_a$, set $p=\sum_a w_aY_a$. Since $Y_a^2=Y_a$,

$$
\operatorname{Var}_{a\sim w}(Y_a)=p(1-p).
$$

Two independent draws from this action mixture disagree with probability $2p(1-p)$. Thus dispersion, pairwise disagreement and the SFL score on this same mixture yield identical rankings. AlphaNIST's square root also preserves this order, though the sampling probabilities differ. Ordinary SGS estimates success under repeated policy trials on a configuration, which can define a different $p$. Specify the random variable, action weights, grouping and horizon before declaring any distinction.

With stochastic outcomes, writing $Q_a=\mathbb E[Y\mid a,h]$ at observed history $h$ gives $p(1-p)=\operatorname{Var}_a(Q_a)+\mathbb E_a[Q_a(1-Q_a)]$. Only the first term measures variation in conditional means across actions. A single noisy rollout per action confounds the two. A fixed hidden simulator state and the distribution of hidden states consistent with $h$ can also produce very different rankings.

**2. Variation rewards destructive controls.** Consider no-op first and three corrections, all weighted equally.

| Endpoint vector | Success fraction | Variance | Best improvement over no-op |
|---|---:|---:|---:|
| 1, 0, 0, 1 | 0.50 | 0.25 | 0 |
| 0, 0, 0, 1 | 0.25 | 0.1875 | 1 |

The first state teaches harm avoidance. The second has a rescue. High variance alone cannot distinguish these uses. When no-op always fails, variability among equally bad actions may also be large on a continuous surrogate while all miss the binary endpoint. Report saves, induced failures and the original endpoint separately. If the score is instead a local derivative of motion or actuator response, test it against action magnitude, saturation and gait phase. A large mechanical response need not change task success.

**3. The acquisition oracle already spent the budget.** Computing exact spread, action advantage or the best time from every full continuation pays for the labels being selected. With a precomputed archive, hide outcomes behind a query interface and expose only purchased results. This measures retrospective label efficiency. Claim end-to-end simulator savings only when prefix generation, discarded trials, pilot branches, repeats, scoring, fitting and evaluation have all been accounted for. A propensity correction requires known positive sampling support and an explicit target distribution. An independently drawn deployment evaluation is still necessary.

## Timing and information

Let $h_t$ contain only information available by the decision at tick $t$. With one correction left, let $G_t(a,h_t)$ be the expected common-endpoint utility after committing to correction $a$ now and then returning to the frozen gait. Let $C_t(h_t)$ be expected utility after following the base until the next opportunity and then applying the same future decision rule optimally within the allowed information. For a finite schedule, with terminal expiry scored by the unmodified tail,

$$
V_t(h_t)=\max\left\{\max_a G_t(a,h_t),\ C_t(h_t)\right\},\qquad
C_t(h_t)=\mathbb E[V_{t+1}(H_{t+1})\mid h_t,\ \mathrm{wait}].
$$

Use a terminal value for failures before the next probe. The index $t+1$ denotes the next decision. Utilities here include the whole scored outcome, with any necessary past costs represented in the history. The last wait expires unused. Earlier waiting preserves the option to act later. Comparing only to never acting overstates the immediate advantage whenever waiting has positive option value.

This is a finite-schedule specialization of the [stopping](https://www.jmlr.org/papers/v20/18-232.html) and [fallback intervention](https://arxiv.org/abs/2612.28610v1) ideas. A maximization over realized future times and actions uses extra information. Keep it as a hindsight bound on the same realized candidate set. A fixed-length observation window may lose information needed for a Markov recursion. In that case the learned recursion is an approximation. If interventions can recur, a spent-budget state and action-dependent future histories must enter the recursion.

## Minimum comparison that could change the verdict

1. **Fix support.** Split fresh development keys before generating sibling branches. Record behavior, controller memory, past actions, simulation state, disturbance schedule, scoring accumulators and random streams. Check exact no-op replay through the common endpoint. Preserve each branch's own post-action history. Include episodes lost before the earliest probe and track survivor counts by time. A sampled recovery is evidence for one state, action and continuation. Failure of the finite bank cannot certify irrecoverability.
2. **Match information and work.** Start from a common random pilot. Keep the history encoder, learner, candidate bank, recovery definition and optimization budget fixed. Compare uniform, time/fault-stratified, failure-risk, SGS-like intermediate success, uncertainty-only, gap-plus-count and sensitivity-based sampling. Estimate success on prespecified repeated configurations or training strata. Label any grouped approximation explicitly. Use only data available before each purchase. Fit stop-versus-wait targets out of fold by whole key or on disjoint keys. Retain exploration support, log probabilities and charge every pilot and continuation in physics steps and elapsed time.
3. **Isolate the source of value.** Compare uniform collection with sensitivity-weighted fitting against active collection with the same fit loss. Ablate each score factor and shuffle scores within time and severity strata. Compare a fixed probe, the best development-only schedule, a causal trigger and a matched-rate random trigger. Keep direct candidate risk, a fitted constant, random actions at development-matched frequencies and frozen control. Match actuation authority and clipping for any feedback comparator.
4. **Evaluate once per independent episode from the ordinary start.** Compare recovery versus budget on fresh keys with no adaptation to the evaluation outcomes. Pair disturbances across methods. Average over fit seeds within key and resample whole keys, preserving controllers and times together. Report per-controller net recovery, saves, harms, nominal interventions, cost and uncertainty. Repeat acquisition seeds to distinguish a lucky pilot from a stable learning curve. Intervals conditional on fitted policies do not include acquisition variability.
5. **Limit the claim to the winning contrast.** A win over uniform alone supports targeted allocation at that budget. A tie with grouped success or a gap baseline removes evidence for the extra score. A gain only under full-information selection establishes opportunity. A gain only after reweighting establishes a fitting effect. A claim about online timing requires gains beyond the development-selected schedule with the same intervention budget. None of these tests establishes hardware transfer or safety.
