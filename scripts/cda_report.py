"""Typeset the adjudicated authority, timing, and learning outcomes."""

import argparse
import json
import math
from pathlib import Path

LIBRARIES = ("fixed", "shaped", "duration")
NAMES = ("Existing bank", "Add shaped", "Add long")


def data(directory, name):
    path = directory / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def rate(x):
    return f"{0.0 if abs(x) < 0.00005 else 100 * x:+.2f}"


def headroom(gates):
    cts, moe = (gates["controllers"][name] for name in ("cts", "moe"))
    lines = [
        r"\subsection{Paired authority on capped actors}",
        r"\begin{table}[h]\centering\small\setlength{\tabcolsep}{4pt}",
        r"\caption{Full-horizon oracle gain in percentage points. Brackets give the paired lower 95\% bound.}",
        r"\begin{tabular}{lrr}\toprule Bank & CTS100 & MoE-CTS137 \\ \midrule",
    ]
    for name, bank in zip(NAMES, LIBRARIES):
        a, b = (d["libraries"][bank] for d in (cts, moe))
        measures = " & ".join(f"{rate(x['gain'])} [{rate(x['lower95'])}]" for x in (a, b))
        lines.append(f"{name} & {measures}" + r" \\")
    lines.extend(
        [
            r"\bottomrule\end{tabular}\end{table}",
            r"\begin{figure*}[t]\centering\includegraphics[width=.93\textwidth]{figures/cda_authority.pdf}",
            r"\caption{Full-horizon hindsight recovery gains on split 103 with a common, capped "
            r"actuation interface. Each family includes 64 keys per actor. The longer bank contains "
            r"the original options and the short proportional additions.}\end{figure*}",
        ]
    )
    primary = ""
    for label, d in (("CTS100", cts), ("MoE-CTS137", moe)):
        families = ", ".join(d["discriminative_families"])
        detail = f"met discrimination on {families}" if families else "had no discriminative family"
        lines.append(
            f"{label} achieved {100 * d['preflight']:.1f}"
            + r"\% nominal recovery and "
            + detail
            + "."
        )
    if gates["qualified_libraries"]:
        bank = gates["qualified_libraries"][0]
        lines.append(f"The {bank} bank was the first to meet the prespecified authority gate.")
        primary = "One or more banks passed the paired authority gate."
    else:
        lines.append(
            "No bank passed the full paired authority gate. The fresh-data training "
            "and final splits remained unopened."
        )
        primary = "No bank passed the full independent opportunity gate."
    return lines, primary


def timing(timings):
    lines = [r"\subsection{Timing under sustained force}"]
    for tag, name in (("cts", "CTS100"), ("moe", "MoE-CTS137")):
        row = timings[tag]
        early, late = row["saves"]
        change = row["early_vs_late"]
        discordant = early + late - 2 * row["both"]
        least = min(early, late) - row["both"]
        p = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(least + 1)) / 2**discordant)
        lines.append(
            f"On 32 fresh sustained-force keys, {name} had {early} hindsight saves at tick 82 "
            f"and {late} at tick 90, with {row['both']} shared saves. Moving the probe earlier "
            f"changed recovery by {rate(change['mean'])} points "
            f"[{rate(change['lo'])}, {rate(change['hi'])}], with {discordant} discordant keys "
            f"(exact paired $p={p:.3g}$)."
        )
    return lines


def early_force(result):
    effects = result["effects"]
    d = effects["paired"]["recovery"]["pooled"]
    risk = effects["paired_vs_risk"]["pooled"]
    frequency = effects["paired_vs_frequency"]["pooled"]
    return [
        r"\subsection{Targeted early-force selection}",
        "Across three CPU training seeds on disjoint force-only panels, paired success changed "
        f"recovery versus frozen by {rate(d['mean'])} points [{rate(d['lo'])}, {rate(d['hi'])}]. "
        f"The difference versus candidate risk was {rate(risk['mean'])} points "
        f"[{rate(risk['lo'])}, {rate(risk['hi'])}]. Against the frequency control it was "
        f"{rate(frequency['mean'])} points [{rate(frequency['lo'])}, {rate(frequency['hi'])}]. "
        "The scope is one scheduled probe on fresh sustained-push validation keys.",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("paper", type=Path)
    args = parser.parse_args()
    gates = data(args.results, "authority_gates")
    timings = data(args.results, "timing")
    pilot = data(args.results, "pilot")
    early = data(args.results, "early_force")
    residual = data(args.results, "residual_rl")
    if not gates or not timings:
        raise ValueError("The adjudicated authority and timing results are required")
    sections, abstract = headroom(gates)
    sections += timing(timings)
    if early:
        sections += early_force(early)
    if residual:
        effect = residual["force"]["success"]["pooled"]
        comparison = data(args.results, "residual_vs_paired")["pooled"]
        sections.append(
            "A zero-initialized two-axis continuous residual trained by episodic policy gradient "
            f"changed recovery by {rate(effect['mean'])} points "
            f"[{rate(effect['lo'])}, {rate(effect['hi'])}] versus frozen and "
            f"{rate(comparison['mean'])} points [{rate(comparison['lo'])}, {rate(comparison['hi'])}] "
            "versus paired success on the same force validation keys. The residual uses a different "
            "action space and fewer simulated steps. Its 24 force and one nominal interventions "
            "were counted across three fits."
        )
    if pilot:
        verdict = pilot["validation_gate"]
        label = verdict["candidate"]
        if label:
            d = pilot["effects"]["validation"][label]["success"]["pooled"]
            text = f"The frozen validation contrast was {rate(d['mean'])} pp [{rate(d['lo'])}, {rate(d['hi'])}]."
        else:
            text = "No paired candidate met the nominal screening rule on selection keys."
        sections += [r"\subsection{Three-fit learning pilot}", text]
        if label:
            control = verdict["comparator"]
            relative = verdict["comparison"]["pooled"]
            arms = pilot["effects"]["validation"]
            ctl = arms[control]["success"]["pooled"]
            mdl = arms[label]
            sections.append(
                f"The selected paired model had {100 * mdl['coverage']:.2f}\\% intervention coverage. "
                f"The selected candidate-risk control gained {rate(ctl['mean'])} points "
                f"[{rate(ctl['lo'])}, {rate(ctl['hi'])}] at {100 * arms[control]['coverage']:.2f}\\% coverage. "
                f"The paired-minus-risk difference was {rate(relative['mean'])} points "
                f"[{rate(relative['lo'])}, {rate(relative['hi'])}]. Zero harms on 64 nominal keys "
                "gave a one-sided 95\\% upper bound of 4.57\\% per key."
            )
        if not verdict["passed"]:
            sections.append(
                "The pilot did not meet the prespecified criterion for proceeding to final tests. "
                "The final recovery, shift, and nominal reserves remained unopened."
            )
        abstract += " " + text
        if label:
            relative = verdict["comparison"]["pooled"]
            abstract += (
                f" The paired-minus-risk difference was {rate(relative['mean'])} pp "
                f"[{rate(relative['lo'])}, {rate(relative['hi'])}]."
            )
        abstract += " The prespecified competitive improvement criterion failed."
    (args.paper / "cda_abstract_result.tex").write_text(abstract + "\n")
    (args.paper / "cda_outcomes.tex").write_text("\n".join(sections) + "\n")


if __name__ == "__main__":
    main()
