"""Audit the statistics the way the tools audit everyone else's.

  1. Against scipy, statsmodels and scikit-learn, on random counts.
  2. Against the truth: simulate data whose real value is known, and count how often the 95%
     interval holds it. Beside each, the usual way of doing the same thing.

    pip install scipy statsmodels scikit-learn
    python validation/check.py            about two minutes; exit 1 if anything is off
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from agent_eval import pass_hat_k                              # noqa: E402
from golden import pick, true_rate, uplift                     # noqa: E402
from judge_audit import (capability_leniency, directional_bias, drift, position_bias,  # noqa: E402
                         self_preference)
from stats import (change, cohen_kappa, error_rates, fisher_exact, kappa_ci, mean_ci, paired_ci,  # noqa: E402
                   sign_test, t_95, trend_p, wilson_ci)


faults = []


def against_references(trials: int = 400) -> None:
    import scipy.stats as st
    from sklearn.metrics import cohen_kappa_score
    from statsmodels.stats.contingency_tables import mcnemar
    from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint
    rng, worst = np.random.default_rng(1), {}

    def note(name, gap):
        worst[name] = max(worst.get(name, 0.0), float(gap))
    for _ in range(trials):
        n1, n2 = (int(x) for x in rng.integers(3, 80, 2))
        k1, k2 = int(rng.integers(0, n1 + 1)), int(rng.integers(0, n2 + 1))
        note("Wilson", np.abs(np.subtract(wilson_ci(k1, n1), proportion_confint(k1, n1, method="wilson"))).max())
        low, high = confint_proportions_2indep(k2, n2, k1, n1, method="newcomb", compare="diff")
        c = change(k1, n1, k2, n2)
        note("Newcombe", max(abs(c["low"] - low), abs(c["high"] - high)))
        note("Fisher", abs(fisher_exact(k1, n1, k2, n2) - st.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]))
        b, w = (int(x) for x in rng.integers(0, 30, 2))
        if b + w:
            note("McNemar", abs(sign_test(b, w) - mcnemar([[5, b], [w, 5]], exact=True).pvalue))
        x, y = rng.integers(0, 2, 40), rng.integers(0, 2, 40)
        cells = [int(((x == i) & (y == j)).sum()) for i, j in ((1, 1), (1, 0), (0, 1), (0, 0))]
        note("Cohen's kappa", abs(cohen_kappa(*cells) - cohen_kappa_score(x, y)))
        n = rng.integers(20, 60, 5)
        k = rng.binomial(n, 0.4)
        z = st.linregress(np.repeat(np.arange(5), n), np.concatenate([[1] * a + [0] * (m - a) for a, m in zip(k, n)]))
        note("trend", abs(trend_p(k, n) - st.chi2.sf(z.rvalue ** 2 * n.sum(), 1)))
    note("t", max(abs(t_95(d) - st.t.ppf(0.975, d)) for d in range(1, 500)))
    print(f"Largest difference from scipy, statsmodels and scikit-learn over {trials} random cases:")
    print("  " + ", ".join(f"{k} {v:.0e}" for k, v in worst.items()) + "\n")
    faults.extend(f"{k} differs by {v:.0e}" for k, v in worst.items() if v > (5e-3 if k == "t" else 1e-6))


class Tally:
    """How often an interval holds the truth, and how often each end is on the wrong side."""

    def __init__(self):
        self.n = self.held = self.low = self.high = self.usual = 0

    def add(self, truth, low, high, usual) -> None:
        if low != low:
            return
        self.n += 1
        self.held += low <= truth <= high
        self.low += low > truth
        self.high += high < truth
        self.usual += usual[0] <= truth <= usual[1]

    def show(self, what: str, setting: str) -> None:
        if self.held < 0.90 * self.n:
            faults.append(f"{what} ({setting}) holds the truth {self.held / self.n:.1%} of the time")

        def share(k):
            return f"{k / self.n:.1%}"
        print(f"| {what} | {setting} | {share(self.held)} | {share(self.low)} | {share(self.high)} | {share(self.usual)} |",
              flush=True)


def spread(rng, mean, rho, size):
    """Rates that differ from task to task around a mean."""
    k = 1 / rho - 1
    return rng.beta(mean * k, (1 - mean) * k, size)


def coverage(runs: int = 1500) -> None:
    print("| Interval on | Setting | Holds the truth | Low end too high | High end too low | The usual way holds it |")
    print("|---|---|---:|---:|---:|---:|")
    rng = np.random.default_rng(7)

    # the usual way: count the two verdicts on a pair as two independent ones
    for pairs, both, lean in ((60, 0.10, 0.0), (300, 0.30, 0.10), (300, 0.05, 0.0)):
        t = Tally()
        for _ in range(runs):
            u = rng.random(pairs)
            d = np.where(u < both / 2 + lean, 1, np.where(u < both, -1, 0)) if lean else \
                np.where(u < both / 2, 1, np.where(u < both, -1, 0))
            truth = (min(both / 2 + lean, both) - max(both / 2 - lean, 0)) / 2
            _, low, high = paired_ci(d)
            first = pairs + d.sum()
            t.add(truth, low / 2, high / 2, [x - 0.5 for x in wilson_ci(first, 2 * pairs)])
        t.show("position bias", f"{pairs} pairs, {both:.0%} change with the order")

    # the usual way: resample the tasks
    for tasks, a, b in ((12, 30, 1), (12, 9, 1), (30, 9, 1), (100, 3, 2)):
        truth = float(np.mean(rng.beta(a, b, 1_000_000) ** 3))
        t, table = Tally(), np.array([pass_hat_k(6, c, 3) for c in range(7)])
        for _ in range(runs):
            v = table[rng.binomial(6, rng.beta(a, b, tasks))]
            _, low, high = mean_ci(v)
            t.add(truth, low, high, np.percentile(v[rng.integers(0, tasks, (400, tasks))].mean(axis=1), [2.5, 97.5]))
        t.show("pass^3", f"{tasks} tasks, 6 runs each, truly {truth:.2f}")

    # the usual way: count every run as independent
    for tasks, per, rate in ((12, 6, 0.5), (40, 24, 0.1), (150, 24, 0.5)):
        t = Tally()
        for _ in range(runs):
            n = rng.integers(1, per + 1, tasks)
            k = rng.binomial(n, spread(rng, rate, 0.3, tasks))
            _, low, high = mean_ci(k / n, n)
            t.add(rate, low, high, wilson_ci(k.sum(), n.sum()))
        t.show("a rate over runs", f"{tasks} tasks, up to {per} runs each, truly {rate:.2f}")

    # the usual way: the t interval on the differences
    for items, better, worse in ((24, 0.12, 0.06), (50, 0.03, 0.01), (200, 0.12, 0.06)):
        t = Tally()
        for _ in range(runs):
            u = rng.random(items)
            d = np.where(u < better, 1.0, np.where(u < better + worse, -1.0, 0.0))
            _, low, high = paired_ci(d)
            half = t_95(items - 1) * d.std(ddof=1) / items ** 0.5
            t.add(better - worse, low, high, (d.mean() - half, d.mean() + half))
        t.show("old against new", f"{items} items, {better:.0%} better, {worse:.0%} worse")

    # the usual way: the t interval again, on graded scores with a rare collapse in them
    for items in (60, 200):
        t, m = Tally(), Tally()
        for _ in range(runs):
            fell = rng.random(items) < 0.05
            for tally, ci, x, truth in ((t, paired_ci, np.where(fell, -1.0, 0.01), 0.95 * 0.01 - 0.05),
                                        (m, mean_ci, np.where(fell, 0.0, 0.95), 0.95 * 0.95)):
                _, low, high = ci(x)
                half = t_95(items - 1) * x.std(ddof=1) / items ** 0.5
                tally.add(truth, low, high, (x.mean() - half, x.mean() + half))
        t.show("old against new, graded", f"{items} items, 5% collapse and the rest gain 0.01")
        m.show("a mean score", f"{items} tasks, 5% score 0 and the rest 0.95")

    # the usual way: the judge's own pass rate, with its interval
    judges = ((1000, 60, 0.74, 0.45, 0.05), (5000, 200, 0.90, 0.60, 0.03), (1000, 60, 0.50, 0.10, 0.10))
    for items, labels, good, fpr, fnr in judges:
        t, e = Tally(), Tally()
        for r in range(min(runs, 800)):
            truth = rng.random(items) < good
            said = np.where(truth, rng.random(items) >= fnr, rng.random(items) < fpr).astype(int)
            got = {x["i"] for x in pick([{"i": i, "verdict": int(v)} for i, v in enumerate(said)], labels, seed=r)}
            known = np.array([float(truth[i]) if i in got else np.nan for i in range(items)])
            q = true_rate(pd.Series(said), pd.Series(known))
            t.add(good, q["truly_low"], q["truly_high"], (q["says_low"], q["says_high"]))
            yes, no = known[said == 1], known[said == 0]
            c = [len(yes), len(no), int((~np.isnan(yes)).sum()), int(np.nansum(yes)), int((~np.isnan(no)).sum()),
                 int(np.nansum(no))]
            _, low, high = error_rates(*c, draws=4000)["FPR"]
            wrong = c[2] - c[3] + c[4] - c[5]
            e.add(fpr, low, high, wilson_ci(c[2] - c[3], wrong) if wrong else (0, 1))
        t.show("the true pass rate", f"{items:,} items, {labels} labels, truly {good:.2f}, judge passes {fpr:.0%} of bad ones")
        e.show("wrong answers passed", f"the same, truly {fpr:.2f}")

    # the usual way: resample the rows
    for tasks, per in ((40, 1), (40, 6), (150, 1)):
        t = Tally()
        for r in range(300):
            good = rng.random((tasks, per)) < spread(rng, 0.6, 0.2, tasks)[:, None]
            slip = spread(rng, 0.10, 0.3, tasks)[:, None] if per > 1 else 0.10
            said = np.where(good, rng.random((tasks, per)) >= 0.05, rng.random((tasks, per)) < slip)
            _, low, high = kappa_ci(said.ravel(), good.ravel(), np.repeat(np.arange(tasks), per), 1000, r)
            cells = np.array([(said & good).sum(), (said & ~good).sum(), (~said & good).sum(), (~said & ~good).sum()])
            boot = cohen_kappa(*rng.multinomial(cells.sum(), cells / cells.sum(), 1000).T)
            t.add(cohen_kappa(0.6 * 0.95, 0.4 * 0.10, 0.6 * 0.05, 0.4 * 0.90), low, high, np.nanpercentile(boot, [2.5, 97.5]))
        t.show("kappa", f"{tasks} tasks, {per} run{'s' if per > 1 else ''} each")


def judged(rng, items, models, good, fpr, fnr, rho, months=1, late=0.0, stick=None) -> pd.DataFrame:
    """Several models answer the same questions, and what makes the judge slip on one of them is in
    the question. With `stick` the same answers are judged again every month, and most verdicts stay."""
    truth = rng.random((items, models)) < np.asarray(good)
    slip = [spread(rng, r, rho, items)[:, None] if rho else np.full((items, 1), r) for r in (fpr, fnr)]
    draw, frames = rng.random((items, models)), []
    for month in range(months):
        mine = slice(None) if stick is not None else slice(month * items // months, (month + 1) * items // months)
        u = np.where(rng.random((items, models)) < (stick or 0), draw, rng.random((items, models)))
        bad = np.clip(slip[0] + late * (month == months - 1), 0, 1)
        said = np.where(truth, u >= slip[1], u < bad)[mine]
        frames.append(pd.DataFrame({"item_id": np.repeat(np.arange(items)[mine], models), "judge": "j",
                                    "examinee": np.tile(np.arange(models), len(said)), "verdict": said.ravel().astype(int),
                                    "truth": truth[mine].ravel().astype(float), "batch": month}))
    return pd.concat(frames, ignore_index=True)


def shown_both_ways(rng, prompts, per, bonus, lean, varies) -> pd.DataFrame:
    """Pairs of answers by four models, one of them the judge's own. How far the judge leans to the
    first answer differs from prompt to prompt."""
    names, sides = np.array(["own", "b", "c", "d"]), np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
    which = np.argsort(rng.random((prompts, 6)), axis=1)[:, :per].ravel()
    n, prompt = len(which), np.repeat(np.arange(prompts), per)
    pair = np.where(rng.random(n)[:, None] < 0.5, sides[which], sides[which][:, ::-1])
    q = 0.5 + rng.normal(0, 0.1, (n, 2))
    gap = q[:, 0] - q[:, 1] + bonus * ((pair[:, 0] == 0) * 1.0 - (pair[:, 1] == 0)) + rng.normal(0, 0.15, n)
    first = (lean + varies * rng.standard_normal(prompts))[prompt]
    frames = []
    for order, sign in ((1, 1), (2, -1)):
        x, y = (0, 1) if order == 1 else (1, 0)
        said = np.where(sign * gap + first + rng.normal(0, 0.05, n) > 0, "first", "second")
        frames.append(pd.DataFrame({"item_id": prompt, "pair_id": np.arange(n), "judge": "j", "order": order,
                                    "first_model": names[pair[:, x]], "second_model": names[pair[:, y]],
                                    "first_quality": q[:, x], "second_quality": q[:, y], "verdict": said}))
    return pd.concat(frames, ignore_index=True)


def shared_questions(runs: int = 400) -> None:
    """The judge audit, on data where several verdicts are about one question. The usual way: count
    every row as a question of its own, which is what these functions do when the ids say so."""
    rng = np.random.default_rng(9)

    def alone(df):
        return df.assign(item_id=np.arange(len(df)))

    def tally(what, setting, make, table, column, truth=None, usual=alone):
        t, low, high = Tally(), f"{column}_low", f"{column}_high"
        for _ in range(runs):
            df = make()
            mine, theirs = table(df).loc["j"], table(usual(df)).loc["j"]
            t.add(truth, mine[low], mine[high], (theirs[low], theirs[high]))
        t.show(what, setting)

    for items, models in ((60, 1), (100, 8), (200, 4)):
        def make(items=items, models=models):
            return judged(rng, items, models, 0.6, 0.2, 0.1, 0.3)
        where = f"{items} questions, {models} model{'s' * (models > 1)}"
        tally("wrong answers passed, all labeled", f"{where}, truly 0.20", make, directional_bias, "FPR_ci", 0.2)
        tally("directional bias", f"{where}, truly +0.10", make, directional_bias, "bias_ci", 0.1)
    tally("leniency to the strongest", "200 questions, 4 models, truly 0",
          lambda: judged(rng, 200, 4, [0.7, 0.6, 0.5, 0.4], 0.2, 0.1, 0.3), capability_leniency, "gap_ci", 0.0)
    for what, stick in (("new questions each month", None), ("one golden set judged again", 0.7)):
        def make(items=400 if stick is None else 100, stick=stick):
            return judged(rng, items, 4, 0.6, 0.1, 0.1, 0.3, 3, 0.1, stick)
        big = judged(rng, 300_000, 1, 0.6, 0.1, 0.1, 0.3, 3, 0.1)
        rates = big[big["truth"] == 0].groupby("batch")["verdict"].mean()
        tally("drift", f"{what}, 4 models, truly {rates[2] - rates[0]:+.2f}", make, drift, "FPR_change", rates[2] - rates[0])

    def beta(df):
        return self_preference(df, {"j": "own"})

    def by_pair(df):
        return df.assign(item_id=df["pair_id"])
    for prompts, per, bonus in ((300, 1, 0.0), (300, 1, 0.1), (100, 6, 0.1)):
        truth = beta(shown_both_ways(rng, 150_000, 1, bonus, 0.03, 0.1)).loc["j", "beta"]
        tally("self-preference", f"{prompts} prompts, {per} pair{'s' * (per > 1)} each, truly {truth:+.2f}",
              lambda: shown_both_ways(rng, prompts, per, bonus, 0.03, 0.1), beta, "beta_ci", truth, by_pair)
    truth = position_bias(shown_both_ways(rng, 150_000, 1, 0.0, 0.05, 0.1)).loc["j", "position_bias"]
    tally("position bias", f"100 prompts, 6 pairs each, truly {truth:+.2f}",
          lambda: shown_both_ways(rng, 100, 6, 0.0, 0.05, 0.1), position_bias, "bias_ci", truth, by_pair)

    t = Tally()                             # three raters, and three kinds of label
    for _ in range(runs):
        gold, hard = rng.integers(0, 3, 100), rng.beta(2, 1, 100)[:, None]
        sides = [np.where(rng.random((100, 3)) < 0.5 * hard + base, gold[:, None], (gold[:, None] + 1) % 3) for base in (0.3, 0.45)]
        rows = [[{"item_id": str(i), "judge": str(r), "verdict": int(x[i, r])} for i in range(100) for r in range(3)] for x in sides]
        r, _ = uplift([{"item_id": str(i), "truth": int(g)} for i, g in enumerate(gold)], *rows, read=lambda v: v)
        d = ((sides[1] == gold[:, None]) * 1.0 - (sides[0] == gold[:, None])).ravel()
        half = 1.96 * d.std(ddof=1) / len(d) ** 0.5
        t.add(0.15, r["low"], r["high"], (d.mean() - half, d.mean() + half))
    t.show("uplift", "100 items, 3 raters, truly +0.15")


if __name__ == "__main__":
    against_references()
    coverage()
    shared_questions()
    sys.exit("\n" + "\n".join(faults) if faults else 0)
