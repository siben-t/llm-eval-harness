"""The statistics every module here shares: intervals that hold on small samples.

A free look at an eval is often 50 rows, and the textbook intervals fail there. Each
one below was chosen by simulation against the alternatives; validation/check.py reruns it.

  wilson_ci        a pass rate
  mean_ci          a mean of per-task scores in [0, 1], such as pass^k
  paired_ci        the same items scored twice: two orders, two models, before and after
  rate_by          a rate over rows of which several are about the same item
  paired_by        paired_ci for rows like that
  combine          a sum of independent rates, such as a difference between two groups
  true_rate_ci     the real pass rate behind a judge's, from a few human labels
"""

import math

import numpy as np
import pandas as pd

Z_95 = 1.959964
NAN = float("nan")


def t_95(df: float) -> float:
    """Student's t at 97.5%: what replaces 1.96 when a spread is estimated from few tasks."""
    if df < 5:
        return float(np.interp(df, [1, 2, 3, 4, 5], [12.706, 4.303, 3.182, 2.776, 2.571]))
    z = Z_95
    return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


def wilson_ci(k: float, n: float, z: float = Z_95) -> tuple:
    """Wilson score interval for a proportion. Well-behaved at 0 and 1,
    unlike the normal approximation."""
    if n == 0:
        return (NAN, NAN)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(max(p * (1 - p), 0.0) / n + z * z / (4 * n * n)) / denom
    return (0.0 if k <= 0 else max(0.0, centre - half), 1.0 if k >= n else min(1.0, centre + half))


def _lowest_mean(v, w, tasks: float, z: float = Z_95) -> float:
    """The lowest mean that scores in [0, 1] still allow, if the low ones are commoner than
    this sample shows.

    Call the k lowest scores a kind of task. Wilson's upper limit says how common that kind
    can be, and the mean follows from it. With k = 0 it is a kind that never came up, and it
    could score zero: thirty tasks at 0.9 leave room for one in nine that fails outright.
    The answer is the worst over every k. For plain passes and fails it is Wilson's low end.
    """
    order = np.argsort(v, kind="stable")
    v, w = v[order], w[order] / w.sum()
    share = np.concatenate([[0.0], np.cumsum(w)[:-1]])
    below = np.concatenate([[0.0], np.cumsum(v * w)[:-1]])
    z2 = z ** 2 / tasks
    common = (share + z2 / 2 + np.sqrt(np.maximum(share * (1 - share), 0) * z2 + z2 ** 2 / 4)) / (1 + z2)
    low = np.divide(below, share, out=np.zeros(len(v)), where=share > 0)
    rest = ((v * w).sum() - below) / (1 - share)
    return float((common * low + (1 - common) * rest).min())


def mean_ci(values, weights=None) -> tuple:
    """(mean, low, high) for independent scores in [0, 1], one per task.

    Wilson's interval with the sample size the spread implies, or the bounds that a rarely
    seen score allows, whichever is wider. A spread measured on scores that happen to be close
    together claims far more than the number of tasks can: see _lowest_mean.

    weights: how many runs stand behind each score. Six runs of one task say less than one
    run each of six tasks, so the task is the unit and its runs only set its weight.
    """
    v = np.asarray(values, dtype=float)
    w = np.ones(len(v)) if weights is None else np.asarray(weights, dtype=float)
    v, w = v[w > 0], w[w > 0]
    if len(v) == 0 or np.isnan(v).any():
        return (NAN, NAN, NAN)
    mean, tasks, effective, z = _effective(v, w)
    low, high = wilson_ci(mean * effective, effective, z)
    return (mean, max(0.0, min(low, _lowest_mean(v, w, tasks))), min(1.0, max(high, 1 - _lowest_mean(1 - v, w, tasks))))


def _effective(v, w) -> tuple:
    """(mean, how many equally weighted tasks these come to, how many plain yes/no draws are as
    informative as they are, the quantile to use with that)."""
    n, mean = len(v), min(1.0, max(0.0, float((v * w).sum() / w.sum())))
    tasks = float(w.sum() ** 2 / (w ** 2).sum())
    spread = n / (n - 1) * float((w ** 2 * (v - mean) ** 2).sum() / w.sum() ** 2) if n > 1 else 0.0
    if spread > 0:
        return mean, tasks, max(mean * (1 - mean) / spread, tasks - 1), t_95(max(tasks - 1, 1))
    return mean, tasks, tasks, Z_95


def per_item(values, items) -> tuple:
    """(the mean of each item's rows, how many rows it has)."""
    at = pd.factorize(np.asarray(items))[0]
    size = np.bincount(at)
    return np.bincount(at, np.asarray(values, dtype=float)) / size, size


def rate_by(hits, items) -> tuple:
    """(rate, low, high) for yes/no rows. When several are about the same item, the item is the
    unit: eight models' answers to one question are not eight questions, because whatever made
    the judge slip on the first is still there for the rest. Never narrower than if every row
    were a question of its own."""
    if not len(hits):
        return (NAN, NAN, NAN)
    each, size = per_item(hits, items)
    alone = rate(float(np.sum(hits)), len(hits))
    return _widest(mean_ci(each, size), alone) if size.max() > 1 else alone


def _widest(a: tuple, b: tuple) -> tuple:
    return (b[0], min(a[1], b[1]), max(a[2], b[2]))


def mean_by(values, items) -> tuple:
    """The same for scores in [0, 1]."""
    each, size = per_item(values, items)
    return _widest(mean_ci(each, size), mean_ci(values)) if size.max() > 1 else mean_ci(values)


def independent(hits, items) -> float:
    """What share of these rows count as independent draws: 1 when no two are about one item."""
    if not len(hits):
        return 1.0
    each, size = per_item(hits, items)
    if size.max() == 1:
        return 1.0
    _, _, effective, z = _effective(each, size.astype(float))
    return min(1.0, effective * (Z_95 / z) ** 2 / len(hits))


def paired_ci(differences, z: float = Z_95) -> tuple:
    """(mean, low, high) for differences in [-1, 1] between two scores of the same items: a
    win is positive, a loss negative, no change 0.

    The adjusted Wald interval of Bonett and Price (2012): add one win and one loss, then
    proceed as usual. Theirs is for yes/no outcomes, where both are 1; here the added pair is
    the size of the largest difference seen. Graded scores that moved a little everywhere also
    leave room for a rare item that collapses, so the bounds of _lowest_mean apply as well: ten
    pairs without a single change are not proof of no change.
    """
    d = np.asarray(differences, dtype=float)
    n = len(d)
    if n == 0 or np.isnan(d).any():
        return (NAN, NAN, NAN)
    size = float(np.abs(d).max()) or 1.0
    mean, centre = float(d.mean()), float(d.sum()) / (n + 2)
    half = z * math.sqrt(max((float((d ** 2).sum()) + 2 * size ** 2) / (n + 2) - centre ** 2, 0.0) / (n + 2))
    one = np.ones(n)
    return (mean, max(-1.0, min(centre - half, 2 * _lowest_mean((1 + d) / 2, one, n, z) - 1)),
            min(1.0, max(centre + half, 1 - 2 * _lowest_mean((1 - d) / 2, one, n, z))))


def paired_by(differences, items) -> tuple:
    """paired_ci for rows of which several may be about the same item: then the item is the unit."""
    if not len(differences):
        return (NAN, NAN, NAN)
    each, size = per_item(differences, items)
    alone = paired_ci(differences)
    return _widest(tuple(2 * x - 1 for x in mean_ci((1 + each) / 2, size)), alone) if size.max() > 1 else alone


def like(values, n: int) -> np.ndarray:
    """n scores with the same spread as these: what a sample of that size looks like if nothing
    changes. For working out how big a sample would settle a question."""
    v = np.sort(np.asarray(values, dtype=float))
    return v[((np.arange(n) + 0.5) * len(v) / n).astype(int)]


def combine(parts) -> tuple:
    """(value, low, high) for a sum of independent estimates, given as
    [(coefficient, estimate, low, high), ...].

    Each part's own distance to its limit is carried through (Zou and Donner's method). With
    two Wilson intervals and coefficients 1 and -1 this is Newcombe's interval for a
    difference between two rates.
    """
    value = down = up = 0.0
    for a, est, low, high in parts:
        value += a * est
        near, far = (est - low, high - est) if a >= 0 else (high - est, est - low)
        down += (a * near) ** 2
        up += (a * far) ** 2
    return (value, value - math.sqrt(down), value + math.sqrt(up))


def rate(k: float, n: float) -> tuple:
    """(rate, low, high), or all NaN when there is nothing to count."""
    return (k / n, *wilson_ci(k, n)) if n else (NAN, NAN, NAN)


def two_proportion_z(k1: int, n1: int, k2: int, n2: int) -> tuple:
    """z statistic and two-sided p-value for p1 != p2."""
    if n1 == 0 or n2 == 0:
        return (NAN, NAN)
    p1, p2 = k1 / n1, k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return (0.0, 1.0)
    z = (p2 - p1) / se
    return (z, math.erfc(abs(z) / math.sqrt(2)))


def fisher_exact(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided exact p-value for the same question, for counts too small for z."""
    total, m = k1 + k2, n1 + n2

    def log_p(x):
        return (_log_choose(n1, x) + _log_choose(n2, total - x) - _log_choose(m, total))
    seen = log_p(k1)
    return min(1.0, sum(math.exp(v) for v in map(log_p, range(max(0, total - n2), min(n1, total) + 1))
                        if v <= seen + 1e-9))


def change(k1: int, n1: int, k2: int, n2: int) -> dict:
    """The second rate minus the first, with an interval and a p-value. The p-value is
    exact when any expected count is under five."""
    if n1 == 0 or n2 == 0:
        return {"value": NAN, "low": NAN, "high": NAN, "p": NAN}
    value, low, high = combine([(1, *rate(k2, n2)), (-1, *rate(k1, n1))])
    pooled = (k1 + k2) / (n1 + n2)
    small = min(pooled, 1 - pooled) * min(n1, n2) < 5
    p = fisher_exact(k1, n1, k2, n2) if small else two_proportion_z(k1, n1, k2, n2)[1]
    return {"value": value, "low": low, "high": high, "p": p}


def difference(first: tuple, second: tuple) -> dict:
    """The second rate minus the first when all there is to go on is (rate, low, high)."""
    value, low, high = combine([(1, *second), (-1, *first)])
    half = (high - low) / 2
    return {"value": value, "low": low, "high": high,
            "p": math.erfc(abs(value) / half * Z_95 / math.sqrt(2)) if half > 0 else NAN}


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided p-value that wins and losses are equally likely (McNemar's exact
    test when each is a changed yes/no outcome)."""
    n, k = wins + losses, min(wins, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.exp(_log_choose(n, i) - n * math.log(2)) for i in range(k + 1)))


def trend_p(passes, totals) -> float:
    """Cochran-Armitage test: does a rate move steadily across ordered groups?"""
    k, n = np.asarray(passes, float), np.asarray(totals, float)
    t = np.arange(len(k), dtype=float)
    p = k.sum() / n.sum() if n.sum() else NAN
    centred = t - (n * t).sum() / n.sum() if n.sum() else t
    variance = p * (1 - p) * (n * centred ** 2).sum()
    if not variance > 0:
        return NAN
    return math.erfc(abs((centred * k).sum()) / math.sqrt(variance) / math.sqrt(2))


def error_rates(passed: int, failed: int, passed_labeled: int, passed_right: int,
                failed_labeled: int, failed_wrong: int, draws: int = 20000, sizes: tuple = (1.0, 1.0, 1.0)) -> dict:
    """{"FPR": (rate, low, high), "FNR": ...} from the same counts as true_rate_ci.

    With every item labeled these are the usual rates. With labels on some, counting only
    the labeled items is wrong whenever passes and fails were not labeled in proportion:
    check 30 of each and a judge that waves through 62% of wrong answers looks like one that
    waves through 30%. So each verdict's labels stand for all the items with that verdict.
    The interval then carries the uncertainty of all three shares, by drawing each from its
    Jeffreys distribution. Seeded, so the same counts give the same interval. `sizes` is what
    share of all the rows, the labeled passes and the labeled fails count as independent.
    """
    if passed_labeled == passed and failed_labeled == failed:
        right, wrong = passed_right + failed_wrong, passed + failed - passed_right - failed_wrong
        return {"FPR": rate(passed - passed_right, wrong), "FNR": rate(failed_wrong, right)}
    if (passed and not passed_labeled) or (failed and not failed_labeled):
        return {"FPR": (NAN,) * 3, "FNR": (NAN,) * 3}
    rng = np.random.default_rng(0)

    def split(share, bad1, bad0):
        a, b, c, d = share * bad1, (1 - share) * bad0, (1 - share) * (1 - bad0), share * (1 - bad1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(a + b > 0, a / (a + b), NAN), np.where(c + d > 0, c / (c + d), NAN)

    def jeffreys(k, n, share):
        return rng.beta(k * share + 0.5, (n - k) * share + 0.5, draws)

    point = split(np.float64(passed / (passed + failed)),
                  np.float64((passed_labeled - passed_right) / passed_labeled if passed_labeled else 0.0),
                  np.float64((failed_labeled - failed_wrong) / failed_labeled if failed_labeled else 0.0))
    spread = split(jeffreys(passed, passed + failed, sizes[0]),
                   jeffreys(passed_labeled - passed_right, passed_labeled, sizes[1]),
                   jeffreys(failed_labeled - failed_wrong, failed_labeled, sizes[2]))
    out = {}
    for name, p, d in zip(("FPR", "FNR"), point, spread):
        low, high = np.percentile(d, [2.5, 97.5])
        out[name] = (float(p), float(min(low, p)), float(max(high, p))) if p == p else (NAN,) * 3
    return out


def cohen_kappa(tp, fp, fn, tn):
    """Cohen's kappa for two yes/no raters from a 2x2 table: agreement beyond chance. NaN when
    a rater never varied, since there is then no chance agreement to beat."""
    tp, fp, fn, tn = (np.asarray(x, dtype=float) for x in (tp, fp, fn, tn))
    n = tp + fp + fn + tn
    with np.errstate(divide="ignore", invalid="ignore"):
        seen = (tp + tn) / n
        chance = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
        kappa = np.where(chance < 1, (seen - chance) / (1 - chance), NAN)
    return float(kappa) if kappa.ndim == 0 else kappa


def kappa_of(a, b) -> float:
    """Cohen's kappa for two lists of labels, however many kinds of label there are."""
    a, b = np.asarray(a), np.asarray(b)
    if not len(a):
        return NAN
    chance = float(sum((a == k).mean() * (b == k).mean() for k in np.union1d(a, b)))
    return (float((a == b).mean()) - chance) / (1 - chance) if chance < 1 else NAN


def kappa_ci(a, b, groups=None, draws: int = 2000, seed: int = 0) -> tuple:
    """(kappa, low, high) for two yes/no raters. Rows in the same group (runs of one task) are
    resampled together. The bootstrap alone is too sure of itself when few rows are in
    dispute, so the interval is widened to what mean_ci allows for the disagreement rate.
    """
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if len(a) == 0:
        return (NAN, NAN, NAN)
    keys = np.arange(len(a)) if groups is None else np.unique(np.asarray(groups, dtype=str), return_inverse=True)[1]
    table = np.zeros((keys.max() + 1, 4))
    for col, hit in enumerate((a & b, a & ~b, ~a & b, ~a & ~b)):
        np.add.at(table[:, col], keys, hit)
    kappa = cohen_kappa(*table.sum(axis=0))
    if kappa != kappa:
        return (NAN, NAN, NAN)
    g = len(table)
    resampled = np.random.default_rng(seed).multinomial(g, np.full(g, 1 / g), size=draws) @ table
    boot = cohen_kappa(*resampled.T)
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    size = table.sum(axis=1)
    apart, apart_low, apart_high = mean_ci((table[:, 1] + table[:, 2]) / size, size)
    by_chance = 1 - _chance(table.sum(axis=0))              # disagreement expected from the margins
    return (kappa, max(-1.0, min(low, 1 - apart_high / by_chance)),
            min(1.0, max(high, 1 - apart_low / by_chance)))


def _chance(t) -> float:
    tp, fp, fn, tn = t
    return ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / t.sum() ** 2


def true_rate_ci(passed: int, failed: int, passed_labeled: int, passed_right: int,
                 failed_labeled: int, failed_wrong: int) -> tuple:
    """(rate, low, high): the share of items that are truly good, from a judge's verdicts on
    all of them and a human's on a few.

      passed, failed                  how many items the judge passed and failed
      passed_labeled, passed_right    of those it passed: checked by a person, and truly good
      failed_labeled, failed_wrong    of those it failed: checked by a person, and truly good

        rate = share passed x P(good | passed) + share failed x P(good | failed)

    The labeled items must be a random pick within each verdict. They need not be a random
    pick overall, so checking 25 passes and 25 fails is a good plan. A verdict nobody checked
    contributes an unknown between 0 and 1, and the interval says so.
    """
    if passed + failed == 0:
        return (NAN, NAN, NAN)
    return corrected_rate(rate(passed, passed + failed), rate(passed_right, passed_labeled),
                          rate(failed_wrong, failed_labeled))


def corrected_rate(share: tuple, good: tuple, miss: tuple) -> tuple:
    """The same from three shares, each as (rate, low, high): passed, good among passed, good
    among failed. For rows that aren't independent, whose intervals come from mean_ci."""
    known = [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)]          # unchecked: it could be either extreme
    goods = [good] if good[0] == good[0] else known if share[0] > 0 else known[:1]
    misses = [miss] if miss[0] == miss[0] else known if share[0] < 1 else known[:1]
    values, lows, highs = zip(*(_mix(share, g, m) for g in goods for m in misses))
    return (sum(values) / len(values), min(lows), max(highs))


def _mix(share: tuple, good: tuple, miss: tuple) -> tuple:
    p, g, m = share[0], good[0], miss[0]
    value = p * g + (1 - p) * m
    around, low, high = combine([(g - m, *share), (p, *good), (1 - p, *miss)])
    return (value, max(0.0, value - (around - low)), min(1.0, value + (high - around)))


def _log_choose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
