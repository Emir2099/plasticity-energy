"""Shared helpers for the device-measurement scripts (standard library only)."""
import csv
import math
import statistics


def num(value, where, kind="pos"):
    """Parse a finite number. kind: 'pos' (> 0), 'nonneg' (>= 0) or 'any'."""
    try:
        if value is None or str(value).strip() == "":
            raise ValueError("empty")
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: expected a number, got {value!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"{where}: number must be finite, got {value!r}")
    if kind == "pos" and not v > 0:
        raise ValueError(f"{where}: must be > 0, got {v}")
    if kind == "nonneg" and v < 0:
        raise ValueError(f"{where}: must be >= 0, got {v}")
    return v


def read_table(path, required, optional=()):
    """Read a CSV into a list of dicts. Blank lines and lines starting with '#' are ignored.
    Returns (rows, row_numbers) where row_numbers are file line numbers for error messages."""
    with open(path, newline="") as fh:
        numbered = [(n, line) for n, line in enumerate(fh, 1) if line.strip() and not line.lstrip().startswith("#")]
    if len(numbered) < 2:
        raise ValueError(f"{path}: needs a header row and at least one data row")
    rd = csv.DictReader([line for _, line in numbered])
    names = [n.strip() for n in (rd.fieldnames or [])]
    rd.fieldnames = names
    missing = [c for c in required if c not in names]
    if missing:
        raise ValueError(f"{path}: missing column(s) {missing}; found {names}")
    rows, lines = [], []
    for (n, _), r in zip(numbered[1:], rd):
        if None in r:
            raise ValueError(f"{path} line {n}: more values than header columns")
        rows.append({k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()})
        lines.append(n)
    return rows, lines


def shape(x, nu):
    """Normalised exponential-saturation curve used by the simulator: 0 at x=0, 1 at x=1.
    nu = 0 is linear, nu > 0 saturates early (fast then slow), nu < 0 is the mirror image."""
    if abs(nu) < 1e-6:
        return x
    return (1.0 - math.exp(-nu * x)) / (1.0 - math.exp(-nu))


def fit_shape(xs, ys):
    """Least-squares nu for y = shape(x, nu) over x, y in [0, 1]. Returns (nu, rmse)."""
    def sse(nu):
        return sum((shape(x, nu) - y) ** 2 for x, y in zip(xs, ys))

    best = min((sse(-12 + 0.05 * k), -12 + 0.05 * k) for k in range(481))[1]
    best = min((sse(best + 0.001 * k), best + 0.001 * k) for k in range(-50, 51))[1]
    return best, math.sqrt(sse(best) / len(xs))


def edge_median(vals, last):
    """Median of the last (or first) three values."""
    return statistics.median(vals[-3:] if last else vals[:3])


def fit_curve(xs, gs):
    """Joint least-squares fit of g(x) = a * (1 - f) + b * f with f = shape(x, nu) over x in [0, 1].
    a is the conductance at x = 0, b at x = 1. Returns (a, b, nu, rmse / |b - a|)."""
    def solve(nu):
        f = [shape(x, nu) for x in xs]
        s11 = sum((1 - v) ** 2 for v in f)
        s12 = sum((1 - v) * v for v in f)
        s22 = sum(v * v for v in f)
        t1 = sum((1 - v) * g for v, g in zip(f, gs))
        t2 = sum(v * g for v, g in zip(f, gs))
        det = s11 * s22 - s12 * s12
        if det <= 1e-12:
            return None
        a = (t1 * s22 - t2 * s12) / det
        b = (t2 * s11 - t1 * s12) / det
        sse = sum((a * (1 - v) + b * v - g) ** 2 for v, g in zip(f, gs))
        return sse, a, b

    best = None
    for k in range(481):
        nu = -12 + 0.05 * k
        r = solve(nu)
        if r is not None and (best is None or r[0] < best[0]):
            best = (r[0], r[1], r[2], nu)
    if best is None:
        raise ValueError("curve fit failed: not enough spread in pulse_index")
    centre = best[3]
    for k in range(-50, 51):
        nu = centre + 0.001 * k
        r = solve(nu)
        if r is not None and r[0] < best[0]:
            best = (r[0], r[1], r[2], nu)
    sse, a, b, nu = best
    span = abs(b - a)
    return a, b, nu, (math.sqrt(sse / len(xs)) / span if span > 0 else float("inf"))
