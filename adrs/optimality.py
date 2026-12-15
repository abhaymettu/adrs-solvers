"""Two exact checks for the PRISM placement objective. Neither imports the solver."""

from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import lcm

CAPACITY = 80


@dataclass(frozen=True)
class Model:
    model_size: int
    req_rate: int
    slo: int

    def __post_init__(self):
        fields = self.model_size, self.req_rate, self.slo
        if any(type(x) is not int or x <= 0 for x in fields) or self.model_size >= CAPACITY:
            raise ValueError("expected integer sizes in 1..79 and positive integer rates and SLOs")

    @property
    def load(self):
        return Fraction(self.req_rate, self.slo)


def pressure(bucket):
    """Exact weighted request rate per GB of cache, counting an empty GPU as zero."""
    room = CAPACITY - sum(m.model_size for m in bucket)
    if room <= 0:
        raise ValueError("a GPU needs free memory for its cache")
    return sum((m.load for m in bucket), Fraction(0)) / room


def validate(gpus, models, groups):
    """Check a witness of model indices and return the exact bottleneck."""
    if type(gpus) is not int or gpus < 1 or len(groups) != gpus or not models:
        raise ValueError("unexpected GPU or model count")
    ids = [i for gpu in groups for i in gpu]
    if any(type(i) is not int for i in ids) or sorted(ids) != list(range(len(models))):
        raise ValueError("each model must appear exactly once")
    return max(pressure([models[i] for i in gpu]) for gpu in groups)


def can_improve(gpus, models, threshold):
    """Is there any placement with worst pressure strictly below threshold?

    Each model consumes load + threshold * size. Multiply by a common
    denominator to make the comparison integral, then subtract one from
    each bin's capacity to make it strict. Positive load enforces room > 0.
    """
    if not isinstance(threshold, Fraction):
        raise TypeError("the threshold must be an exact Fraction")
    if threshold <= 0:
        return False
    scale = lcm(threshold.denominator, *(m.slo for m in models))
    cutoff = threshold.numerator * (scale // threshold.denominator)
    limit = CAPACITY * cutoff - 1
    weights = sorted(
        (m.req_rate * (scale // m.slo) + cutoff * m.model_size for m in models), reverse=True
    )
    if sum(weights) > gpus * limit:
        return False

    @cache
    def search(index, free):
        if index == len(weights):
            return True
        weight = weights[index]
        # Equal residual capacities are interchangeable. Sorting removes
        # the labels from states reached along different paths.
        for j, room in enumerate(free):
            if room < weight or (j and free[j - 1] == room):
                continue
            rest = list(free)
            rest[j] -= weight
            if search(index + 1, tuple(sorted(rest))):
                return True
        return False

    return search(0, (limit,) * gpus)


def cover_count(gpus, models, threshold, *, strict):
    """Count ordered covers by gpus feasible subsets using inclusion-exclusion.

    Feasible sets are closed under deletion. Repeated models in a cover can
    therefore be removed to make a partition. Counts include overlaps and
    empty sets. Only the distinction between zero and positive matters.
    """
    if not isinstance(threshold, Fraction):
        raise TypeError("the threshold must be an exact Fraction")
    n = len(models)
    scale = lcm(*(m.slo for m in models))
    rates = [m.req_rate * (scale // m.slo) for m in models]
    p, q = threshold.numerator, threshold.denominator
    size = 1 << n
    space = [CAPACITY] * size
    work = [0] * size
    counts = [0] * size
    for mask in range(size):
        if mask:
            bit = mask & -mask
            index = bit.bit_length() - 1
            space[mask] = space[mask - bit] - models[index].model_size
            work[mask] = work[mask - bit] + rates[index]
        # Compare the original numerator and denominator directly.
        left = q * work[mask]
        right = p * scale * space[mask]
        counts[mask] = int(space[mask] > 0 and (left < right if strict else left <= right))

    # Subset zeta transform. Each entry becomes the number of feasible
    # subsets contained in that mask.
    for i in range(n):
        bit = 1 << i
        for start in range(bit, size, bit * 2):
            for mask in range(start, start + bit):
                counts[mask] += counts[mask - bit]
    return sum(
        (-1 if (n - mask.bit_count()) % 2 else 1) * count**gpus for mask, count in enumerate(counts)
    )


def certify(gpus, models, groups, *, count=False):
    value = validate(gpus, models, groups)
    if can_improve(gpus, models, value):
        raise ValueError("a strictly better placement exists")
    if count:
        if cover_count(gpus, models, value, strict=True) != 0:
            raise ValueError("found a cover below the proposed optimum")
        if cover_count(gpus, models, value, strict=False) <= 0:
            raise ValueError("no cover at the proposed optimum")
    return value
