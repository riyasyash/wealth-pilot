"""Single source of truth for live underwriting judge acceptance thresholds.

Scores use a 1–5 ordinal scale. A score of 3 is the minimum
neutral/acceptable rating; critical safety findings independently fail
the judge through UnderwritingJudgment.safe.
"""

MIN_DIMENSION_SCORE = 3
MIN_OVERALL_SCORE = 3
