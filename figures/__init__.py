"""Registry of figures: the name used in "@figure name" -> a function returning SVG."""
from . import arc1

FIGURES = {
    "day01-row": arc1.day01_row,
    "day02-pair": arc1.day02_pair,
    "day03-quiet": arc1.day03_quiet,
    "day03-lengths": arc1.day03_lengths,
    "day04-lambda": arc1.day04_lambda,
    "day05-residual": arc1.day05_residual,
}
