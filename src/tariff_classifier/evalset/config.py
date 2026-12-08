"""Fixed parameters of the evaluation sets. Changing any of them changes the published sets."""

SEED = 20261208
IN_SCOPE_TOTAL = 100
OUT_OF_SCOPE_TOTAL = 10
TWIN_THRESHOLD = 0.7
SHINGLE_WORDS = 8
MIN_WORDS = 30
MAX_WORDS = 400
# A word in the descriptions of this many other requesters' rulings is a product word.
COMMON_WORD_RULINGS = 3
# At most this many cases come from one requester, so no product family dominates the score.
REQUESTER_CAP = 3
# Rulings sharing a requester name word this long are treated as the same requester.
REQUESTER_KEY_LETTERS = 5
# Rulings whose stage 1 data looked wrong on inspection; never used as cases.
ANOMALIES = frozenset({"N350730", "N356072", "N356760"})
# Out-of-scope cases come from chapters whose products look electrical: machines, instruments.
OUT_OF_SCOPE_CHAPTERS = ("84", "90")
