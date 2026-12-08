"""Stage 2: build the dev and test evaluation sets and the search-index exclusion list.

Everything here runs offline, on the local ruling cache and the committed manifest from
stage 1. No network calls and no LLM: the sets are chosen by fixed rules and a fixed seed,
then reviewed by a person, and the review is recorded in evals/review.csv.
"""
