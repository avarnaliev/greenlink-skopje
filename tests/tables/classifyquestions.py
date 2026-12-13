"""One invented question per type, in neutral words, for the tests of tables/classify.py."""

QUESTIONS = {
    "date_grid": "On 4 February 2025, which intervals have no row in the stalls table, and how many rows exist for that day?",
    "grid_overall": "Across the whole period, how many date and interval pairs are missing, and on how many dates is the grid incomplete?",
    "period": "State the period the records cover, the record count, and the calendar span the tier code stands for.",
    "record_count_vs_stated": "The notes say the stalls table holds 4,200 rows. Does the actual row count match that figure?",
    "row_flags": "Which flags are set on the row of 5 February 2025 in the ledger?",
    "index_meaning": "What does the seq number refer to in each table, and can it be used to join them?",
    "identity": "Does fruit = apples + pears hold in every row of each table?",
    "agreement": "Do the ledger and stalls tables agree on the totals of apples, and on which dates do they disagree?",
    "group_total_change": "What is the percentage change in total apples between 2024 and 2025?",
    "conditional_stats": "Count the rows with category 3; also give the mean of apples in them.",
    "mean_by_flag": "What is the mean of pears for each value of the rain flag?",
    "argmax_group_mean_by_flag": "For each value of the rain flag, which interval has the highest mean of apples?",
    "month_max": "Which month of 2025 had the largest total of fruit?",
    "extreme_date": "On which day was fruit at its highest, and what were its components and shares?",
    "two_denominators": "Compute the mean pears in two ways for the flagged days: dividing by the recorded rows and dividing by all flagged dates, treating absent rows as zero.",
    "mean_vs_padded": "What is the mean of apples over recorded intervals, and how does it differ when padded with zero for all intervals, compared with the coarse value?",
    "weighted_budget": "Pay 2 dollars per pear and 1.5 per apple, plus 10 for each qualifying day from 3 to 7 February 2025. What is the total cost?",
    "doc_conversion": "What is the original value of the first stalls record, undoing the scaling that each document states?",
    "docs_only": "What do the documents say about the tier legend, and what information is needed to explain it?",
}
OFF_TOPIC = ("Who composed the national anthem and when was it adopted?", "Hello there.", "")
