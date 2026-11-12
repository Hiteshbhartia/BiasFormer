# Preserved original-four artifacts

The original overconfidence checkpoint bias_head_overconfidence_seed42.pt and
training_config.json remain unchanged. They describe a historical one-output
model, which the strict active four-output loader rejects. Use the new
bias_head_four_bias_seed42.pt for the active schema; only overconfidence has
trained weights in that run.

real_data_evaluation.json retains the original-four historical predictive
metrics unchanged. Its out-of-scope entries were removed in place. The new
four-output run is recorded separately in four_bias_real_data_evaluation.json.
The training_history.csv and official-source manifest are unchanged.

Historical test logs are clearly marked scope-filtered extracts. Their final
historical totals are preserved and are not current collection counts. Their
complete originals remain in Git history. No external archival was performed.
