# Person 4 implementation report

This earlier path now describes the current four-bias implementation. Complete original versions remain in Git history.

## Architecture and training

Classification logits/probabilities have shape `(B, 4)`. Ordinal logits have
shape `(B, 4, 4)` (four cumulative thresholds for five levels), and intensity
predictions have shape `(B, 4)`, values 0-4. Heads reject subsets, reordered
names and additional outputs. Masked losses ignore unassessable targets.

Bias-specific training still uses four columns, masking every target except
the selected task. Checkpoints record all four bias names plus the names of
actually trained tasks; an output slot does not establish trained capability.

The new seed-42 overconfidence baseline uses a placeholder MLP, not ModernBERT.
Test n=320: AUROC 0.721, intensity QWK 0.436. See
`four_bias_real_data_evaluation.json` for exact metrics and validation selection.
The other outputs were not trained in this run. Historical valid overconfidence
results and its one-output checkpoint are retained separately, without weight
conversion or relabeling; they are incompatible with the strict active loader.


The canonical order is anchoring, framing, confirmation, overconfidence. Full evidence and latest validation are in `person4_final_implementation_report.md`, `four_bias_dataset_analysis.json`, `four_bias_real_data_evaluation.json` and `four_bias_test_results.txt`. No other team member implementation has been changed.
