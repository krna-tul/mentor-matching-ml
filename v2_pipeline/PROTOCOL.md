# Analysis protocol v2 (written on 30 Nov 2026, before the v2 results were computed)

The v1 results on the same 1,096 pairs were already known, so v2 is not a blind study.

1. **Splits.** 30 grouped splits (seeds 1000-1029, the same as in v1). Records that share a course title or a course
   sentence are in one group. For the split-design experiment, 30 random record-level splits use exactly the same
   train/validation/test sizes as the matching grouped split.
2. **Methods.** Majority; TF-IDF cosine threshold; MiniLM cosine threshold; LR, RF and GB on 5 lexical features;
   LR, RF and GB on 8 hybrid features (5 lexical + 3 MiniLM cosines); fine-tuned BERT (manual pairs only).
   BERT with the UniSkill synthetic pairs added to training only is an additional run.
3. **Tuning.** LR, RF and GB: 3-fold inner cross-validation on the training part only (grouped for grouped splits,
   record-level for random splits), selected by average precision. All three use balanced class weights.
   BERT: lr 2e-5, batch 16, best epoch by validation average precision.
   Every method: decision threshold chosen on validation data by macro-F1. Test data are used once per split.
4. **Primary metric.** Macro-F1 (also: average precision, precision and recall of the match class).
5. **Statistics.** Nadeau-Bengio corrected resampled t-test and 95% CI on paired differences. The variance term uses
   1/n + n_test/n_train. Holm correction within each family:
   F1 lexical LR-RF, LR-GB, RF-GB; F2 hybrid minus lexical for LR, RF, GB; F3 BERT minus hybrid LR and, if run,
   BERT+synthetic minus BERT.
   Split design (random minus grouped) is reported per method as a difference of independent split means (exploratory).
6. **Error hypotheses.** Formed on the v1 primary test set (seed 42, 216 pairs), so they are tested only on the other
   880 pairs (disjoint course groups) with out-of-fold predictions (5-fold grouped CV).
   E1: for relevant pairs without shared content words (stop words removed; competency label + description vs title +
   sentence), hybrid LR has higher recall than lexical LR.
   E2: among non-relevant pairs, false matches are partially relevant more often than correct rejections.
   95% CIs come from a bootstrap over course groups.
7. **Ranking.** Same out-of-fold predictions. For competencies with at least one relevant and one non-relevant
   annotated course pair: mean average precision over competencies. Illustrative mentor profiles are not evidence.

## Amendment 1 (30 Nov 2026, after the classical results and 3 BERT runs: seeds 1000-1002)
BERT takes about 4.5 minutes per split on the available laptop. All BERT runs therefore use the first 10 splits
(seeds 1000-1009): grouped/manual, grouped/manual+synthetic and random/manual. Comparisons that include BERT use the
same 10 splits for every method. The reason is compute time, not the observed scores. Nothing else was changed.

## Amendment 2 (30 Nov 2026, after all BERT results)
1. F3 uses the mean test-to-training ratio of its own 10 splits (0.336) instead of that of all 30 splits (0.339).
   Synthetic pairs are not counted as training data.
2. Post hoc check, defined after the BERT results were known and reported whatever it shows. BERT (manual pairs) scored
   about 0.05 higher on random than on grouped splits. For the 10 random splits, saved BERT test predictions are scored
   separately for test pairs that do / do not share a course title or sentence with the training part (pooled over
   splits; descriptive, no test). The two subsets can differ in difficulty, so this check cannot prove a cause.
