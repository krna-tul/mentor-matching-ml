# Analysis protocol v3: zero-shot evaluation on AITU mentorship data

Written on 5 Dec 2026, **before** any model was scored on AITU data and before the department's
assignments were compared with any ranking. The v2 UniSkill results were already known.

## 1. Question
Do models trained only on UniSkill, applied without any further training (zero-shot), rank the mentor that the
department actually assigned higher than simple baselines do?

## 2. Data
* `mentorship_dataset_en.json` (AITU mentorship programme 2026–2027, anonymised: `Mentor_XX`, `Mentee_XX`).
  45 mentors, 11 mentees, 11 department assignments (`ground_truth_pairs`). The file is kept outside the repository.
* The department assignments are read **only** by `step3_evaluate.py`. Steps 1 and 2 never open them.
* Nothing is tuned on AITU data: no thresholds, hyperparameters, mappings or model choices.

## 3. Field mapping (AITU → UniSkill schema)
| UniSkill field | Mentee / mentor field |
|---|---|
| `skill_label` | mentee `requested_topics` (canonical names, joined with "; ") |
| `skill_description` | mentee `help_request_text` |
| `course_title` | mentor `expertise_topics` (canonical names, joined with "; ") + `other_expertise` if present |
| `matched_course_sentence` | mentor `mentorship_approach_text` |

## 4. Vocabulary harmonisation (the two forms use different wording)
Topics (mentor wording → mentee wording):
* Active and interactive learning methods → Active learning methods
* Digital tools and AI in teaching → Digital tools and AI
* Lesson planning and structure → Lesson planning
* Syllabus development and updating → Syllabus development / updating
* Working with LMS, DU, Learn → Working with LMS (Learn, DU, etc.)

Mentor-only topics (Analysis of challenging pedagogical situations; Communication and interaction with students;
Student engagement and motivation; Teaching methodology and pedagogical mastery) are kept unchanged.

Meeting formats (mentee wording → acceptable mentor formats):
* Individual meeting (in person) → Individual consultation (in person)
* Individual meeting (online) → Individual consultation (online)
* Review of my materials → Review of teaching materials (syllabus, assignments)
* I attend the mentor's class → Peer class observation
* Correspondence / consultation via messenger → Individual consultation (online) *(assumption: remote one-to-one contact;
  the mentor form has no messenger option)*

## 5. Hard filters (applied before ranking)
1. **School**: the mentee's school is one of the mentor's schools.
2. **Capacity**: the mentor's own `max_mentees` ≥ 1 (per-mentee ranking); in the joint assignment (§8) no mentor
   receives more mentees than their own `max_mentees`. No fixed limit such as "≤ 2" is used.
3. **Format**: at least one mentee format maps to a format the mentor offers.

Secondary analysis: school filter only (no format filter).

## 6. Methods (one score per mentee–mentor pair)
1. **Random** — expected values computed exactly.
2. **Topic overlap** — Jaccard index of canonical topic sets.
3. **TF-IDF cosine** — v2 feature `min(cos(skill, sentence), cos(skill, title))`, vectoriser fitted on UniSkill.
   Secondary variant: vectoriser fitted on the AITU texts themselves (no labels used).
4. **MiniLM cosine** — v2 feature `min` of the two `all-MiniLM-L6-v2` cosines.
5. **Hybrid LR** — v2 pipeline (5 lexical + 3 MiniLM features, standardised, balanced LR). C chosen by 3-fold grouped
   CV on all 1,096 UniSkill pairs (average precision); refitted on all pairs.
6. **BERT** — v2 settings (`bert-base-uncased`, lr 2e-5, batch 16, max 5 epochs, balanced loss). Trained on UniSkill
   manual pairs minus a 20 % grouped validation part (seed 1000) used only to choose the epoch by average precision.

## 7. Metrics (per mentee, then averaged over the 11 mentees)
Rank of the department-assigned mentor among the filtered candidates. Ties are broken uniformly at random and metrics
are reported as exact expectations.
* Precision@1 (= Hit Rate@1), Hit Rate@3, MRR, mean rank.
* 95 % percentile bootstrap interval over mentees (10,000 resamples) — descriptive only.
No significance tests: with 11 mentees they would not be informative.

## 8. Joint assignment
All 11 mentees are assigned at once with mentor capacities (`max_mentees`) and filters as constraints, maximising the
sum of scores (Hungarian algorithm on capacity slots). Reported: share of mentees assigned to the department's mentor,
averaged over 200 random tie-breaks (Random: 1,000 random score draws).

## 9. Known limitations (stated in advance)
* 11 mentees from one school; about 7 candidates each.
* UniSkill covers ICT and management skills, AITU requests are pedagogical (domain shift).
* Two mentees (Mentee_03, Mentee_09) named a preferred mentor; the name was removed during anonymisation, so the
  models cannot use it while the department probably did.
* The department's choice is one expert decision, not the only correct answer.
