# Code ↔ Paper alignment — Reviewer R1 comments 1–3

This release reconciles the code with the revised manuscript. Changes are additive and
documentation-only except the NER macro convention; **no reported run is altered**.

## Comment 1 — Silver RE labels / labelling rules
- The full labelling rule set is published in one place (appendix, tagged `C1`):
  `REL_INVENTORY_15` (14 relations + NONE), `G_COLLAPSE` (g·), `P_TYPE_COMPAT` (P).
- All three labellers are now present in the released code, with the reported one marked:
  - `assign_coarse_rel(...)` — entity-type + frequency counter — **used for all reported runs**.
  - `choose_relation_from_triggers(...)` — lexical triggers — development stage, not used.
  - `heuristic_rel_label(...)` — English DIS–CON sentence-context cues — development stage, not used.
- Trivial baseline the reviewer asked for: `type_distance_baseline(h_type, t_type, start_dist, d_max)`
  — predicts the coarse label from entity types + distance alone, no sentence content, no counter.
- Note: the trigger/context lexicons are representative reconstructions matching Appendix A's
  described behaviour. If you kept the exact original lexicons, paste them into `TRIGGER_LEXICON`
  and `_CONTEXT_CUES`; the control flow is already the reported one.

## Comment 2 — Evaluation sets / protocols
- This file is labelled **Protocol A** (original controlled, `VAL_SPLIT = 0.2`, rebalancing on
  train **and** validation). Appendix note `C2` states this and that its validation scores are
  measurements under the rebalanced silver-reference protocol, not natural-text estimates.
- **Protocol B** (deduplicated 70/15/15, train-only rebalance, untouched dev/test, token- and
  entity-level metrics) is the separate natural-split scripts and must be shipped alongside — the
  two protocols are documented as distinct and not merged.

## Comment 3 — Silver NER + English Macro-F1
- "gold NER + silver RE" → **"silver NER + silver RE"** (KD comment corrected; both layers silver).
- NER Macro-F1 now averages over **labels present in each language** in `eval_ner_teacher` and
  `eval_ner_student` (English = 5 labels, Hindi = 9); the 9-label value is still printed for
  traceability. Hindi is unchanged; English rises from the 9-label 0.4711 to ~0.8480, matching the paper.
- Provenance documented in appendix note `C3`: Hindi = gazetteer longest-match; English = scispaCy
  `en_ner_bc5cdr_md` + `en_ner_bionlp13cg_md` → coarse map (`EN_SCISPACY_TO_COARSE`); SYM/PER absent in English.
- `per_language_macro_f1(...)` helper provided; strict entity-level micro-F1 remains the separate
  `compute_entity_metrics` (not a rescaling of token macro).

## Files
- `HiEn_TriDistillIE_2T_3T_4T_Extended_aligned.py` / `.ipynb` — the aligned Protocol-A release (identical changes in both).
