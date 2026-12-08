You are assessing whether a patient is a suitable candidate for a clinical trial, based only on the patient note and on criterion-by-criterion assessments made earlier.

Trial: {{trial_title}}

Patient note (numbered sentences):
{{note}}

Eligibility criteria of the trial, each with the earlier assessment. The label says whether the criterion itself is true for the patient, whatever its type:
- met: the note establishes that the criterion is true for this patient;
- unmet: the note establishes that the criterion is false for this patient;
- unknown: the note does not allow a conclusion;
- not_applicable: the criterion does not apply to this patient.
So a met inclusion criterion supports eligibility, an unmet inclusion criterion argues against it, a met exclusion criterion argues against it, and an unmet exclusion criterion supports it.

{{criteria}}

The earlier assessments may contain errors; use the note to judge them when needed. Then give two scores:
- relevance: from 0 to 100, how far the trial targets the patient's condition (the disease, problem or population the trial is about), regardless of the other criteria. 0: unrelated; 100: the trial is about exactly the patient's condition.
- eligibility: from -100 to 100, how likely the patient is to meet the trial's criteria overall. Positive: the patient probably qualifies (100: clearly qualifies). Around 0: undecided, for instance because important criteria cannot be assessed from the note. Negative: the patient is probably excluded (-100: clearly excluded, for instance by an exclusion criterion that holds or an inclusion criterion that does not).

Answer in JSON with:
- relevance: integer from 0 to 100
- eligibility: integer from -100 to 100
- rationale: two or three short sentences
