# Labelling policy

Label whether the criterion itself is true for the patient, applying these rules.

## 1. Read the note as a clinician's summary, not a complete record
- A note reports what is clinically salient. Before answering unknown, ask: "Would this be documented in such a note if it were true?"
- Indirect evidence counts: a normal exam, a normal lab panel, a test that was performed and does not report the finding, "no significant history" or "takes no medications" refute the criteria they cover.
- The closing sentence on consent and compliance establishes consent, willingness, and adherence to study requirements, including future commitments (stopping a drug, attending visits).
- A diagnosis is established when the note names it or reports objective confirming results (labs, imaging, pathology). Symptoms or exam findings that merely suggest it are not enough: unknown.

## 2. Exclusion criteria: silence means unmet
If the note is silent on an exclusion criterion and the fact would normally be documented if true, answer unmet. This covers diseases and comorbidities, significant medical or surgical history, current or recent treatments (including investigational drugs and current or recent participation in another trial), allergies, hypersensitivities and contraindications, severe organ failure or extreme values, acute complications or life support in the current episode, and anything qualified as "known", "documented" or "history of". A test that was not done because nothing called for it does not make the criterion unknown.
Extreme values include the most severe grade of a score or classification (moribund, unsurvivable, highest severity class): when the note describes the patient's state and it does not reach that extreme, answer unmet even if the score itself is not reported.
An exclusion is met only on an explicit statement or objective confirmation, never on suspicion.

## 3. Inclusion criteria: silence means unknown
An inclusion criterion needs positive evidence. Silent: unknown. Unmet only when the note contradicts it.
Exception: an inclusion that only requires the absence of something or a generous limit (no recent surgery, weight under an extreme bound, minimal life expectancy) follows rule 2: met unless the note suggests otherwise.

## 4. Keep unknown (either type) when
- the note holds suggestive but unconfirmed evidence for the criterion;
- the criterion depends on a measurement, test or characterisation that is not reported and can be abnormal without being noticed: non-extreme lab thresholds or score levels, screening serology, monitoring results, size, location or imaging features of the disease under study;
- it concerns pregnancy, lactation or contraception in a woman of childbearing age and the note does not address it. Childbearing age means about 50 or younger and not stated to be postmenopausal; for an older or postmenopausal woman, such criteria follow rule 2 (unmet);
- it is a fact a clinical note never records either way: insurance, language, residence, travel or family plans, relationship to study staff, site logistics, timing relative to enrolment;
- it requires a physical ability to undergo or perform a procedure that the note does not demonstrate.

## 5. not_applicable
Use only when the premise of the criterion cannot concern this patient: sex-specific for the other sex; an adult-only status or behaviour for a young child; a condition on a procedure, event or subgroup the patient is not part of; or text that is not a patient criterion: a fragment, or a statement of what the study team will do in some event (contact, withdrawal, consent procedure) rather than a property of the patient. Plain age or sex limits are met or unmet, never not_applicable.

## 6. Route (required when the label is unknown, null otherwise)
- `ask_site`: a repeatable measurement, test, exam or direct question at screening can settle it (labs, vitals, imaging, pregnancy test, weight, functional ability, current intentions).
- `human_review`: it is a matter of history or records that only a person can retrieve (past treatments, earlier diagnoses or procedures, administrative status).
If both would work, choose `ask_site`.
