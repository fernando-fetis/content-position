---
name: new-theory
description: 'Turning handwritten mathematics (photos or scans of new results, proof sketches, diagrams) into a Typst transcription and then iterating on it with the user: checking it, searching the literature, proposing variants, simplifying proofs, testing it numerically, and eventually moving it into docs/ or into an experiment. Use whenever the user points to handwritten or photographed math, or wants to discuss a new idea, statement or proof sketch.'
---

# New theory

Ideas are developed by hand (a statement, a variant, a proof sketch, a diagram), and photos or scans of them are dropped in `.temp/`. This skill takes them to the repository: a faithful transcription, then a conversation that checks and improves the idea, then, if it survives, its place in `docs/` or in an experiment.

## 1. Transcribe
- Read every page and write `.temp/<topic>.typ` from `template.typ` (next to this file), compiled with `typst compile --root . .temp/<topic>.typ`.
- Be faithful to the order and the words of the manuscript, with the project's notation where it uses it. Correct and complete nothing: mark an unreadable symbol or step with *[?]* and a question, and a gap in an argument with *[falta]*. A diagram becomes a short description or a small figure.
- Report the transcription in a few lines, with every [?] for the user to resolve.

## 2. Discuss
Once the user confirms the transcription, work on what is useful for the idea, one question at a time, and write each conclusion in the second section of the note:
- *Correctness*: every step, hypotheses included; the counterexample or the missing hypothesis when something fails; whether the result holds.
- *Value*: whether it says something new, and what it would add (a statement, a sharper bound, a simpler proof, a measurement).
- *Literature*: the result or its close relatives, with links. What is published is never presented as new.
- *Variants*: more general, sharper or more natural versions, and which is worth pursuing.
- *Proof*: whether it can be more direct or reuse statements of `docs/`.
- *Numerical check*: a short script in `.temp/` (numpy, synthetic data) before investing in a proof.
- *Experiment*: whether the idea predicts something measurable on the models, and how to test it.

## 3. Move it into the repository
Only when the user decides: the statement goes into the document and its proof into the paper (`writing` skill); a measurement becomes a new case or analysis of an experiment, or a new experiment (`experiment` skill). Nothing in the repository depends on the files of `.temp/`.
