---
name: writing
description: 'The writing style of the project and what is specific to its texts: the official document (docs/notes/main.typ, Spanish, Typst) and the ICML paper (docs/paper/, English, LaTeX). Language and voice, titles, punctuation, mathematical rigor and notation, fixed names, statements and proofs, citations, results and numbers, Typst conventions, how a document is revised and audited. Use before writing or editing the document, the paper, their captions or bibliography, a note, a README or any other documentation.'
---

# Writing

Reference files, read the one that applies:
- `documents.md`: the document and the paper of `docs/`, what each holds and how they relate.
- `typst.md`: the macros and environments of `docs/notes/style.typ`, Typst conventions and pitfalls.
- `scripts/check_text.py`: the check to run after every edit (`documents.md`).
- `editing.md`: revising a document round after round (changes in red, surgical edits) and the checklist to audit it.

Figures and captions: the `figures` skill.

## Language and voice
- The document is in Spanish; everything else is in English (the paper, READMEs, figures).
- English: formal and precise, in the register of a good ML paper; "we" for the authors' choices and derivations, no "you", no chatty asides.
- Spanish: formal and impersonal ("se define", "se estudiará", "notar que", "basta con", "Más precisamente,", "En consecuencia,", "es decir,"), never first or second person. The field's English terms stay in English with Spanish articles (la query, las keys, los values, el fine-tuning), never in italics.
- Latin abbreviations in roman: `i.e.,` `e.g.,` `et al.` `vs.` `cf.`.
- Short declarative sentences. No stacked hedges, no filler ("it is important to note that"), no lists of three empty adjectives. Prefer a concrete number or comparison over an adjective.
- Short subsections instead of dense paragraphs; lists only for parallel items. As short as the content allows.
- Motivate each definition before or right after it. Explain a topic once and cross-reference it elsewhere. Say explicitly what is mentioned but not covered.
- A very short aside goes in parentheses. A side comment that would interrupt the reading (a nuance, a convention, an omitted detail) goes in a footnote of one or two sentences, which never carries content the argument needs.

## Titles
Sober, precise noun phrases in sentence case that say what the content is ("Efecto causal de las componentes", "Positional ratio"). Never slogans, claims, narration or questions. No subtitles.

## Characters and punctuation
- No dashes as punctuation, em or en, nor a hyphen used as an aside or a range: use commas, parentheses or a footnote, and write ranges in words. Hyphens only inside compound words and identifiers.
- Straight quotes in the source (Typst typesets them), `«»` for quoted words in Spanish. Three ASCII dots, never the single character. No emojis, no arrows in prose, no invisible characters.
- Mathematical operators inside math, never as loose characters.
- Colons sparingly: more than one per paragraph means a rewrite.
- Check before finishing: `rg -n '[\x{2010}-\x{2015}\x{2212}\x{2026}\x{201C}\x{201D}\x{2018}\x{2019}\x{2190}-\x{2194}\x{00D7}\x{00AD}\x{00A0}\x{200B}-\x{200D}\x{FEFF}\x{2009}\x{202F}]' <file>`; any hit in prose is an error.

## Bold and italic
- Bold only for a new concept at its definition and for the label of a labeled item or paragraph. Never for emphasis.
- Italic only for a non-literal term or the proper name of a technique.
- No bold symbols in math; blackboard bold (ℝ, ℙ, 𝔼, 𝕍) is notation.

## Mathematical rigor
- A reader must be able to reconstruct every quantity from the text alone. Rigor first, but simple: an equation only where it is simpler than the sentence it replaces.
- Every symbol is defined, with its set, at or before its first use. `:=` for definitions, `=` for deduced equalities, `≈` never for an exact one.
- Say over which index each sum, mean or operation runs. A population object and its estimator are different symbols (estimators wear hats, $hat(mu)$).
- $prop$ drops a normalizing constant that adds nothing, said once. No measure theory: state the version that can be justified and add an honest footnote on what is omitted and where to find it.
- A statement holds under its stated hypotheses only, and claims are exact ("at most", "in the median", "in $k$ of the 7 models"), never more than was proved or measured.

## Notation
- Index sets $[N] := {1, ..., N}$; the values of a variable are a set it belongs to ($N in {12, 1024, 4096, 16384}$), never "$N = 12, 1024, ...$".
- $cal(M)_(M,N)(RR)$ for matrices, $Delta^N$ for the simplex, functions as $f : A -> B$, vectors as columns.
- Probability, expectation and variance in blackboard bold with the law as a subscript ($EE_(X tilde p_D)$), or a shorthand defined once: $EE_i$, $EE_j$, $EE_(i,j)$ for the uniform law on $[T-1]$.
- One symbol per object and one object per symbol in the whole text; the same letter in both texts. Before introducing a symbol, check that it is free.
- As little notation as possible: no symbol used only once, no primes or decorations, ϕ never φ, no auxiliary notation inside a proof. Every named operator is a macro, lowercase for classical operators (tr, argmax), capitalized for probabilistic ones (Cov).
- Natural indices: $n$ up to $N$, $k$ up to $K$, $t$ up to $T$; matrices indexed by $i, j$. Variants of one object by subscript ($D_"cal"$), never a new letter.
- Methods are presented in general (any $T$, $F$, $d_h$); concrete values appear only where they are applied.

## Names fixed by the project
- The matrix is decomposed into *componentes* (components): the constant $mu$, the positional $p_j$, the symbolic $s_i$ and the interaction $epsilon_(i j)$. A vector $x$ evaluated at a position is a *símbolo* (symbol), and $w_i^f$ a *factor simbólico*. The component is symbolic, never "content".
- Behavior $b_h = (Var_j (p_j), Var_i (s_i), Var_(i,j)(epsilon_(i j))) \/ Var_(i,j)(A_(i j))$, a point of $Delta^3$; positional ratio $P_h$ and symbolic ratio $S_h = 1 - P_h$. The classes of a head are positional, symbolic and mixed.
- Positional always comes before symbolic, then interaction: in text, lists, tuples, equations and legends.
- Tasks in monospace and in this order: `index`, `category`, `last category`, `fixed point`, `successor`, `text`, with their length, `category`$(N)$. Their types are positional, symbolic, redundant, additive, interaction and composite (`def:task-type`). The pure tasks are `shift`, `search` and `fixed point` (`prop:pure-tasks`).
- Sets: $cal(D)_N$ (the tasks of length $N$) and $cal(D)$; $cal(H)(D)$ (the heads that are not sink on $D$) and $cal(H)^*$ (not sink on any task).

## Statements and proofs
- Definitions, propositions and corollaries go in their environment, never as prose with a bold name. A direct consequence of an earlier statement is a corollary.
- A proof is complete and natural: every non-trivial step justified, earlier results cited and reused, the most direct argument, short paragraphs that open by saying what they show, no "Step N" headers.
- Equations are part of the sentence and take its punctuation. Number only those that are referenced.
- Labels (`def:`, `prop:`, `cor:`, `sec:`, `eq:`, `fig:`, `tab:`) are cited by code and configs, so renaming or removing one is a breaking change: when a block of edits is finished, run `.agents/skills/audit-repo/scripts/labels.py` and fix what it reports.

## Citations
- Cite every model, dataset, method and result that is mentioned, arXiv v1 (it keeps the original year) or else the official venue. Verify every new entry on its page before adding it to `docs/references.bib`; keep only cited entries. No URLs in prose.
- Cite overlapping prior work, describe it faithfully and then place it in the framework; never claim as new what is published.
- When talking to the user about a compiled text, cite statements, figures and sections by their printed number, not their label (`typst query --root . docs/notes/main.typ "figure"`, or `"heading"`).

## Results and numbers
- Every number comes from an experiment's `results/summary.json`, checked model by model, with its comparison, and through the script of its text (`documents.md`). What is pending is marked as such, and conclusions claim only what the finished part supports, exceptions included.
- A measurement is described so that it could be rerun: the tasks $D$, how many prompts, which query, the quantity in the notation of the text ($Q(D)$, variances averaged over prompts before any ratio, `sec:models`), the aggregation (over which heads, ranges over which models) and a conclusion no stronger than the numbers.
- The prose gives conclusions with one or two key numbers each; the rest goes in tables and figures.
- The texts never name experiments, files, folders, configuration keys or tools: an analysis is named by what it measures.
