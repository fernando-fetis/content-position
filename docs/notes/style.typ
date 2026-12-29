// Layout and notation of the official document (and of the notes of the new-theory skill): import with `#import "/docs/notes/style.typ": *` and compile from the repository root (`make docs`).

// Operators.
#let EE = math.op($bb(E)$)
#let PP = math.op($bb(P)$)
#let Var = math.op($bb(V)$)
#let Cov = math.op("Cov")
#let Re = math.op("Re")
#let Im = math.op("Im")
#let tr = math.op("tr")
#let softmax = math.op("softmax")
#let unif = math.op("Unif")
#let argmin = math.op("arg min", limits: true)
#let argmax = math.op("arg max", limits: true)
#let med = math.op("med", limits: true)
#let cl = math.op("cl")
#let inner(a, b) = $chevron.l #a, #b chevron.r$
#let ind = $bb(1)$  // the indicator, with its condition as a subscript
#let iu = $upright(i)$  // the imaginary unit

// Colours, those of the figures (src/utils/plots.py): blue for links and definitions, terracotta for what is proved.
#let accent = rgb("#1b4f8a")
#let result-color = rgb("#b5574a")

// Statements, in a box with the colour of their kind: definitions, propositions and corollaries share one counter.
#let statement(name, color, title, body) = figure(kind: "thm", supplement: name, outlined: false, block(width: 100%, inset: (x: 0.9em, y: 0.75em), fill: color.lighten(93%), stroke: (left: 2pt + color), align(start)[#text(fill: color)[*#name #context counter(figure.where(kind: "thm")).display()*] (#title)*.* #body]))
#let definition = statement.with("Definición", accent)
#let proposition = statement.with("Proposición", result-color)
#let corollary = statement.with("Corolario", result-color)

// A table with horizontal rules only: above, below and under its header row; it takes the arguments of table.
#let ruled-table(header, ..args) = table(table.hline(), ..header, table.hline(stroke: 0.5pt), ..args, table.hline())

// A prompt shown verbatim.
#let prompt-box(body) = block(width: 100%, inset: 6pt, stroke: 0.5pt + luma(190), raw(body, block: true))

// Marks the changes of a revision round, until the authors review them.
#let rev(body) = text(fill: red, body)

// Back references of the bibliography: each entry ends with links to the pages that cite it. The style gives no key with an entry, so its key is the one whose title in references.bib its text contains (the longest, if several).
#let plain(it) = if type(it) == str { it } else if type(it) != content { "" } else if it.has("text") { plain(it.text) } else if it.has("children") { it.children.map(plain).join() } else if it.has("body") { plain(it.body) } else if it.has("child") { plain(it.child) } else { "" }
#let letters(s) = lower(s).replace(regex("[^a-z0-9]"), "")
#let titles = read("/docs/references.bib").split(regex("(?m)^@")).slice(1).map(e => (e.match(regex("\\{([^,]+),")).captures.first(), letters(e.match(regex("(?m)^\\s*title\\s*=\\s*\\{(.*)\\},?\\s*$")).captures.first())))
#let back-references(entry) = context {
  let text-of = letters(plain(entry))
  let found = titles.filter(((_, title)) => title in text-of).sorted(key: ((_, title)) => -title.len())
  assert(found.len() > 0, message: "no title of references.bib in the entry: " + plain(entry))
  let pages = (:)
  for c in query(cite).filter(c => c.key == label(found.first().first())) {
    let n = str(counter(page).at(c.location()).first())
    if n not in pages { pages.insert(n, c.location()) }
  }
  if pages.len() > 0 [ (#if pages.len() == 1 [p.] else [pp.] #pages.pairs().map(((n, loc)) => link(loc, n)).join(", "))]
}

// The document: a cover page (title, optional abstract and table of contents) and a blank page, both unnumbered, before the body, whose pages are numbered from 1.
#let note(title: "", abstract: none, body) = {
  set page(paper: "us-letter", margin: 2.2cm, numbering: "1")
  set text(font: "New Computer Modern", size: 10.5pt, lang: "es")
  set par(justify: true)
  set heading(numbering: "1.1")
  set math.equation(numbering: "(1)")
  show math.equation.where(block: true): it => if it.has("label") or it.numbering == none { it } else { counter(math.equation).update(n => n - 1); math.equation(it.body, block: true, numbering: none) }  // only labeled equations are numbered
  show selector.or(link, ref, cite, footnote): set text(fill: accent)
  show footnote.entry: it => {
    let loc = it.note.location()
    [#h(it.indent)#super(link(loc, numbering(it.note.numbering, ..counter(footnote).at(loc))))#h(0.05em)#it.note.body]
  }
  show bibliography: it => {
    show regex(", \\)"): ")"  // the style leaves "(2025, )" in conference papers without a month
    show block: b => if b.inset == (:) or b.at("label", default: none) == <entry> { b } else [#block(inset: b.inset, b.body + back-references(b.body)) <entry>]
    it
  }
  show selector.or(figure.where(kind: image), figure.where(kind: table)): set figure(placement: top)
  show figure.caption: it => block(width: 100%, align(start, text(size: 9pt, it)))
  set table(stroke: none)
  show table: set par(justify: false)
  show figure.where(kind: "thm"): set block(breakable: true)
  page(numbering: none)[
    #v(1fr)
    #align(center, text(size: 22pt, weight: "bold", title))
    #v(2.5em)
    #if abstract != none [
      #block(inset: (x: 1.2em))[
        #set text(size: 9.5pt)
        #align(center, text(size: 11pt, weight: "bold")[Resumen])
        #v(0.6em)
        #abstract
      ]
      #v(1.5em)
    ]
    #block(inset: (x: 1.2em))[
      #set text(size: 9.5pt)
      #text(size: 11pt, weight: "bold")[Índice]
      #v(0.6em)
      #show outline.entry.where(level: 1): it => { v(0.6em, weak: true); strong(it) }
      #set outline.entry(fill: box(width: 1fr, repeat(text(fill: luma(170))[.], gap: 0.25em)))
      #outline(title: none, depth: 2, indent: 1.4em)
    ]
    #v(2fr)
  ]
  page(numbering: none)[]
  counter(page).update(1)
  body
}
