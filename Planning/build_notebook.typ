// Builds a design notebook PDF. Pass the notebook with --input, from the repo root:
// typst compile --root . --input nb=notebooks/ramesh_notebook.md Planning/build_notebook.typ notebooks/ramesh_notebook.pdf
#import "@preview/cmarker:0.1.6": render

#set page(paper: "us-letter", margin: 2cm, numbering: "1")
#set text(size: 10.5pt)
#set par(leading: 0.65em, spacing: 1em)
#show heading.where(level: 1): set text(size: 16pt)
#show heading.where(level: 2): set text(size: 12.5pt)
#show heading: set block(above: 1.3em, below: 0.7em)
#set table(stroke: 0.4pt + luma(160), inset: 4pt)

#render(read("../" + sys.inputs.at("nb")))
