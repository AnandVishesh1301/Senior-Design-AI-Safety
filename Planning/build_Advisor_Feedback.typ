// Builds Presentation/Advisor_Feedback.pdf from Presentation/Advisor_Feedback.md.
// Run from the repo root: typst compile --root . Planning/build_Advisor_Feedback.typ Presentation/Advisor_Feedback.pdf
#import "@preview/cmarker:0.1.6": render

#set page(paper: "us-letter", margin: 1.2cm, numbering: "1")
#set text(size: 9.5pt)
#set par(leading: 0.6em, spacing: 0.9em)
#show heading.where(level: 1): set text(size: 15pt)
#show heading.where(level: 2): set text(size: 12.5pt)
#show heading.where(level: 3): set text(size: 11pt)
#show heading: set block(above: 1.3em, below: 0.7em)
#set table(stroke: 0.4pt + luma(160), inset: 3pt)
#show table: set text(size: 8.5pt)
#show table.cell.where(y: 0): set text(weight: "bold")
#show raw.where(block: true): set text(size: 8pt)

#render(read("../Presentation/Advisor_Feedback.md"))
