// Builds Assignment8_Plan.pdf from Assignment8_Plan.md.
// Run from the repo root: typst compile Planning/build_pdf.typ Planning/Assignment8_Plan.pdf
#import "@preview/cmarker:0.1.6": render

#set document(title: "Assignment 8: Task List, Milestones, Timeline, and Effort Matrix")
#set page(paper: "us-letter", flipped: true, margin: 1.6cm, numbering: "1")
#set text(size: 10pt)
#set par(leading: 0.6em, spacing: 0.9em)
#show heading.where(level: 1): set text(size: 15pt)
#show heading.where(level: 2): set text(size: 12.5pt)
#show heading.where(level: 3): set text(size: 11pt)
#show heading: set block(above: 1.3em, below: 0.7em)
#set table(stroke: 0.4pt + luma(160), inset: 4pt)
#show table: set text(size: 8.5pt)
#show table.cell.where(y: 0): set text(weight: "bold")

#render(read("Assignment8_Plan.md"))
