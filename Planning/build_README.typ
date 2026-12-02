// Builds README.pdf, the design report, from README.md.
// Run from the repo root: typst compile --root . Planning/build_README.typ README.pdf
// Relative links point at the cs5001-final tag on GitHub so they work from the PDF.
#import "@preview/cmarker:0.1.6": render

#let repo = "https://github.com/AnandVishesh1301/Senior-Design-AI-Safety/blob/cs5001-final/"

#set page(paper: "us-letter", flipped: true, margin: 1.4cm, numbering: "1")
#set text(size: 10pt)
#set par(leading: 0.6em, spacing: 0.9em)
#show heading.where(level: 1): set text(size: 16pt)
#show heading.where(level: 2): set text(size: 13pt)
#show heading.where(level: 3): set text(size: 11pt)
#show heading: set block(above: 1.3em, below: 0.7em)
#set table(stroke: 0.4pt + luma(160), inset: 4pt)
#show table: set text(size: 8.5pt)
#show table.cell.where(y: 0): set text(weight: "bold")
#show raw.where(block: true): set text(size: 8pt)
#show link: set text(fill: rgb("#1a4f8b"))

#render(
  read("../README.md"),
  scope: (
    image: (path, alt: none) => image("../" + path, alt: alt, width: 85%),
    link: (dest, body) => {
      if type(dest) != str {
        link(dest, body)
      } else if dest.starts-with("http") or dest.starts-with("mailto:") {
        link(dest, body)
      } else if dest.starts-with("#") {
        body
      } else {
        link(repo + dest, body)
      }
    },
  ),
)
