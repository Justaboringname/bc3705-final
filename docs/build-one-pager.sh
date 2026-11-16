#!/bin/sh
# Build docs/proposal-one-pager.pdf from docs/proposal-one-pager.md.
# Needs pandoc and tectonic (brew install pandoc tectonic).
# The body must fit on page 1; the references start on page 2.
set -eu
cd "$(dirname "$0")"

sed 's/^## References$/\\newpage\
\
## References/' proposal-one-pager.md |
  pandoc -f markdown -o proposal-one-pager.pdf \
    --pdf-engine=tectonic \
    --shift-heading-level-by=-1 \
    -V documentclass=article \
    -V fontsize=11pt \
    -V geometry:margin=1in \
    -V colorlinks=true \
    -V linkcolor=black \
    -V urlcolor=black \
    -V header-includes='\usepackage{titlesec}\usepackage{titling}\setlength{\droptitle}{-5.5em}\pretitle{\begin{center}\large\bfseries}\posttitle{\end{center}\vspace{-4.5em}}\setlength{\parskip}{0.35em}\setlength{\parindent}{0pt}\titleformat{\section}{\normalsize\bfseries}{}{0pt}{}\sloppy'

pdfinfo proposal-one-pager.pdf | grep Pages
