# Build the manuscript and SI. The paper directory is searched before stub/,
# so the official iucrjournals.cls / iucr.bst / harvard.sty win once present.
export TEXINPUTS := .:./stub//:$(TEXINPUTS)
export BSTINPUTS := .:./stub//:$(BSTINPUTS)

LATEXMK = latexmk -pdf -interaction=nonstopmode -halt-on-error

all: main.pdf si.pdf

main.pdf: main.tex macros.tex refs.bib
	$(LATEXMK) main.tex

si.pdf: si.tex macros.tex refs.bib
	$(LATEXMK) si.tex

clean:
	latexmk -C main.tex si.tex

.PHONY: all clean
