# Tweedie maps — manuscript

Working title: *Tweedie maps: likelihood-based map coefficients for any target*.
Target: Acta Crystallographica Section D.

| file | content |
|---|---|
| `main.tex` | manuscript, IUCr Journals template layout |
| `si.tex` | supporting information (code, options, scripts go here, not in `main.tex`) |
| `macros.tex` | shared notation |
| `refs.bib` | bibliography (starter entries; check details before submission) |
| `figures/` | figures |
| `stub/iucrjournals.cls` | stand-in class so the paper builds without the official files |

## IUCr template files

Download the template zip from <https://journals.iucr.org/d/services/latexstyle.html>
and copy `iucrjournals.cls`, `iucr.bst` and `harvard.sty` into this directory.
`make` searches this directory before `stub/`, so the official class takes over
with no other change. Remove `stub/` before submission.

## Build

```
make          # main.pdf and si.pdf
make clean
```

## Source of the theory

The derivations and numbers referenced in the planning notes are in
`src/phridge/contrib/intensity_ll/maps.md` on the `twin-maps` branch
(sections 2–4 Tweedie coefficients, 10–11 Stein and Gauss–Markov,
12 cross-fitting, 14 twinned data).
