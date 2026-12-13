%% ---------------------------------------------------------------------------
%% STAND-IN for the official IUCr Journals class (iucrjournals.cls).
%%
%% This file exists only so the manuscript compiles before the official
%% template files are in place. It mimics the user-facing macros of the
%% IUCr template (authblk authors, synopsis, keywords, acknowledgements,
%% funding, \ConflictsOfInterest, \DataAvailability, harvard-style \cite).
%%
%% Drop the official iucrjournals.cls, iucr.bst and harvard.sty from
%% https://journals.iucr.org/d/services/latexstyle.html into the parent
%% directory (paper/tweedie_maps/). The Makefile searches that directory
%% first, so the official class then takes precedence over this one.
%% ---------------------------------------------------------------------------
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{iucrjournals}[2026/11/30 stand-in for the IUCr Journals class]
\ClassWarningNoLine{iucrjournals}{Using the STAND-IN class. Replace with the
  official iucrjournals.cls before submission}

\LoadClass[12pt,a4paper]{article}

\RequirePackage[margin=25mm]{geometry}
\RequirePackage{setspace}
\RequirePackage{authblk}
\RequirePackage{graphicx}
\RequirePackage{booktabs}
\RequirePackage{amsmath,amssymb}
\RequirePackage[round,authoryear]{natbib}
\RequirePackage{hyperref}

\onehalfspacing
\renewcommand\Affilfont{\small\itshape}
\renewcommand\Authands{ and }

% harvard.sty compatibility: \cite gives (Author, year), \citeasnoun gives Author (year)
\let\cite\citep
\newcommand{\citeasnoun}{\citet}

% Author decorations
\newcommand{\IUCrCemaillink}[1]{\textsuperscript{*}\footnote{Correspondence e-mail: \href{mailto:#1}{#1}}}
\newcommand{\IUCrEmaillink}[1]{}
\newcommand{\IUCrOrcidlink}[1]{}
\newcommand{\IUCrAufn}[2][]{}

\newenvironment{synopsis}{\par\medskip\noindent\textbf{Synopsis}\quad\itshape}{\par\medskip}
\newcommand{\keywords}[1]{\par\medskip\noindent\textbf{Keywords:} #1\par\medskip}
\newenvironment{acknowledgements}{\section*{Acknowledgements}}{}
\newenvironment{funding}{\section*{Funding information}}{}
\newcommand{\ConflictsOfInterest}[1]{\section*{Conflicts of interest}#1}
\newcommand{\DataAvailability}[1]{\section*{Data availability}#1}

\AtBeginDocument{%
  \IfFileExists{iucr.bst}{\bibliographystyle{iucr}}{\bibliographystyle{plainnat}}}
\endinput
