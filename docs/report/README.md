# CS 520 final project report

**Nikil Gokul (ng674) and Andy Chen (ac2155)**
Rutgers University · CS 520: Principles of AI · December 2026

- [Final report PDF](CS520_Final_Report.pdf)
- [Overleaf project ZIP](CS520_Overleaf_Source.zip)
- [Readable LaTeX source](main.tex)

In Overleaf, choose **New Project → Upload Project**, upload the ZIP, select
`main.tex`, and compile with **pdfLaTeX**. The ZIP includes all figures,
bibliography entries, and numeric source records. The standalone `main.tex`
shown here needs the ZIP's `figures/` directory to compile.

The revised report has 16 pages and 11 figures. Its primary contribution is the
supervised-imitation WAIT/FIRE tree, deterministic at inference time, integrated
with geometric aiming and the physical rig. PPO is a separate simulation study;
its learning curves are in a supporting appendix. Synthetic teacher agreement
is explicitly distinguished from physical optical accuracy.

The underlying reported code snapshot is
[`f061350`](https://github.com/ng674/Laser-Turret/tree/f0613508011404fa1e21c994b8ae06da044795fd).
Later repository documentation/publication commits do not change that experiment
snapshot. Physical images in the package are selected recorded frames; additional
raw runs and detector caches remain machine-local.
