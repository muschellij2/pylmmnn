# S11: precedents and the last robustness checks

The final simulation batch for the paper. It places the retraining bootstrap against
its two closest precedents and folds in the checks a referee is likely to ask for.
Design in `design.py`, runner `run.py` (one `--part` per call), tables `analyze.py`.

| Part | What | Cells | Datasets | Draws |
|---|---|---|---|---|
| r | Austin & Leckie (2020) replication: random-intercept logistic GLMM, ML by 7-node adaptive quadrature, parametric bootstrap percentile intervals for tau2 / VPC | their 24: K in {25, 50, 100} x n in {10, 20} x VPC in {.01, .05, .10, .20} | 200 each | 2000 |
| a | Same designs with a learned mean: GLMM arm, LMMNN Wald, true-f oracle, **fixed-f** bootstrap (their procedure with f-hat plugged in), **retraining** parametric bootstrap, retraining cluster bootstrap (nl_K100 only) | al_K25_n20_v20, al_K100_n20_v05, al_K100_n20_v20; nl_K25_n20_v10, nl_K100_n20_v10 (nonlinear f, 5 noise inputs) | 200 each | 100 (fixed-f 1000, GLMM 2000) |
| b | Mendez & Lohr (2011) / Krennmair & Schmid (2022) correction: cross-fit s2e minus K-hat, the bootstrap variance of the cross-fitted f-hat; bias-corrected cross-fit; bracket [in-sample bcnorm lower, cross-fit upper] | S2's grid_m4_q100, unbal, actigraphy (same data) | 200 each | 30 |
| c | Actigraphy pseudo-true values: LMMNN and true-g oracle at 200, 1000, 5000 subjects | actigraphy | 10 per size | - |
| d | B sensitivity: S2's bootstrap extended to 1000 draws (draws 0-199 are S2's) | grid_m4_q100, actigraphy | 25 each | 1000 |
| e | Training randomness: 10 network seeds per dataset | grid_m4_q100, actigraphy | 50 each | - |
| g | Extra retraining-bootstrap cells | crossed and fam_poisson (S3's data); overfit (network (256, 128, 64, 32), 200 epochs, no early stopping) and step (f + a jump of 1 at x0 = 0) on S2's base-cell data | 200 each | 200 crossed, 100 others |
| h | **Conditional** on part g: negative binomial and probit with the retraining bootstrap. Run only if part g's bootstrap fixes Poisson s2b coverage (bcnorm with the boundary fallback >= 0.90 in fam_poisson; cross-fit covers 0.53, Wald 0.73), a rule fixed before part g was examined. If it does not, the paper assumes the bootstrap would not help these families either and says they are unevaluated | fam_negbin (S3's data, theta = 2), fam_probit (S3's binomial design, probit link) | 200 each | 100 |

Every bootstrap refit also stores its Wald standard errors, so `analyze.py` reports a
bootstrap-t interval next to basic, bias-corrected normal and percentile. Undefined
intervals count as misses and are reported (`undef`).

What is deliberately not here: crossed GLMMs and the real-data application (separate).
Negative-binomial and probit bootstrap coverage only through the conditional part h.

## Running

Local smoke test (minutes): `python simulations/s11_precedents/run.py --part a --cells al_K25_n20_v20 --reps 1 --B 2 --Bf 5 --Bg 5`

JHPCE, from its own clone, so it doesn't disturb running checkouts (`jhpce/s11.sbatch` lists shards, cost and time per part; about
1,600 core-hours in all, most of it part a):

```bash
git clone -q -b sim/s11-precedents https://github.com/muschellij2/pylmmnn.git ~/pylmmnn-s11   # or main once merged
cd ~/pylmmnn-s11 && mkdir -p logs
sbatch --array=0-199%250  simulations/s11_precedents/jhpce/s11.sbatch r 200
sbatch --array=0-999%250  simulations/s11_precedents/jhpce/s11.sbatch a 1000
sbatch --array=0-299%250  simulations/s11_precedents/jhpce/s11.sbatch b 300
sbatch --array=0-29       simulations/s11_precedents/jhpce/s11.sbatch c 30
sbatch --array=0-49 --time=16:00:00 simulations/s11_precedents/jhpce/s11.sbatch d 50
sbatch --array=0-24       simulations/s11_precedents/jhpce/s11.sbatch e 25
sbatch --array=0-799%250  simulations/s11_precedents/jhpce/s11.sbatch g 800
```

Tables: `python simulations/s11_precedents/analyze.py simulations/s11_precedents/results <S2 results dir>`
(the S2 directory, `simulations/s3_factorial/results`, adds the in-sample and bracket rows of part b).

### Part h (only if the part g rule says so)

About 360 core-hours (smoke: negative binomial 17 s and probit 26 s per fit locally; 101
fits per dataset; JHPCE nodes are slower). Submit from a fresh clone of main, so the
running S11 clone is not touched:

```bash
git clone -q https://github.com/muschellij2/pylmmnn.git ~/pylmmnn-s11h
cd ~/pylmmnn-s11h && mkdir -p logs
sbatch --array=0-399%250 simulations/s11_precedents/jhpce/s11.sbatch h 400
```
