# MicroFlow v2 — Statistical and mathematical methods

Status: implementation reference for `microflow 2.1.0` (2026-12-10; 2.0.0: 2026-11-30). Every statement below is
matched to a function in `src/microflow/`. Section numbers in the code docstrings refer to the PRD
(`docs/v2/MICROFLOW_V2_PRD.md`). Changes relative to PRD 2.0-final are listed in section 12.

## 1. Notation

| Symbol | Meaning |
|---|---|
| $T$ | rooted analysis tree: the GTDB r226 reference (bac120 and ar53 joined at a synthetic root, domain edges of length 1) pruned to the tips observed in the data, with unary nodes suppressed (lengths added) |
| $v=0,\dots,V-1$ | nodes in depth-first preorder; node $v>0$ owns the edge $e(v)$ to its parent, $E=V-1$ edges |
| $b_e\ge 0$ | branch length of edge $e$ |
| $i=1,\dots,n$ | analysis tips (reference leaves, or zero-length pseudo-tips for features resolved above species) |
| $A\in\{0,1\}^{E\times n}$ | incidence: $A_{ei}=1$ iff tip $i$ lies below $e$ |
| $x_s\in\Delta^{n-1}$ | relative abundance of sample $s$ on the tips, renormalised to the placed mass |
| $m_s=Ax_s$ | edge masses of sample $s$ |

Preorder makes the tips below any node a contiguous range $[\ell_v,h_v)$, so
$(Ad)_e=c_{h_v}-c_{\ell_v}$ with $c$ the prefix sums of $d$; $A$ is never formed (`TransportSpace.edge_values`).

## 2. Tree-Wasserstein distance and the flow space

For profiles $x,y$ on $T$,

$$
W_1(x,y)=\sum_{e} b_e\,\lvert (A(x-y))_e\rvert=\lVert A(x-y)\rVert_{\mathrm{KR}},
$$

the Kantorovich–Rubinstein (KR) norm of the signed measure $x-y$; this equals unnormalised weighted
UniFrac (Evans & Matsen 2012; verified numerically against scikit-bio in `tests/unit/test_tree_space.py`).

The **flow space** is $\mathcal F=\{A\delta:\mathbf 1^\top\delta=0\}$, of dimension $n-1$. A vector
$f\in\mathbb R^E$ lies in $\mathcal F$ iff it is conserved: $f_{e(v)}=\sum_{c\in\mathrm{ch}(v)}f_{e(c)}$ for
every internal $v\neq 0$, and $\sum_{c\in\mathrm{ch}(0)}f_{e(c)}=0$ (`conservation_matrix`). On
$\mathcal F$, $A$ is invertible: $\delta_i=f_{e(i)}$, the flow on the tip's pendant edge (`tip_values`).

**Invariance under pruning.** If $\delta_i=0$ for every tip outside a set $S$, then
$\lVert A\delta\rVert_{\mathrm{KR}}$ is the same on $T$ and on $T$ pruned to $S$ with unary nodes
suppressed, because every edge of the pruned tree is a union of original edges carrying the same
flow, and edges leading only to removed tips carry zero flow. This licenses comparing flows from
different data sets on the pruned union of their tips (section 10).

## 3. Transport regression (the contrast estimator)

For a contrast with predictor $z_s$ (binary 1 = case, 0 = control; continuous; ordinal scores
$0,\dots,K-1$; or paired), strata $k$ (study, or subject for paired designs) and covariates $c_s$,
each edge follows

$$
m_{se}=\alpha_{k(s)e}+\beta_e z_s+\gamma_{k(s)e}^\top c_s+\varepsilon_{se},
$$

with stratum fixed effects and stratum-specific covariate slopes. Let $Q_k$ be an orthonormal basis of
$[\mathbf 1, C_k]$ in stratum $k$ (column-pivoted QR, rank-revealing) and $\tilde z_k=(I-Q_kQ_k^\top)z_k$.
By Frisch–Waugh–Lovell the pooled OLS coefficient is

$$
\hat\beta=A\hat\beta^{\mathrm{tip}},\qquad
\hat\beta^{\mathrm{tip}}=\frac{\sum_k X_k^\top\tilde z_k}{\sum_k \tilde z_k^\top\tilde z_k}.
$$

Because $\mathbf 1^\top\tilde z_k=0$ and every row of $X_k$ sums to one,
$\mathbf 1^\top\hat\beta^{\mathrm{tip}}=0$: **the estimate is an exact flow** ($\hat\beta\in\mathcal F$).

* Binary $z$ without covariates: $\tilde z_k^\top\tilde z_k=n_{1k}n_{0k}/N_k$ and $\hat\beta$ is the
  Cochran–Mantel–Haenszel-weighted mean of per-study mean differences
  $\bar m_{1k}-\bar m_{0k}$ (tested identity).
* Continuous $z$: per-unit transport; ordinal: linear trend in the scores.
* Paired: strata are subjects, so within-stratum permutation is a sign flip of the within-pair difference.

Design rules (`build_design`):

* Missing covariates ("mixed" rule): within stratum $k$, a covariate missing for more than half of
  the stratum's samples (typically never recorded by that study) is not adjusted for in that stratum;
  for the covariates kept, samples with a missing value are dropped (complete cases within stratum).
  A single missing value therefore never removes a confounder from a stratum. The adjustment set of
  every stratum is listed in the report, and the pooled $\hat\beta$ is a precision-weighted
  combination of stratum effects estimated with these (possibly different) adjustment sets.
* A constant covariate is dropped in its stratum; a stratum with fewer than 2 samples or
  $\tilde z_k^\top\tilde z_k\le10^{-10}$ is dropped and listed; strata with fewer than 3 residual
  degrees of freedom ($n_k-\operatorname{rank}Q_k-1<3$) are flagged.
* Paired designs (strata = subjects, two samples each) take no covariates: subject-level covariates
  are controlled by design, and two samples leave no residual degrees of freedom for
  stratum-specific slopes.

**Standard error.** The heteroscedasticity-consistent HC3 sandwich (MacKinnon & White 1985; Long &
Ervin 2000) with the leverages of the full design,

$$
\widehat{\operatorname{Var}}(\hat\beta_e)=\frac{1}{D^2}\sum_i\frac{\tilde z_i^2\,r_{ie}^2}{(1-h_i)^2},\qquad
r=e-\hat\beta\tilde z,\quad e_k=(I-Q_kQ_k^\top)M_k,\quad h_i=\lVert Q_{k,i}\rVert^2+\tilde z_i^2/D,
$$

with $D=\sum_k\tilde z_k^\top\tilde z_k$. It is reported for every edge and module and studentises the
test statistic $t_e=\hat\beta_e/\widehat{\mathrm{SE}}_e$ (section 4).

## 4. Permutation inference

### 4.1 Scheme

Studentised Freedman–Lane permutation (Freedman & Lane 1983). Within each stratum the
reduced-model residuals $e_k$ are permuted, re-projected onto the residual space and the full model
is refitted:

$$
e^*_k=(I-Q_kQ_k^\top)P_ke_k,\qquad \beta^*=\tilde z^\top e^*/D,\qquad r^*=e^*-\beta^*\tilde z,\qquad
t^*=\beta^*\Big/\sqrt{\textstyle\sum_iw_ir_i^{*2}},\quad w_i=\frac{\tilde z_i^2}{(1-h_i)^2D^2}.
$$

All statistics are recomputed for the same draw, preserving their joint dependence. Without
covariates $(I-Q_kQ_k^\top)P_ke_k=P_ke_k$, so this is permutation of samples within strata and the
test is exact under within-stratum exchangeability. With covariates it is asymptotically exact.

Why studentise. The coefficient alone is not pivotal. (i) With covariates its permutation variance
is $\lVert\tilde z\rVert^2\lVert e\rVert^2/((n_k-1)D^2)$, whereas $\mathbb E\lVert e\rVert^2=(n_k-r_k)\sigma^2$: the
permutation null is too narrow by about $(n_k-r_k)/(n_k-1)$, and the test is anti-conservative with
many covariates in small strata (independent review: rejection 0.085 and 0.198 at nominal 0.05 for
5 and 6 covariates in strata of 20 and 12). (ii) When groups differ in dispersion, a permutation test
of an unstudentised mean difference tests equality of distributions, not of means, and is invalid for
$\beta_e=0$ in unbalanced designs (Romano 1990). Studentised permutation tests are asymptotically
valid for the mean null under unequal variances (Janssen 1997; Chung & Romano 2013), and
Freedman–Lane with a pivotal statistic is the most accurate partial-regression permutation scheme in
simulations (Anderson & Legendre 1999; Winkler et al. 2014). Measured after the change: 0.044–0.062
with up to 8 covariates per stratum, 0.057 for a variance ratio of 4 with 1:2 imbalance (tests in
`tests/property/test_verification.py`).

Cost. The expansion
$\sum_iw_ir_i^{*2}=\sum_iw_ie_i^{*2}-2\beta^*\sum_iw_i\tilde z_ie^*_i+\beta^{*2}\sum_iw_i\tilde z_i^2$
reduces each permutation to three matrix products per stratum ($2q$ more with $q$ covariate
columns); the implementation is checked against a brute-force refit with explicit HC3.

Monte-Carlo p-values are $p=(b+1)/(B+1)$ with $b$ the number of permutation statistics at least as
extreme as observed, near-ties counted as exceedances (Phipson & Smyth 2010). Default $B=9999$.

### 4.2 Statistics

| Test | Statistic | Null |
|---|---|---|
| edge, two-sided | $\lvert t_e\rvert$ (permutation) | $\beta_e=0$ |
| edge, one-sided | $t_e$, $-t_e$ (permutation) | used by partial conjunction (4.5) |
| module $M$ | $\lvert t_M\rvert$ for the module's relative mass $\sum_{i\in M}x_i$ (permutation) | no change of the module's mean relative mass |
| taxon $\tau$ | Simes combination of the edge p-values of $E(\tau)$, the edges whose whole subtree lies inside $\tau$ | intersection: no mean flow on any edge inside $\tau$ |
| global, mean shift | Simes combination of all edge p-values | no mean flow on any edge |
| global, distributional (omnibus) | $\lVert\hat\beta\rVert_{\mathrm{KR}}$ (permutation; Huh–Jhun rotation in strata with covariates) | profiles exchangeable within strata (no difference of any kind) |
| global, rank omnibus (binary) | $\sum_e b_e\lvert Z^{vE}_e\rvert$ (section 4.4a) | profiles exchangeable within strata |
| overall decision | $p_{\mathrm{overall}}=\min\{1,2\min(p_{\mathrm{KR}},p_{\mathrm{rank}})\}$ (section 4.4a) | profiles exchangeable within strata: a test of **any distributional difference**, not of a mean shift |

The omnibus KR test is exact for the distributional null when there are no covariates and detects
shifts and dispersion differences (like PERMANOVA); it is labelled "any difference". The same holds
for the rank omnibus and therefore for the overall decision built from both: a small
$p_{\mathrm{overall}}$ says that the two groups' profiles do not come from one distribution (a
shift, a difference in spread, or both); the branch-level mean and rank tests and the dispersion
diagnostic say which. Because the
unstudentised coefficient is not pivotal with covariates (section 4.1), strata with covariates use the
Huh & Jhun (2001) scheme for this test: the reduced-model residuals are rotated into an orthonormal
basis $U_k$ of the $(n_k-r_k)$-dimensional residual space and those coordinates are permuted
(exact for i.i.d. Gaussian errors, approximately exact otherwise). Measured: 0.06, 0.03 and 0.07 at
nominal 0.05 with 0, 5 and 6 covariates per stratum (previously 0.087 and 0.373 with covariates). Sums of
studentised statistics (e.g. $\sum_eb_e\lvert t_e\rvert$) were evaluated and rejected: their permutation
distribution depends on the joint correlation of edges, which differs between groups when
dispersions differ (review simulation: rejection 0.35–0.66 at nominal 0.05).

### 4.3 Generalised Pareto tail

When fewer than 10 permutation statistics reach the observed value, the upper tail is modelled by a
generalised Pareto distribution (GPD) fitted to the $N_{\mathrm{exc}}=\min(250,\lfloor B/10\rfloor)$ largest
permutation statistics (Knijnenburg et al. 2009): $p=\frac{N_{\mathrm{exc}}}{B}\,\bar F_{\mathrm{GPD}}(x_{\mathrm{obs}}-t)$,
with threshold $t$ midway between the $N_{\mathrm{exc}}$-th and $(N_{\mathrm{exc}}+1)$-th largest values. The tail
model is used only when $N_{\mathrm{exc}}\ge100$ ($B\ge1000$). Parameters by probability-weighted moments
(Hosking & Wallis 1987) with the shape constrained to $\xi\ge0$; the fit is accepted if the
Kolmogorov–Smirnov distance is at most $1.36/\sqrt{N_{\mathrm{exc}}}$ (fitted parameters, so a lenient check),
otherwise the Monte-Carlo value is kept. An accepted GPD estimate replaces the Monte-Carlo value.

Accuracy. Because the GPD is used only beyond the 10th largest permutation value, the excess
survival at $x_{\mathrm{obs}}$ is at most $10/N_{\mathrm{exc}}\le0.1$; there the exponential tail substituted for a fitted
$\xi<0$ lies above the bounded fit, so the substitution is conservative. For light (Gaussian-type)
tails — the case for studentised statistics — the exponential/GPD extrapolation is conservative. For
heavy-tailed nulls it can be anti-conservative far out in the tail: the review measured a type I
error of 1.3× (α = 10⁻⁴), 2.0× (10⁻⁵) and 3.8× (10⁻⁶) the nominal level for $\lvert t_3\rvert$ nulls with
$B=9999$. Results that rest on p-values far below $1/B$ should therefore be confirmed with more
permutations (`permutations=` in the design).

### 4.4 Multiplicity over edges and taxa

* Independent filtering (Bourgon et al. 2010): branches that carry non-zero mass in fewer than 5% of
  the analysed samples (`min_test_prevalence`) are estimated and drawn but not tested. Pooled
  prevalence is invariant under within-stratum permutation, so the remaining tests stay exact; the
  filter removes near-empty branches from the multiplicity burden (in the Metalog discovery atlas,
  2,331–3,165 of 9,998 branches are tested per contrast). Untested branches enter partial
  conjunction as $p=1$; a taxon all of whose branches are untested is itself untested, and untested
  hypotheses leave their TreeBH family (they count neither in its BH step nor in the size ratio
  $R_j/\lvert\mathcal F_j\rvert$). Because a branch's prevalence is never larger than that of the
  branch above it, the untested hypotheses form whole subtrees, and the filtered hypothesis tree is
  fixed given the label-free data, so the TreeBH guarantee carries over.
* Edges: Benjamini–Hochberg (BH) $q$-values; Benjamini–Yekutieli (BY) $q$-values are reported
  alongside because nested edge statistics are dependent and not known to be PRDS.
* Taxa: TreeBH (Bogomolov et al. 2021) over the GTDB rank hierarchy from phylum to species (the first
  family is the set of phyla). The children of a selected taxon form a family tested by BH at level
  $q\prod_jR_j/\lvert\mathcal F_j\rvert$ over its ancestor families $j$ ($R_j$ selections out of $\lvert\mathcal F_j\rvert$).
  Node p-values are Simes combinations of edge p-values, as in Bogomolov et al.; the selective-FDR
  guarantee holds under independence or PRDS, so flat BY $q$-values over all taxa are reported as the
  dependence-robust alternative.
* "Top clades" for display: significant edges whose nearest significant ancestor is absent or of the
  opposite sign (a presentation rule, not a test).
* With two domains the two edges below the synthetic root carry equal and opposite flows; their
  hypotheses are duplicates (one extra hypothesis in about $10^4$).

### 4.4a Typical-sample consistency check (studentised stratified rank test)

The flow is a difference of means, and the branch tests of §4.2 test mean change. Microbiome
abundances are heavy-tailed: a lineage can be higher in most case samples while a few control samples
carry very large amounts, so that the means barely differ (blinded round 2: *Streptococcus* after
gastrectomy, medians 1.07 % vs 0.30 %, means 2.55 % vs 1.98 %). Beside every tested branch and module
MicroFlow therefore reports a stratified rank test of the edge mass (binary contrasts).

**Estimand.** The stratified relative effect
$p=\sum_k w_k p_k$, $p_k=P(X_{0k}<X_{1k})+\tfrac12P(X_{0k}=X_{1k})$, the probability that a case
sample carries more of the lineage than a control sample of the same stratum ($p=1/2$: no tendency),
with van Elteren weights $w_k\propto n_{1k}n_{0k}/(n_k+1)$, $\sum_kw_k=1$ (the weights of the van
Elteren statistic on the $p$ scale). It is reported as `rel_effect_rank`.

**Statistic.** Within stratum $k$, with within-stratum mid-ranks, $\hat p_k=(\bar R_{1k}-(n_{1k}+1)/2)/n_{0k}$.
Its variance is estimated from the placements (Brunner & Munzel 2000): $P_{1i}$ = number of controls
below case $i$ (ties count one half), $P_{0j}$ = number of cases below control $j$,

$$
\widehat{\operatorname{Var}}\,\hat p_k=\frac{s^2(P_1)}{n_{1k}n_{0k}^2}+\frac{s^2(P_0)}{n_{0k}n_{1k}^2},\qquad
T=\frac{\sum_kw_k\hat p_k-\tfrac12}{\sqrt{\sum_kw_k^2\,\widehat{\operatorname{Var}}\,\hat p_k}} ,
$$

with each $\widehat{\operatorname{Var}}\,\hat p_k$ floored at $(n_k+1)/(12n_{1k}n_{0k}n_k)$ (binds only under
complete separation). Strata in which either group has fewer than 2 samples carry no variance
estimate and are left out; if fewer than half of the samples remain, the rank test is not used.
With one stratum, $T$ equals the Brunner–Munzel statistic (tested against `scipy.stats.brunnermunzel`).

**p-values.** Two-sided permutation p-values with labels permuted within strata ($B$ as for the mean
tests), then BH over the tested branches. The test is exact under within-stratum exchangeability and,
because $T$ is studentised, asymptotically valid for $H_0:p=1/2$ when the groups differ in spread
(studentised permutation tests: Neubert & Brunner 2007; Pauly, Asendorf & Konietschke 2016) — the
same logic as the HC3-studentised mean test (section 4.1). Measured: rejection 0.055 at nominal 0.05
with a 4-fold SD difference and 15 vs 60 samples, where the unstudentised van Elteren score rejects
0.160 (and 0.011 with the imbalance reversed; `tests/property/test_verification.py`). The
permutation distribution of $T$ needs the within-group ranks of every permutation (a cumulative sum
over the sorted samples, about $B\cdot n\cdot m$ operations for $m$ branches); when that exceeds
$3\times10^9$ (thousands of samples) the branch p-values use the large-sample normal approximation of
$T$, which is accurate when every group in every stratum is large (`rank_test_p_method` in the
summary).

**Covariates.** Categorical covariates enter as strata (the design strata crossed with every
categorical covariate). A continuous covariate is cut into quantile groups *within each design
stratum* — tertiles for one continuous covariate, median splits each when there are several —
computed from the covariate alone, so permutations within the resulting cells keep the test exact
under exchangeability; the adjustment is approximate because variation within a group is not removed.
Samples with a missing covariate are left out of the rank test.

**Rank omnibus and the decision rule.** The rank omnibus statistic is
$\sum_e b_e\lvert Z^{vE}_e\rvert$ over the tested branches, where $Z^{vE}_e$ is the van Elteren
statistic $T^{vE}=\sum_k\frac{1}{n_k+1}\sum_{i\in k}z_i(R_{ik}-\bar R_k)$ standardised by its exact
permutation variance $\operatorname{Var}_0T^{vE}=\sum_k\frac{n_{1k}n_{0k}}{n_k(n_k-1)(n_k+1)^2}\sum_{i\in k}(R_{ik}-\bar R_k)^2$.
Its null hypothesis is exchangeability, for which this fixed standardisation is exact, so it is
unchanged from 2.0 (the decision rule validated in blinded round 3); its permutation p-value uses
the same permutations as the branch statistics. The overall decision uses both omnibus tests as
co-primary: $p_{\mathrm{overall}}=\min\{1,2\min(p_{\mathrm{mean}},p_{\mathrm{rank}})\}$ (Bonferroni),
which keeps the type I error of the decision at the nominal level whatever the dependence between
the two tests. Without a rank test (non-binary contrasts, or too few usable strata)
$p_{\mathrm{overall}}=p_{\mathrm{mean}}$. The flow stays the estimand; branches significant in one
test but not the other are listed separately in the report.

### 4.4b Possible technical signals

A branch or taxon is flagged "possible technical signal" when its mean relative abundance is below
0.01 %, its prevalence differs between cases and controls by at least 30 percentage points, and that
difference in presence is significant by Fisher's exact test after BH over all rare tested branches
(branches below the gap threshold count as $p=1$). Without the Fisher step, random splits of real
profiles flagged 86–111 branches per split; with it, 0 (84 samples) and 0.005 on average (44 samples)
over 200 random splits each. Traces
of a lineage that are present in one group's samples and absent from the other's are the typical
signature of processing batches and reagent contamination (blinded round 2: *Thermus aquaticus* in
98 % of controls and 43 % of cases at 0.001 %). The flag is descriptive (it uses the labels and is not
a test); flagged lineages stay in all tables and the report asks the user to check how the samples
were processed.

### 4.5 Several contrasts: partial conjunction

For edge $e$ and $D$ contrasts, the hypothesis "at least $u$ contrasts have a positive (negative)
flow" is tested with the Bonferroni partial-conjunction p-value of Benjamini & Heller (2008),
$p^{u/D}=\min\{1,(D-u+1)\,p_{(u)}\}$ over one-sided p-values, which is valid under arbitrary
dependence among contrasts — needed because contrasts from one study share control samples. The
directional p-value is $\min\{1,2\min(p^{u/D}_+,p^{u/D}_-)\}$ (Bonferroni over the two directions),
default $u=\lceil D/2\rceil$, followed by BH and BY over edges.

### 4.6 One significance level

A run has one significance level $\alpha$ (`alpha` in the design, default 0.05). It is the level of
every single test that leads to a statement — the overall decision, the module tests, the calibrated
coherence test and the gate that allows an atlas similarity to be reported (section 10) — and, unless
`fdr` is set separately, also the false discovery rate of the branch (BH) and taxon (TreeBH) lists.
The report, the CLI and the summary (`alpha`, `fdr`) all use these values. The blinded validation
rounds of 2.0 were scored against a stricter, pre-specified detection threshold
($p_{\mathrm{overall}}\le0.01$); their results are given at both levels in
`docs/v2/validation/BLIND_RESULTS.md`.

### 4.7 Effect sizes and what a design can detect

Every branch and module is reported with its estimate and a $(1-\alpha)$ Wald interval
$\hat\beta_e\pm t_{1-\alpha/2,\nu}\,\widehat{\mathrm{SE}}_e$ (HC3 standard error, $\nu$ = residual degrees
of freedom $\sum_k(n_k-\operatorname{rank}Q_k)-1$), whatever its significance; the report labels the
rows that did not pass the FDR threshold "estimate only". Intervals are approximate (HC3 with a
$t$ quantile) and, unlike the permutation tests, not exact in small samples.

The minimum detectable effect (MDE) of a branch at level $\alpha$ with power $1-\beta=0.8$ is
$\mathrm{MDE}_e=(z_{1-\alpha/2}+z_{0.8})\,\widehat{\mathrm{SE}}_e$ (normal approximation). The summary
gives the median, over genera with at least 0.1 % mean abundance in controls, of
$\mathrm{MDE}/\bar m_{\mathrm{control}}$ (the smallest detectable change relative to the control
abundance) for a lineage named in advance, and the factor
$(z_{1-\alpha/(2m)}+z_{0.8})/(z_{1-\alpha/2}+z_{0.8})$ by which a lineage must exceed it to be picked
out among the $m$ tested branches (Bonferroni bound for a single true effect). Because
$\widehat{\mathrm{SE}}\propto n^{-1/2}$ at a fixed case fraction, the MDE scales by $0.71$ and $0.5$ for twice
and four times the sample size, and a doubling of a typical genus is detectable at about
$(\mathrm{MDE}/\bar m)^2$ times the present sample size. These are planning guides from the data's
own variability, not guarantees.

## 5. Consensus decomposition of several flows

Consensus, distances and nosology use only contrasts measured in the same unit (binary and paired:
stratum-weighted case-minus-control difference in relative mass); continuous and ordinal contrasts
are excluded and listed.

**KR median.** With weights $w_d>0$, $\sum_d w_d=1$,
$V(g)=\sum_d w_d\lVert f^{(d)}-g\rVert_{\mathrm{KR}}$ and
$g^{\mathrm{LP}}=\arg\min_{g\in\mathcal F}V(g)$, a Fermat–Weber median under the KR norm. The minimum
value $V^*$ is unique but the minimiser need not be, so a lexicographic selection is used: stage 1
solves the linear program for $V^*$; stage 2 minimises $\lVert g\rVert_{\mathrm{KR}}$ subject to
$V(g)\le V^*(1+10^{-7})+10^{-9}$ (the slack absorbs solver tolerance; flows are rescaled to
$\max\lvert F\rvert=1$ for conditioning). Both are solved with HiGHS. The edgewise median is not used:
it violates conservation (counter-example in `tests/unit/test_consensus.py`).

**Sign-concordant core.** Per edge the feasible interval is $[0,\min_d f^{(d)}_e]$ if all flows are
positive, $[\max_d f^{(d)}_e,0]$ if all are negative, $\{0\}$ otherwise; $g^{\mathrm{core}}$ maximises
$\sum_e b_e s_e g_e$ over this box intersected with $\mathcal F$. Because $0\le s_eg_e\le\lvert f^{(d)}_e\rvert$,
$\lVert f^{(d)}\rVert=\lVert g^{\mathrm{core}}\rVert+\lVert f^{(d)}-g^{\mathrm{core}}\rVert$ exactly.

**Shared fractions.** $S^{\mathrm{LP}}=1-V(g^{\mathrm{LP}})/V(0)$ and
$S^{\mathrm{core}}=\lVert g^{\mathrm{core}}\rVert/\sum_dw_d\lVert f^{(d)}\rVert$. By additivity
$V(g^{\mathrm{core}})=V(0)(1-S^{\mathrm{core}})$, and $g^{\mathrm{core}}$ is feasible for the LP, so
$0\le S^{\mathrm{core}}\le S^{\mathrm{LP}}\le1$.

**Projection of one flow on a direction $g$.**
$\lambda^*=\arg\min_\lambda\lVert f-\lambda g\rVert_{\mathrm{KR}}$ is the weighted median of the ratios
$f_e/g_e$ with weights $b_e\lvert g_e\rvert$ (over $g_e\neq0$); the explained share is
$S=1-\lVert f-\lambda^*g\rVert/\lVert f\rVert\in[0,1]$ ($\lambda=0$ is admissible).

## 6. Phylogenetic architecture of a flow

* Clade content $K(v)=\sum_{e\in\mathrm{subtree}(v)}b_e\lvert f_e\rvert$, including $e(v)$.
* **Coherence** $h(f)=\sum_{e\ \mathrm{internal}}b_e\lvert f_e\rvert/\lVert f\rVert_{\mathrm{KR}}$. Internal
  edges carry net changes of whole clades, so $h$ is large when related tips move in the same direction
  and small when effects are scattered, because opposite-signed tip effects cancel on shared edges.
* **Phylogenetic Lorenz curve** $L(k/n)$: the largest share of $\lVert f\rVert_{\mathrm{KR}}$ covered by an
  antichain of clades holding at most $k$ tips, computed exactly by a tree knapsack with max-plus
  convolution. Concentration $C_\tau=L(\tau)$ (default $\tau=0.1$) and the Lorenz concentration index
  $G=2\int_0^1(L(t)-t)\,dt$ (Gini-type; unlike a Gini coefficient it can be negative, e.g. $-0.5$ when the
  flow sits on two stems that each hold half the tips). $C_\tau$ measures whether transport sits in **few tips**; a deep coherent shift
  spreads over clades with many tips and therefore has *low* $C_\tau$ but high $h$ (section 12).
* **Depth profile** $D(r)$: share of $\lVert f\rVert_{\mathrm{KR}}$ on edges whose tips share exactly the first
  $r$ GTDB ranks (root, domain, ..., species).
* Pseudo-tips (features resolved above species) put their effect on internal edges by construction and
  so raise $h$; the null models keep them in strata of their own (section 7).

## 7. Null models for architecture

* **N2, arrangement null.** Tip effects are permuted among tips within strata of similar baseline
  abundance and prevalence (marginal quantile bins of control-group mean abundance × prevalence,
  $\min(10,\lfloor\sqrt{n/20}\rfloor)$ bins per axis; cells are unequal because the two are correlated;
  ties broken at random rather than by tip order, which follows the phylogeny; pseudo-tips in separate
  strata), the flow is recomputed on the same tree and $h$, $C_\tau$ are recomputed ($B=999$). Permuting tip effects keeps $\sum_i\delta_i=0$, so null flows lie in $\mathcal F$.
  Baseline (control) abundance is used because a real clade effect raises the clade's pooled
  abundance and would otherwise bin its tips together and be conditioned away.
* **Design-calibrated coherence (primary test for H-3).** Sampling noise in $\hat\beta^{\mathrm{tip}}$ is
  itself phylogenetically clustered because related taxa co-vary, so N2 alone can call noise "coherent".
  The coherence ratio $\rho(\delta)=h(A\delta)/\mathbb E_{\mathrm{N2}}[h]$ of the observed effects is compared
  with $\rho$ of $B_1=199$ replicates in which $z$ is permuted within strata and the tip effects are
  re-estimated, each with its own N2 reference ($B_2=199$) whose abundance strata are rebuilt from the
  samples that the permuted labels call controls: $p=(1+\#\{\rho^*_b\ge\rho_{\mathrm{obs}}\})/(B_1+1)$. The
  whole statistic is then one fixed function of (labels, data), so under the global null — $z$
  exchangeable within strata, i.e. independent of the profiles *and of the covariates* — the observed
  ratio is exchangeable with the replicates and $p$ is exact. When covariates confound $z$, this
  conditional null is not covered (permuting raw $z$ breaks the $z$–covariate association). The ratio is
  scale-free, so the variance issue of section 4.1 does not arise. Under an alternative, a small $p$ is
  read as "more clade-coherent than the design's own noise"; it is not a level-$\alpha$ test of a
  sub-hypothesis about the signal alone. Simulations
  (`tests/unit/test_architecture.py`) give $p\le0.02$ for a planted clade shift, non-significant $p$ for
  the same total shift scattered over random tips, and approximately uniform $p$ under the null.
* **Branch-length shuffle** (sensitivity): lengths permuted among edges of positive length.

## 8. Debiased transport magnitude

$\lVert\hat\beta\rVert_{\mathrm{KR}}$ is biased upward: under $\beta=0$ with
$\hat\beta_e\sim N(0,s_e^2)$, $\mathbb E\lVert\hat\beta\rVert=\sqrt{2/\pi}\sum_eb_es_e$. Each stratum is split into
halves balanced within label (whole subjects for paired designs; the half that receives an odd sample
is random); with independent half-sample estimates $f^A,f^B$,

$$
\hat\kappa=\tfrac12\sum_eb_e\left[\operatorname{sgn}(f^A_e)f^B_e+\operatorname{sgn}(f^B_e)f^A_e\right],
\qquad
\mathbb E\hat\kappa=\tfrac12\sum_eb_e\lvert\beta_e\rvert\Big[\left(1-2\Phi(-\lvert\beta_e\rvert/s^A_e)\right)+\left(1-2\Phi(-\lvert\beta_e\rvert/s^B_e)\right)\Big]
$$

under the Gaussian approximation. Without it, whenever the half-sample estimates are independent and
unbiased, $\mathbb E\hat\kappa=0$ for $\beta=0$ and $\mathbb E\hat\kappa\le\lVert\beta\rVert$. The
reported value averages 10 random splits.

## 9. Nosology

$\Delta_{dd'}=\lVert f^{(d)}-f^{(d')}\rVert_{\mathrm{KR}}$ is a weighted $\ell_1$ distance between edge flows.
$\ell_1$ metrics are of negative type (Deza & Laurent 1997), so $\sqrt{\Delta}$ embeds isometrically in
Euclidean space (Schoenberg) and classical multidimensional scaling of the "squared distances"
$\Delta$ has a positive semidefinite Gram matrix. The run records the smallest eigenvalue as a
numerical check (e.g. $1.7\times10^{-17}$ for 8 diseases).

## 10. Atlas comparison

User and atlas tip effects are lifted to the reference tree pruned to the union of their tips (exact
by section 2). For a user contrast $u$ and atlas contrast $d$ the report gives
$\lVert f_u\rVert$, $\lVert f_d\rVert$, $\lVert f_u-f_d\rVert$ (same unit only), the shape distance
$\lVert f_u/\lVert f_u\rVert-f_d/\lVert f_d\rVert\rVert\in[0,2]$, $\lambda^*=\arg\min_{\lambda\ge0}\lVert f_u-\lambda f_d\rVert$
and the explained share $S$ (section 5 with $\lambda$ restricted to $\lambda\ge0$, so that a flow
opposite to the atlas has $S=0$; the unconstrained $\lambda$ is reported as `lambda_signed`) and the
KR-weighted sign agreement
$\sum_eb_e\lvert f_{u,e}\rvert\,\mathbb 1[f_{u,e}f_{d,e}>0]/\lVert f_u\rVert$.
Calibration: the user's predictor is permuted within strata (section 4.1), giving null flows whose $S$
values give $p=(1+\#\{S^*\ge S\})/(B+1)$, with BH across atlas contrasts. The calibrated share tests
the *alignment* of an existing difference; with no difference it can still reach $q\le0.05$ by chance
or through study-level structure (blinded datasets D03 and R04, both permuted), so a similarity is
reported as a finding only when the user's omnibus test is significant, and the CLI says so. Measured
on held-out real data (v2.1): with labels permuted within studies, the probability that any of the 10
atlas entries reached $q\le0.05$ was 0.045 (27 of 600 replicates, 95% CI 0.030–0.065), and 5.1 % of
the entry-level p-values were $\le0.05$ (`docs/v2/validation/ATLAS_NULL_CALIBRATION.md`). The atlas flow is held fixed
(a conditional test), and the guarantee is for the user's global null (no association within strata). If a user's samples are also atlas samples the comparison is circular; the atlas
stores its sample identifiers and the overlap is reported.

## 11. Data preparation

* **Placement.** Features are mapped to GTDB r226: MetaPhlAn 4 SGBs through MetaPhlAn's SGB-to-GTDB
  tables (r226 table first, older tables as fallbacks, with `_group` suffix normalisation); NCBI-named
  inputs through a genome-level crosswalk (majority vote over genomes carrying the NCBI taxid, then
  NCBI species name, then genus); GTDB lineages directly. A feature resolved to species maps to its
  species representative genome; a feature resolved above species maps to a pseudo-tip of length 0
  under the MRCA of its deepest resolved taxon.
* **Renormalisation.** Each sample is renormalised to its placed mass; samples with placed fraction
  below 0.5 are excluded. The report gives the median and 10th percentile of the placed fraction.
* **Metalog selection** (`io/metalog.py`): fecal samples; adults; the earliest time point per subject;
  studies with at least 10 cases and 10 controls ("CTR") for the disease; samples sharing sequencing
  runs with an earlier-kept sample removed.
* **Confounders** (`confounders/`): ATC-coded drug groups (1 = listed, 0 = medication recorded and not
  listed, missing = not recorded); $\log_{10}$ read depth; $\log_{10}$ predicted microbial load. The
  predicted load is a function of the same relative profile, so load adjustment is a sensitivity
  analysis, not a correction for measured load.

## 12. Changes relative to PRD 2.0-final (to be carried into the PRD and the pre-registration)

| # | Change | Reason |
|---|---|---|
| 1 | H-3 tests **coherence** $h$ with the design-calibrated null (section 7); $C_\tau$ and Gini are reported with both tails as descriptive statistics | On the exploratory full-data run $C_\tau$ was *less* concentrated than random (N2 $p\approx1$) because deep coherent shifts spread over many tips; $C_\tau$ measures few-tip concentration, not coherence. This change was made after seeing exploratory results and must be disclosed; the confirmatory test must use data not used in that exploration |
| 2 | Consensus selection is the lexicographic LP (minimal $\lVert g\rVert$ among KR medians) | the KR median need not be unique |
| 3 | TreeBH runs over the GTDB rank hierarchy with taxon intersection statistics $K_\tau$; flat BY reported alongside | dependence between nested clades |
| 4 | GPD tail: PWM fit, $\xi\ge0$, KS acceptance, estimate replaces the Monte-Carlo value | speed (vectorised over all edges) and conservativeness |
| 5 | Covariates with missing values are dropped per stratum, not samples | keeps samples of studies with partial metadata; adjustment listed per stratum |
| 6 | Profiles renormalised to placed mass | analysis tree contains only placed taxa |
| 7 | PD added as a primary disease, CDI as a low-load / antibiotic positive control (D-A) | approved 2026-11-29 |
| 8 | N2 strata from control-group abundance, adaptive bin count | a real clade effect would otherwise be conditioned away |
| 9 | Consensus and nosology restricted to same-unit (binary/paired) contrasts | slopes and differences are not commensurable |
| 10 | Edge and module tests use the studentised (HC3) Freedman–Lane statistic; reported SEs are HC3 | independent review: the coefficient statistic was anti-conservative with covariates and invalid for the mean null under unequal dispersion |
| 11 | Taxon (TreeBH node) and global mean-shift tests use Simes combinations of edge p-values; the KR-norm omnibus is kept and labelled as the distributional ("any difference") test | sums of studentised statistics were shown to be miscalibrated under unequal dispersion |
| 12 | Missing covariates: "mixed" rule (drop a covariate only when > 50% missing in a stratum, else complete cases) | one missing value removed a confounder from a whole stratum (review: rejection 0.33 at nominal 0.05) |
| 13 | GPD tail only for $B\ge1000$ ($N_{\mathrm{exc}}\ge100$) | makes the exponential fallback provably conservative; heavy-tail limitation documented |
| 14 | Calibrated coherence permutes $z$ and rebuilds N2 strata per replicate; N2 ties broken at random; pseudo-tips stratified separately | exactness under the global null; tie order followed the phylogeny |
| 15 | Atlas projection restricted to $\lambda\ge0$ | an opposite flow had $S=1$ |
| 16 | Cross-fitting splits whole subjects in paired designs and randomises the odd sample | paired cross-fitting failed; single-case strata always went to one half |
| 17 | Study eligibility ≥ 5 cases and ≥ 5 controls; discovery/validation split for diseases with ≥ 4 studies (continent-stratified, constrained re-randomisation for balance of sample sizes) | approved relaxation (2026-11-30); validity of within-study permutation tests does not depend on the number of studies |
| 18 | Independent prevalence filter for testing (≥ 5% of samples); pseudo-tip lineages taken from the reference | blinded validation: rare near-empty taxa dominated TreeBH; inputs with older GTDB names produced duplicate phyla (e.g. Firmicutes_A and Bacillota_A) |
| 19 | Untested hypotheses leave their TreeBH families; a taxon with no tested branch is untested | the filter of row 18 had left all-untested taxa in their families with $p=1$, lowering every family's level |
| 20 | Van Elteren stratified rank test beside every branch and module test (§4.4a) | blinded round 2: consistent shifts of oral genera in typical samples were invisible to mean tests |
| 21 | "Possible technical signal" flag (§4.4b); atlas similarity reported as a finding only with an omnibus signal (§10) | blinded round 2: a trace contaminant reached TreeBH; permuted datasets matched atlas diseases |
| 22 | Rank omnibus and the co-primary decision rule; categorical covariates as rank strata; Fisher/BH step in the technical flag; atlas study counts | user decision after round 2 (co-primary omnibus, categorical strata); calibration of the flag on random splits |
| 23 | (2.1) Branch and module rank tests studentised (stratified Brunner–Munzel statistic, permutation p-values; normal approximation for very large data); relative effect reported; rank omnibus unchanged | the van Elteren score tests exchangeability, not $p=1/2$: rejection 0.160 at nominal 0.05 under unequal spread (15 vs 60 samples) |
| 24 | (2.1) Continuous covariates enter the rank test as within-stratum quantile groups (tertiles; median splits for several) instead of switching the rank test off | most real designs adjust for age or BMI, which removed the rank test and hence the round-2 fix |
| 25 | (2.1) One significance level `alpha` for every decision; `fdr` defaults to it (section 4.6) | the report used 0.05 while the blinded detection rule used 0.01 |
| 26 | (2.1) Wald intervals and minimum detectable effects for every branch and module (section 4.7) | small laboratory studies: "no difference shown" needs an effect size and a detection limit |
| 27 | (2.1) Atlas built from all Metalog studies (`atlas_all_v2.1`, exploratory label); the discovery-half atlas is kept for the confirmatory record | the confirmatory analysis is complete; the full atlas has more studies per disease |
| 28 | (2.2.0) Assignment bounds, direct oral contrast and optional half-scale study prediction | [Methods and validation](validation/TRANSFER_2_2.md). No change to the default estimator, testing families, nulls or decisions. |

## 13. Independent review (2026-11-30)

An independent statistical review of the code and of this document (no shared authorship) found
two critical, four major and five minor issues; all were fixed (rows 10–16 above) and are guarded
by tests. Verified correct by the review: the flow estimator and its conservation, the
Freedman–Lane/coefficient algebra, BH/BY, the Bonferroni partial conjunction and its directional
form, the TreeBH level recursion, the consensus LP, the sign-concordant core and its additivity, the
weighted-median projection, the Lorenz dynamic programme against brute force, negative type of the
KR distance, the union-tree invariance, the cross-fitting expectation, and determinism of seeds.
A second review of the fixes confirmed the studentised expansion against an independent pooled OLS
refit with explicit HC3 (differences $\le4\times10^{-15}$), the leverages, the re-projection, the GPD
conservativeness argument (the crossing point is $e^{-2}\approx0.135>0.1$), and the missing-covariate
fix (0.025 at nominal 0.05, previously 0.333); it found the KR omnibus still too liberal with covariates,
fixed by the Huh–Jhun rotation above.

Known limitation that remains: validity of the edge tests for the *mean* null under unequal dispersion
is asymptotic and converges slowly for zero-rich, skewed taxa. With Dirichlet data whose case group
has 40-fold the variance of the controls, the per-edge rejection rate at nominal 0.05 is 0.15 for 15
vs 60 samples and 0.10 for 40 vs 40, and the Simes global mean-shift test inherits it (0.38 and 0.17).
With moderate dispersion differences (variance ratio 4) the tests are calibrated (0.057). The report
computes a dispersion ratio (KR distance to the group mean, cases versus controls, per study) and
warns whenever it is above 2 or below 1/2.

## References

Anderson MJ, Legendre P (1999) J Stat Comput Simul 62:271. · Brunner E, Munzel U (2000) Biom J 42:17. · Neubert K, Brunner E (2007) Comput Stat Data Anal 51:5192. · Pauly M, Asendorf T, Konietschke F (2016) Biom J 58:1319. · Bourgon R, Gentleman R, Huber W (2010) PNAS 107:9546. · van Elteren PH (1960) Bull Int Stat Inst 37:351. · Huh MH, Jhun M (2001) J Am Stat Assoc 96:1092. · Chung E, Romano JP (2013) Ann Stat 41:484. · Janssen A (1997) Stat Probab Lett 36:9. · Long JS, Ervin LH (2000) Am Stat 54:217. · MacKinnon JG, White H (1985) J Econom 29:305. · Morgan KL, Rubin DB (2012) Ann Stat 40:1263. · Romano JP (1990) J Am Stat Assoc 85:686. · Simes RJ (1986) Biometrika 73:751. · Benjamini Y, Heller R (2008) Biometrics
64:1215. · Benjamini Y, Yekutieli D (2001) Ann Stat 29:1165. · Bogomolov M, Peterson CB, Benjamini Y,
Sabatti C (2021) Biometrika 108:575. · Deza MM, Laurent M (1997) Geometry of Cuts and Metrics.
Springer. · Evans SN, Matsen FA (2012) J R Stat Soc B 74:569. · Freedman D, Lane D (1983) J Bus Econ Stat
1:292. · Hosking JRM, Wallis JR (1987) Technometrics 29:339. · Knijnenburg TA et al. (2009) Bioinformatics
25:i161. · Phipson B, Smyth GK (2010) Stat Appl Genet Mol Biol 9:39. · Winkler AM et al. (2014)
NeuroImage 92:381.

(Citation details to be verified with the citation checker before submission.)
