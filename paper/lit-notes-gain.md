# Literature notes: NMDA-based gating, gain, and multiplication

**Scope.** These notes cover the four papers that establish the prior art for
NMDA-receptor-dependent multiplicative integration. All four were read in full
from the PDFs stored in the local Zotero library; the quotations below are from
those PDFs, with only obvious OCR spacing/punctuation corrected. The notes
separate what each paper actually claims from what the present manuscript adds,
so that the manuscript can cite the mechanism as prior art rather than present
it as new.

**Verification.** Bibliographic records were checked against Crossref and
PubMed/Europe PMC on 11 December 2026. DOIs and PMIDs are given in each section
and in `refs-gain.bib`. Mel (1992) has no PubMed record because *Neural
Computation* is not indexed there; its DOI and page range were verified via
Crossref and the published PDF.

## Summary table

| Study | Prior-art claim | Evidence | Key quantitative signature |
|---|---|---|---|
| Kepecs & Raghavachari 2007 | An NMDA-rich pathway gates an AMPA-rich pathway through up/down states and, once the cell is up, multiplicatively increases the gain of the AMPA pathway. | Biophysical two/three-compartment model; no experiment. | Multiplicative fit 99.2% of variance vs 70% for a two-parameter additive fit (firing rates); SVD 99.8%; medium-spiny model 92% vs 65%. |
| Mel 1993 | NMDA-rich dendritic clusters implement an approximate spatial correlation / sum-of-products operation, so clustered synapses are more effective than diffuse ones. | Compartmental model of a cat L5 pyramidal cell (NEURON); no experiment. | Nonmonotonic response vs cluster size (peak at 5--9); somatic current injection +40% (basal) / +18% (apical), up to +70% with dendritic spikes; ~3x response for matched vs nonmatched stereo pairs. |
| Mel 1992 | NMDA-rich dendrites can solve a nonlinear pattern-discrimination task by spatially clustering the synapses activated by each pattern. | Compartmental model of a cat L5 pyramidal cell; no experiment. | 87% of trained images evoked at least one spike vs 1/100 control images; 14% misclassification (13% false negatives, 1% false positives). |
| Poleg-Polsky & Diamond 2016 | Voltage-dependent NMDAR conductance plus directionally tuned inhibition multiplicatively scales visual signals in retinal direction-selective ganglion cells. | Mouse retina; patch recordings, pharmacology, and a NEURON model. | NMDAR block reduces preferred- and null-direction PSPs by a similar fraction; PD-vs-ND slope 62.5 ± 14.2° vs 59.4 ± 10.7° predicted for multiplication (p = 0.4); additive slope 45° after Mg²⁺ removal or excitatory GABA. |

---

## 1. Kepecs & Raghavachari (2007)

**Full citation.** Kepecs, A., & Raghavachari, S. (2007). Gating information by
two-state membrane potential fluctuations. *Journal of Neurophysiology*, 97(4),
3015--3023. DOI: 10.1152/jn.01242.2006. PMID: 17314238.

**Summary.** The paper is a biophysical modeling study of how NMDA-receptor
input can produce two-state (down/up) membrane-potential fluctuations and what
those fluctuations compute. A neuron receives two input pathways with different
AMPA/NMDA content. Stochastic NMDA-rich input pushes the membrane from a
hyperpolarized down-state into a depolarized but subthreshold up-state; AMPA-rich
input can trigger spikes only while the cell is up. The NMDA-rich pathway
therefore acts as a "soft" AND gate and, once the cell is up, as a gain control:
increasing its rate or conductance approximately multiplicatively scales the
AMPA input--output curve. The authors fit explicit multiplicative and additive
models to the simulated firing rates and found that the multiplicative model
accounted for essentially all of the variance, whereas additive models accounted
for much less. This is the clearest explicit statement that NMDA gating can
implement multiplication/gain modulation, but it is a model, and the
multiplication is conditional on the up-state: the authors subtract a ~6 Hz
threshold from the NMDA rate before fitting.

**Key passages.**

> "the NMDA-rich pathway can gate input from an AMPA pathway in an all-or-none
> fashion by switching between different membrane potential states.
> Furthermore, once in the up-state, the NMDA-rich pathway multiplicatively
> increases the gain of a neuron responding to AMPA-rich input." (Abstract)

> "Changing either the rate (Fig. 2B) or maximal conductance (not shown) of the
> NMDA-rich pathway beyond the up-state threshold results in an approximately
> multiplicative modulation of the input--output relationship for the AMPA
> pathway." (Results, "Input gating and multiplication by two-state
> fluctuations")

> "The multiplicative model required only a single parameter, 0.44, and
> accounted for 99.2% of the variance ... The additive model with two
> parameters ... accounted for only 70% of the variance." (Methods)

> "Our model thus provides a biophysically plausible implementation of a 'soft'
> AND gate, a logic operation that is fundamental for computation." (Results,
> "Input gating and multiplication by two-state fluctuations")

> "The gating/gain pathway creates a multiplicative increase in the output of a
> neuron without changing its selectivity resulting from the signal pathway."
> (Discussion, "Possible relevance to neocortex and gain modulation")

> "The key feature of the model—pathway-specific differences in NMDAR
> content—was previously observed in several brain regions." (Discussion,
> "Receptor composition and computational function of neuronal pathways")

**Relation to our manuscript.** This is the closest conceptual precedent for
our arithmetic: an NMDA-rich pathway gates an AMPA-rich pathway, and the result
is a product-like gain. It also anticipates our emphasis on pathway asymmetry.
The mechanistic difference matters, however. Kepecs and Raghavachari obtain
multiplication through conditional bistability: the NMDA input must cross an
up-state threshold, and the fit requires subtracting that threshold (6 Hz) from
the NMDA rate. Their neuron is a multi-compartment biophysical model with an
active dendrite and transient potassium currents. Our model has no up/down
states, no active dendrite, and no threshold subtraction: it is a single-
compartment LIF population in which the graded Mg²⁺ block $B(V)$ is averaged
over the Fokker--Planck distribution, and the product emerges continuously in
the subthreshold window. Their quantitative test is a fit of firing rate to
$\alpha\,r_{\mathrm{AMPA}}r_{\mathrm{NMDA}}$; ours adds a rank-1 test and an
antidiagonal coefficient-of-variation test and applies the model to identified
MEC conjunctive cell types.

**Where to cite.**
- **Introduction, paragraph 3 or 4:** after the statement that multiplication
  requires one input to change the gain of the other, cite Kepecs &
  Raghavachari as the explicit prior proposal that an NMDA-rich pathway does
  exactly this. This is the single most important citation for honest
  positioning.
- **Introduction, paragraph 5:** use it to soften "Here we propose that the
  voltage-dependent Mg²⁺ block ... provides this operation" to "Here we test
  whether this known operation ... accounts for ...".
- **Results, "A known mechanism, tested against conjunctive-cell tuning":**
  this subsection (present in the working tree) already cites Kepecs &
  Raghavachari in its prior-art paragraph. Keep that citation; it is the
  correct place because the paragraph explicitly separates prior art from the
  new quantitative test. The 99.2% vs 70% fit remains the methodological
  precedent for our $R^2$ comparison; our rank-1 and CV tests are extensions of
  the same logic.
- **Discussion, paragraph 1 and paragraph 7:** paragraph 1 to acknowledge prior
  art; paragraph 7 to distinguish our graded subthreshold gate from their
  bistable up-state mechanism.

---

## 2. Mel (1993)

**Full citation.** Mel, B. W. (1993). Synaptic integration in an excitable
dendritic tree. *Journal of Neurophysiology*, 70(3), 1086--1101. DOI:
10.1152/jn.1993.70.3.1086. PMID: 8229160.

**Summary.** This is a compartmental modeling study of an anatomically
reconstructed cat layer 5 pyramidal cell (NEURON; 163 dendritic sections,
roughly 500 isopotential compartments; 100 synapses stimulated asynchronously at
100 Hz). With passive dendrites and only AMPA synapses, increasing the spatial
clustering of the active synapses *decreases* the somatic response, because
local depolarization reduces the driving force. With a high NMDA:AMPA ratio, the
opposite happens at first: clustering boosts local depolarization, relieves the
Mg²⁺ block, and increases the NMDA current, so the response becomes a
nonmonotonic function of cluster size. The paper extends this to dendrites
containing fast sodium and slow calcium spiking mechanisms and argues that a
cluster-sensitive dendritic tree implements an approximate "spatial correlation,
or sum of products" operation. The most concrete functional demonstration is
binocular disparity tuning: with exactly 100 synapses activated in both
conditions, matched (zero-disparity) stereo pairs produce about three times more
spikes than nonmatched pairs. This is a model, not an experiment, and the
"multiplication" is a sum-of-products over dendritic clusters rather than a
rank-1 product of two global input rates.

**Key passages.**

> "Here it is demonstrated that the dendritic tree of a cluster-sensitive neuron
> implements an approximative spatial correlation, or sum of products operation,
> such as that which could underlie nonlinear disparity tuning in binocular
> visual neurons." (Summary and Conclusions, point 4)

> "when synapses are clustered in groups of 10 ... average NMDA conductance ...
> and current ... are correspondingly increased. In this case, two action
> potentials are generated at the cell body." (Results, "NMDA synapses";
> Fig. 6B)

> "The maximum increase in average somatic current injection relative to an
> unclustered stimulus condition was 40% for basal dendrites and 18% for apical
> dendrites." (Discussion, "Dendritic cluster sensitivity")

> "Average cell responses ... were ~3 times greater for stimulus pairs at 0
> disparity than for other image pairs." (Discussion, Fig. 13)

> "In general, sufficient criteria for cluster sensitivity were 1) a high
> proportion of synaptic current due to NMDA channels or 2) a spiking
> conductance complex over most of the dendritic tree." (Results, "Dendritic
> spiking mechanisms")

> "It was previously demonstrated that when excitatory synaptic input to a
> pyramidal cell is dominated by voltage-dependent N-methyl-D-aspartate
> (NMDA)-type channels, the cell responds more strongly when synaptic drive is
> concentrated within several dendritic regions than when it is delivered
> diffusely across the dendritic arbor." (Summary and Conclusions, point 2)

**Relation to our manuscript.** This is the foundational demonstration that
NMDA receptor voltage dependence can implement a multiplicative-like operation
in a modeled neuron, and it is the origin of the "sum of products" /
cluster-sensitivity idea that our Introduction currently attributes mainly to
later dendritic work. It is prior art for the principle. But the operation is
spatial coincidence detection within dendritic neighborhoods: the effective
input is the number of co-active synapses in a cluster, and the effect can also
be produced by dendritic sodium/calcium spikes, even without NMDA. Our mechanism
uses global presynaptic rates, a single somatic compartment, and a graded
$B(V)$; it requires neither clustered synapses nor regenerative dendritic
events. Mel's
"sum of products" is a sigma-pi architecture with multiple multiplicative
clusters; ours is a single rank-1 product of two identified pathways. His
quantitative signatures are cluster-size tuning, a 40%/18% current increase, and
a ~3x disparity ratio; ours are $R^2$, rank-1 structure, antidiagonal CV, and
comparison with MEC tuning metrics. The papers are therefore complementary
mechanisms in different regimes, not the same claim.

**Where to cite.**
- **Introduction, paragraph 4:** in the list of dendritic mechanisms, alongside
  Poirazi et al. (2003), Polsky et al. (2004), and London & Häusser (2005).
  Mel (1993) is the primary source for NMDA-based cluster sensitivity and the
  sum-of-products interpretation.
- **Discussion, paragraph 1:** as part of the prior-art sentence ("NMDA-based
  multiplication has been proposed in models of cortical dendrites ...").
- **Discussion, paragraph 5:** in the paragraph that contrasts dendritic,
  branch-local mechanisms with our graded somatic gate. Explain that Mel's
  multiplication is cluster-based and often spike-dependent, whereas ours is
  continuous and subthreshold.
- **Results, "A known mechanism, tested against conjunctive-cell tuning":**
  the working-tree paragraph already cites Mel (1993) and Mel (1992) together;
  keep that citation. Do not add a separate Results citation for cluster size;
  the point there is the historical priority of the mechanism, not a
  quantitative comparison with our model.

---

## 3. Mel (1992)

**Full citation.** Mel, B. W. (1992). NMDA-based pattern discrimination in a
modeled cortical neuron. *Neural Computation*, 4(4), 502--517. DOI:
10.1162/neco.1992.4.4.502. PMID: none (the journal is not indexed in
PubMed/Europe PMC; the record was verified via Crossref and the published PDF).
The Zotero item is dated "n.d."; the correct year is 1992.

**Summary.** This is the companion paper to Mel (1993) and the conceptual origin
of the "NMDA-based pattern discrimination" idea. It uses the same compartmental
model of a cat layer 5 pyramidal cell, but asks whether an NMDA-rich dendritic
tree can learn or store pattern preferences by spatial ordering of afferents.
The input is a set of 16,384 orientation-selective afferents; each gray-level
image activates exactly 80 of them. For each of 50 training images, the active
afferents are mapped onto dendritic locations that have been precomputed to be
clustered enough to fire the cell; the remaining afferents are mapped randomly,
so every image activates the same number of synapses with the same strength.
Under these deliberately perceptron-unfriendly conditions, 87% of trained
images evoke at least one spike, whereas only 1 in 100 control images does; the
misclassification rate is 14% (13% false negatives, 1% false positives). The
paper proposes that manipulation of synaptic spatial ordering is a biological
strategy for pattern information storage. It is a model, not an experiment, and
the measured quantity is pattern-discrimination performance, not a
multiplicative fit.

**Key passages.**

> "First, it was found that when a large proportion of the excitatory synaptic
> input to dendritic spines is carried by NMDA channels, the pyramidal cell
> responds preferentially to spatially clustered, rather than random,
> distributions of activated synapses. Second, based on this mechanism, the
> NMDA-rich neuron is shown to be capable of solving a nonlinear pattern
> discrimination task." (Abstract)

> "The sigma-pi unit computes its response as a sum of contributions from a set
> of multiplicative clusters of inputs, and is in this sense a neural
> instantiation of a polynomial function." (Introduction)

> "Only 1 in 100 control images presented to the cell in two complete runs
> generated a single spike. In contrast, 87% of the trained images generated at
> least one spike, with an average spike count of 1.25." (Results)

> "the probability of misclassification was 14% (13% false negatives, 1% false
> positives)." (Results)

> "We propose that manipulation of the spatial ordering of afferent synaptic
> connections onto the dendritic arbor is a possible biological strategy for
> pattern information storage during learning." (Abstract)

**Relation to our manuscript.** This paper is the ancestor of the claim that
NMDA receptors can implement a nonlinear, multiplicative-like computation in a
single neuron. It is not, however, a demonstration of continuous multiplication
of two identified input rates. Its mechanism is spatial clustering plus a
dendritic nonlinearity, and its readout is a binary pattern-discrimination
decision. It says nothing about conjunctive tuning in MEC or about a graded
subthreshold gate. Our manuscript should cite it to acknowledge that
"NMDA-based pattern discrimination" is an old idea, and then distinguish our
question: whether a *continuous* NMDA gate accounts for the joint tuning of
identified MEC inputs. This is also a useful citation for the sentence in the
Introduction that the product structure is what distinguishes a conjunctive cell
from a merely modulated one: Mel's work shows that NMDA nonlinearities can
support pattern selectivity, but not that they produce a rank-1 product of two
sensory variables.

**Where to cite.**
- **Introduction, paragraph 3 or 4:** as the origin of the NMDA pattern-
  discrimination hypothesis, next to Mel (1993).
- **Results, "A known mechanism, tested against conjunctive-cell tuning":**
  already cited in the working-tree prior-art paragraph; keep.
- **Discussion, paragraph 1:** prior-art sentence.
- **Discussion, paragraph 5:** distinguish pattern discrimination via clustered
  synapses from continuous multiplicative integration.
- **Discussion, paragraph 15 (optional):** if the manuscript discusses
  single-neuron arithmetic and memory, Mel (1992) is the appropriate historical
  reference.

---

## 4. Poleg-Polsky & Diamond (2016)

**Full citation.** Poleg-Polsky, A., & Diamond, J. S. (2016). NMDA receptors
multiplicatively scale visual signals and enhance directional motion
discrimination in retinal ganglion cells. *Neuron*, 89(6), 1277--1290. DOI:
10.1016/j.neuron.2016.02.013. PMID: 26948896. PMCID: PMC4795984.

**Summary.** This is the strongest experimental demonstration that NMDARs
implement a multiplicative operation in a real circuit. The authors record from
directionally selective ganglion cells (DSGCs) in the mouse retina, using
cell-attached spikes and whole-cell PSPs, and combine the recordings with a
morphologically realistic NEURON model. The NMDAR conductance in DSGC dendrites
is voltage dependent; as the membrane depolarizes, the increase in NMDAR
conductance offsets the decrease in driving force, so the total excitatory
current remains approximately proportional to the synaptic input over a wide
voltage range. Directionally tuned GABAergic inhibition divides the response;
the net effect is that NMDARs scale the preferred-direction (PD) and
null-direction (ND) PSPs by the same proportion, preserving the PD:ND ratio and
therefore the direction-selectivity index (DSI). Blocking NMDARs with AP5 or
intracellular MK801 reduces both PD and ND PSPs by a similar fraction. Removing
extracellular Mg²⁺ (making the NMDAR conductance voltage independent) or making
GABA excitatory (high intracellular Cl⁻) converts the scaling from
multiplicative to additive and reduces DSI. The paper is an experiment plus
model, not merely a model, and it explicitly separates multiplicative from
additive scaling with a quantitative slope test.

**Key passages.**

> "directionally selective ganglion cells (DSGCs) in the mouse retina
> multiplicatively scale visual signals via a mechanism that requires both
> nonlinear NMDA receptor (NMDAR) conductances in DSGC dendrites and
> directionally tuned inhibition provided by the upstream retinal circuitry."
> (Summary)

> "On average, NMDAR blockade reduced PD and ND PSPs by a similar fraction,
> indicating that NMDAR scaling was proportional to the underlying
> (non-NMDAR-mediated) PSP, i.e., multiplicative." (Results, "NMDARs
> Multiplicatively Scale the Synaptic Drive to DSGCs")

> "The distinction between additive and multiplicative scaling is especially
> relevant for DS signaling because only multiplicative scaling preserves the
> PD:ND ratio and, therefore, consistent DS." (Results, same section)

> "when the simulated NMDAR conductance was rendered voltage independent,
> synaptic scaling became additive." (Results, "Voltage-Dependent NMDAR
> Conductance Is Required for Multiplicative Scaling")

> "slopes measured from the entire dataset were not significantly different from
> those predicting multiplicative scaling (measured results were as follows:
> 62.5 ± 14.2°; expected results were as follows: 59.4 ± 10.7°, p = 0.4; paired
> t test, n = 19)." (Results, same section)

> "The multiplication mechanism that we describe in DSGCs requires directionally
> tuned inhibition: when directional input was rendered excitatory, NMDAR
> scaling became additive (Figure 4)." (Discussion, "Comparison with Other
> Multiplication Mechanisms")

> "Theoretical analysis shows that a steep, almost exponential, relationship
> between PSP amplitude and firing rate enables many neurons to transform an
> additive change in PSP amplitudes into a multiplicative change in the number
> of APs." (Discussion, same section)

**Relation to our manuscript.** This paper is the experimental proof of
principle that NMDARs can multiplicatively scale synaptic signals in the intact
retina, and it supplies the cleanest additive-versus-multiplicative
experimental design: compare the observed PD-vs-ND scaling slope with the
multiplicative prediction (a line through the origin) and the additive
prediction (45°). Our manuscript uses the same logical contrast but a different
arithmetic target. In Poleg-Polsky & Diamond, the multiplication is a
proportional scaling of *one* synaptic signal by a gain factor shaped by
directionally tuned inhibition; it is not a product of two independent sensory
inputs. In our model, the two factors are the two input rates, the gain is set
by the voltage-dependent NMDAR conductance, and the required asymmetry is
receptor composition rather than tuned inhibition. Their additive controls
(0 Mg²⁺ and excitatory GABA) are conceptually analogous to our symmetric-
composition control: both remove the condition that makes the interaction
multiplicative and collapse the response to addition. Their caveat that a steep
PSP-to-spike relationship can turn additive PSP changes into multiplicative
spike changes is important for us: it is exactly why our Fokker--Planck model
computes the subthreshold current multiplicatively and treats the f--I curve as
a separate, monotone readout, and why the model's residual is attributed to
f--I curvature rather than to the synaptic mechanism.

**Where to cite.**
- **Introduction, paragraph 4 or 5:** as the experimental precedent for
  NMDAR-dependent multiplicative scaling. It is the best citation for "this is
  not merely a model prediction; NMDARs can do this in a real neuron."
- **Results, "A known mechanism, tested against conjunctive-cell tuning":**
  already cited in the working-tree prior-art paragraph; keep. The slope/ratio
  logic is the experimental benchmark for the multiplicative-versus-additive
  distinction. If space permits, note that their test is on PSPs whereas ours
  is on firing-rate maps.
- **Discussion, paragraph 1:** prior-art sentence.
- **Discussion, paragraph 7:** distinguish their tuned-inhibition mechanism
  from our receptor-composition asymmetry, and their single-signal gain from
  our two-input product.
- **Discussion, paragraph 13 (limitations):** their PSP-to-spike caveat is a
  useful justification for our explicit subthreshold/current-based
  formulation.

---

## Additional highly relevant references

These are not required for the core argument, but each directly supports a
claim the manuscript already makes. They are included in `refs-gain.bib`.

1. **Otmakhova, N. A., Otmakhov, N., & Lisman, J. E. (2002).** Pathway-specific
   properties of AMPA- and NMDA-mediated transmission in CA1 hippocampal
   pyramidal cells. *Journal of Neuroscience*, 22(4), 1199--1207. DOI:
   10.1523/JNEUROSCI.22-04-01199.2002. PMID: 11850447.
   *Why:* direct evidence that two afferent pathways onto the same neuron
   (perforant path vs. Schaffer collaterals) have different AMPA/NMDA ratios.
   This is the physiological basis for the asymmetry requirement in our
   Discussion (paragraph 9) and for the claim that a product requires
   pathway-specific receptor composition. Kepecs & Raghavachari cite it for the
   same reason.

2. **Peña, J. L., & Konishi, M. (2001).** Auditory spatial receptive fields
   created by multiplication. *Science*, 292(5515), 249--252. DOI:
   10.1126/science.1059201. PMID: 11303092.
   *Why:* the classic experimental demonstration that a single neuron can
   multiply two inputs (auditory azimuth and elevation in the barn owl). It is
   not NMDA-based, but it is the benchmark for the claim that multiplicative
   integration is a real neural operation rather than a modeling convenience.
   Cite in the Introduction (paragraph 3 or 4) or Discussion (paragraph 1 or
   15) when framing multiplication as a single-neuron arithmetic operation.

**Not added:** Mel & Koch (1990), *Sigma-pi learning: on radial basis functions
and cortical associative learning*, is the abstract origin of the sigma-pi
idea, but it is a proceedings chapter without a DOI/PMID and is already
represented by Mel (1992, 1993). Adding it would pad the bibliography without
adding a verifiable claim. Similarly, Myme et al. (2003) and Mooney & Konishi
(1991) support the range and pathway specificity of AMPA/NMDA ratios but are not
necessary once Otmakhova et al. (2002) is cited.

---

## Verification and scope caveats

- **Mel (1992) is a journal article, not a chapter or unpublished work.**
  *Neural Computation* 4(4):502--517, July 1992. The Zotero record says "n.d."
  and omits the journal/volume/pages; the Crossref record and the PDF title page
  confirm the full citation. There is no PMID because *Neural Computation* is
  not indexed in PubMed/Europe PMC. Do not cite it as a book chapter.
- **Mel (1993) page range.** Crossref and PubMed both give 70(3):1086--1101.
  The body pages visible in the PDF are 1086--1099, with references continuing
  to 1101; use the indexed range 1086--1101.
- **Kepecs (2007) publication date.** Published online 27 February 2007; the
  issue is April 2007, 97(4):3015--3023. The DOI and PMID resolve to the same
  record.
- **Poleg-Polsky & Diamond (2016)** is published in *Neuron* 89(6):1277--1290,
  16 March 2016; PMID 26948896, PMCID PMC4795984.
- **None of these four papers contains MEC conjunctive-cell data.** They are
  mechanistic/computational precedents (Mel 1992, 1993; Kepecs 2007) or an
  experimental demonstration in retina (Poleg-Polsky & Diamond 2016). The
  empirical benchmarks for HD×CB, CB×CD, and HD×grid in MEC are Long et al.
  (2025, *Nature Communications* 16:356, DOI 10.1038/s41467-024-54699-9, PMID
  39753542) and Sargolini et al. (2006, *Science* 312:758--762, DOI
  10.1126/science.1125572, PMID 16675704), with Hardcastle et al. (2017,
  *Neuron* 94:375--387, DOI 10.1016/j.neuron.2017.03.025, PMID 28392071) for
  the multiplicative scaling of HD tuning across positional firing rate. Cite
  those empirical papers for the definitions and values; cite the four papers
  here only for the mechanism and prior art.
- **Current Results and the experimental comparison.** The working tree (the
  uncommitted changes to `paper/results.tex` and `paper/methods.tex`) contains
  the comparison subsection "A known mechanism, tested against conjunctive-cell
  tuning" and a tuning-metrics table. It reports model half-widths, MVLs, CD
  slope, grid spacing/area/gridness, and the multiplicative scaling of HD
  tuning across CB quintiles, with experimental ranges from Sargolini et al.
  (2006), Long et al. (2025), and Hardcastle et al. (2017). The committed
  version does not yet contain that subsection. If the manuscript is built from
  the working tree, the comparison is present; cite the empirical papers for
  the metric definitions and values, and the four mechanism papers only for the
  prior-art paragraph.
- **Working-tree numerical consistency.** The uncommitted Methods table and
  Results text currently differ on some derived values (e.g., CB MVL 0.56 in
  the table vs 0.51 in the Results; gridness 0.83/0.74/0.58 vs 0.85/0.77/0.55;
  grid spacings 0.40/0.52/0.69 m vs 0.39/0.50/0.66 m). These are manuscript QA
  issues, not literature issues; reconcile them before submission. They do not
  affect the positioning or the citations in this file.
- **Build note.** The working-tree Results cites the four keys
  `kepecs2007gating`, `mel1993synaptic`, `mel1992nmda`, and
  `polegPolsky2016nmda`, which are in `refs-gain.bib` but not in `refs.bib`.
  Merge `refs-gain.bib` into `refs.bib` (or add it to the `\bibliography`
  command) before building; otherwise the new Results subsection will produce
  undefined citations.
- **Positioning risk in the current draft.** `paper/intro.tex` paragraph 5
  begins "Here we propose that the voltage-dependent Mg²⁺ block of the NMDA
  receptor provides this operation." That phrasing implies the mechanism is
  new. It is not: Mel (1992, 1993), Kepecs & Raghavachari (2007), and
  Poleg-Polsky & Diamond (2016) already proposed or demonstrated NMDA-based
  multiplication/gain. The sentence should be changed to "Here we test whether
  this known operation quantitatively accounts for ...", with the prior-art
  citations attached. The title can remain, because it makes a claim about
  implementation in MEC conjunctive cells, not about priority for the
  mechanism.

---

## Positioning

**Prior art.** None of the ingredients in this manuscript is new. Mel (1992,
1993) showed in compartmental models of cat layer 5 pyramidal cells that
NMDA-rich dendrites respond preferentially to spatially clustered synapses, can
implement an approximate sum-of-products/correlation operation, and can solve a
nonlinear pattern-discrimination task. Kepecs & Raghavachari (2007) made the
arithmetic explicit: an NMDA-rich pathway can gate an AMPA-rich pathway and
multiplicatively increase its gain, with a multiplicative model accounting for
99.2% of the variance in firing rate versus 70% for an additive model.
Poleg-Polsky & Diamond (2016) measured the operation in a real circuit,
showing that voltage-dependent NMDAR conductance plus directionally tuned
inhibition multiplicatively scales visual signals in mouse direction-selective
retinal ganglion cells. The idea that NMDA receptor voltage dependence can
multiply or gate inputs therefore predates this work, and the manuscript should
say so explicitly rather than presenting the mechanism as a discovery. The
working-tree Results already does this in the subsection "A known mechanism,
tested against conjunctive-cell tuning"; the remaining task is to bring the
same framing into the Introduction.

**What is genuinely new.** The contribution is a quantitative application of
this known operation to a different system and regime. First, the model is a
physiological Fokker--Planck population of leaky integrate-and-fire neurons in
absolute units, so the nonlinear Mg²⁺ block $B(V)$ is averaged over the full
membrane-potential distribution rather than evaluated at a mean voltage; this
matters because $B(V)$ is nonlinear over the physiological window, so evaluating
it at the mean voltage is not exact, and it lets the model compute the
subthreshold current multiplicatively while treating the f--I curve as a
separate readout. Second, the same model is tested against
three identified MEC conjunctions---HD×CB, CB×CD, and HD×grid---plus a triple
conjunction, rather than against a generic two-input rate matrix. Third, the
manuscript quantifies the product with $R^2$, rank-1 structure, and an
antidiagonal coefficient of variation, and shows that the interaction requires
asymmetric AMPA:NMDA composition: symmetric composition collapses to addition.
The comparison with experimental tuning metrics—gridness, HD MVL and
half-width, CB/CD tuning, and the degree of multiplicative modulation—is what
turns the mechanism into a quantitative account of the cell type rather than a
generic two-input model. Fourth, it derives predictions specific to conjunctive
cells (APV, hyperpolarization, elevated Mg²⁺, and a temporal bandwidth set by
$\tau_m$).
The novelty is the target, the quantitative account, and the graded subthreshold
regime---not the principle.

**How to phrase the shift.** The cleanest framing is: "NMDA-receptor-dependent
multiplicative integration has been proposed in models of cortical dendrites
(Mel, 1992, 1993) and two-state neurons (Kepecs & Raghavachari, 2007), and
demonstrated experimentally in retinal direction-selective ganglion cells
(Poleg-Polsky & Diamond, 2016). Here we ask whether this known biophysical
operation quantitatively accounts for conjunctive cells in medial entorhinal
cortex." Avoid "we propose a novel mechanism" and "we show for the first time
that NMDA multiplies." The defensible claims are: (i) to our knowledge, the
first quantitative test of NMDA-based multiplicative integration in MEC
conjunctive cells; (ii) a physiological population model that averages the
voltage-dependent conductance exactly over the membrane-potential distribution;
and (iii) a demonstration that one mechanism, with different input pairings,
captures HD×CB, CB×CD, HD×grid, and triple conjunctions while making
falsifiable pharmacological and biophysical predictions. The title's
"implements multiplicative integration in ... conjunctive cells" is compatible
with this framing, provided the Introduction acknowledges the prior art before
stating the specific question.
