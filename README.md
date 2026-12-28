# Thymora

[![CI](https://github.com/ZengLLQ/thymora/actions/workflows/ci.yml/badge.svg)](https://github.com/ZengLLQ/thymora/actions/workflows/ci.yml)
![Version](https://img.shields.io/badge/version-0.1.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Domain](https://img.shields.io/badge/domain-immunogenomics-teal)
![Runtime](https://img.shields.io/badge/runtime-stdlib%20%2B%20numpy%20%2B%20scipy-informational)

**Thymora** is a computational immunogenomics, adaptive immune repertoire biophysics, and personalized cancer vaccine simulation platform. It integrates germline V(D)J recombination probability inference, clonal lineage reconstruction with somatic hypermutation selection statistics, intracellular antigen processing (20S/i20S proteasome and TAP1/TAP2 transport), hybrid SMM + bilinear neural MHC Class I affinity prediction, collapsed Dirichlet-multinomial Gibbs immunopeptidome motif deconvolution, biophysical TCR-pMHC contact thermodynamics, junction-minimized tandem-minigene mRNA vaccine optimization, and coupled multi-clone tumor-immune coevolution dynamics (adaptive ODE, stochastic SDE, and exact Gillespie SSA).

> **Research & Educational Disclaimer**: Thymora is strictly a computational bioinformatics research and simulation platform using curated reference matrices and synthetic benchmark cohorts. It is **not** a clinical diagnostic device, medical device, or therapeutic prescribing tool and must not be used directly for patient care or wet-lab clinical vaccine release without independent experimental validation and regulatory approval.

---

## Table of Contents

1. [System Architecture](#system-architecture)
2. [Installation](#installation)
3. [Subsystem Deep Dive & Mathematical Formulations](#subsystem-deep-dive--mathematical-formulations)
   - [3.1 V(D)J Recombination Exact Marginalization & Repertoire Diversity](#31-vdj-recombination-exact-marginalization--repertoire-diversity)
   - [3.2 Affine-Gap Sequence Alignment, TCRdist & Clonal Lineages](#32-affine-gap-sequence-alignment-tcrdist--clonal-lineages)
   - [3.3 Antigen Processing: 20S/i20S Proteasome & TAP1/TAP2 Transport](#33-antigen-processing-20si20s-proteasome--tap1tap2-transport)
   - [3.4 MHC-I Thermodynamics, SMM, Bilinear Neural Encoder & Gibbs Deconvolution](#34-mhc-i-thermodynamics-smm-bilinear-neural-encoder--gibbs-deconvolution)
   - [3.5 TCR-pMHC Structural Contact Energy & Neoantigen Fitness](#35-tcr-pmhc-structural-contact-energy--neoantigen-fitness)
   - [3.6 Tandem-Minigene mRNA Vaccine Cassette Optimization](#36-tandem-minigene-mrna-vaccine-cassette-optimization)
   - [3.7 Tumor-Immune Coevolution: RKF45 ODE, SDE & Gillespie SSA](#37-tumor-immune-coevolution-rkf45-ode-sde--gillespie-ssa)
   - [3.8 Statistical Inference, Ranking Metrics & Global Sensitivity](#38-statistical-inference-ranking-metrics--global-sensitivity)
4. [Module Inventory](#module-inventory)
5. [CLI Reference](#cli-reference)
6. [SDK Walkthrough](#sdk-walkthrough)
7. [Validation, Benchmarks & Invariants](#validation-benchmarks--invariants)
8. [Sample Terminal Output (7-bit ASCII)](#sample-terminal-output-7-bit-ascii)
9. [Architectural Trade-offs & Known Limitations](#architectural-trade-offs--known-limitations)

---

## System Architecture

```mermaid
flowchart TD
    subgraph Inputs["Inputs & Reference Constants"]
        A1["Somatic Missense Mutations"]
        A2["AIRR-seq TCR-beta Repertoire"]
        A3["MS-Eluted Immunopeptidome"]
        A4["Germline TRBV/D/J & HLA-I Pockets"]
    end

    subgraph RepEngine["Adaptive Repertoire Subsystem"]
        B1["recombination.py (VDJModel DP, Hill, Chao1)"]
        B2["alignment.py (Gotoh SW/NW, TCRdist)"]
        B3["lineage.py (NJ, Edmonds MSA, Fitch, BASELINe)"]
        B4["statistics.py (Fisher, Beta-Binomial, BH FDR)"]
    end

    subgraph PresEngine["Antigen Presentation & Deconvolution"]
        C1["processing.py (20S/i20S + TAP1/TAP2)"]
        C2["neural.py (BilinearAffinityNet + AdamW)"]
        C3["mhc_binding.py (SMM + GibbsCluster)"]
    end

    subgraph RecVax["Recognition & Vaccine Optimization"]
        D1["recognition.py (MJ + Debye-Huckel + Luksza)"]
        D2["vaccine.py (Submodular + SA + 2-opt Junctions)"]
    end

    subgraph DynEngine["Coevolution & Verification"]
        E1["dynamics.py (RKF45 ODE, SDE, Gillespie SSA)"]
        E2["calibration.py (Synthetic Cohorts + Checks)"]
        E3["viz.py & reporting.py (7-bit ASCII + JSON)"]
    end

    A2 --> B1 --> B2 --> B3
    A2 --> B4
    A4 --> B1
    A4 --> C3
    A3 --> C3
    A1 --> C1 --> D1
    C2 --> C3 --> D1
    B1 --> D1
    D1 --> D2
    D2 --> E1
    E1 --> E2 --> E3
    D1 --> E3
    B3 --> E3
    C3 --> E3
```

### Module Dependency Hierarchy

```mermaid
flowchart LR
    constants --> types --> sequences --> alignment
    sequences --> processing
    sequences --> neural --> mhc_binding
    alignment --> recombination --> lineage
    alignment --> recognition
    processing --> recognition
    mhc_binding --> recognition --> vaccine
    mhc_binding --> vaccine
    types --> dynamics
    types --> statistics
    types --> io_formats
    recombination --> calibration
    lineage --> calibration
    mhc_binding --> calibration
    vaccine --> calibration
    dynamics --> calibration
    statistics --> calibration
    calibration --> reporting --> cli
    viz --> reporting
```

---

## Installation

Thymora depends solely on the standard library, `numpy`, and `scipy` for core execution across Linux, macOS, and Windows (Python 3.11 and 3.12+):

```bash
git clone https://github.com/ZengLLQ/thymora.git
cd thymora
pip install -e ".[dev]"
```

Optional extras:

- `pip install -e ".[bio]"` enables guarded `Bio.SeqRecord.SeqRecord` conversion inside `thymora.io_formats`.

---

## Subsystem Deep Dive & Mathematical Formulations

### 3.1 V(D)J Recombination Exact Marginalization & Repertoire Diversity

`thymora.recombination.VDJModel` implements an IGoR/OLGA-style probabilistic model over human `TRBV`-`TRBD`-`TRBJ` rearrangements with germline gene priors, exonuclease trimming distributions, and TdT dinucleotide Markov chains for untemplated N1 (V-D) and N2 (D-J) insertions:

$$P(\sigma_{\text{nt}}) = \sum_{\substack{V, D, J \\ d_V, d_{D5}, d_{D3}, d_J \\ n_{VD}, n_{DJ} \vdash \sigma_{\text{nt}}}} P(V) P(J) P(D) P(d_V) P(d_J) P(d_{D5}) P(d_{D3}) P(|n_{VD}|) P(|n_{DJ}|) \, P_{\text{Markov}}(n_{VD} \mid b_V) \, P_{\text{Markov}}(n_{DJ} \mid b_D)$$

All scenario weights are evaluated in log-space and summed via `scipy.special.logsumexp`, including scenarios in which the D segment is completely deleted ($d_{D5} + d_{D3} \ge |D|$) and N1 abuts N2 directly.

For amino-acid sequences $\sigma_{\text{aa}}$, `pgen_amino_acid_exact` executes a 4-state Markov dynamic program over synonymous codon realizations along the junction:

$$P_{\text{gen}}(\sigma_{\text{aa}}) = \sum_{\sigma_{\text{nt}} : \mathcal{T}(\sigma_{\text{nt}}) = \sigma_{\text{aa}}} P_{\text{gen}}(\sigma_{\text{nt}}) \ge P_{\text{gen}}(\sigma_{\text{nt}}^*)$$

Repertoire diversity computes the full **Hill number spectrum** ${}^q D$:

$${}^q D = \left(\sum_{i=1}^{S} p_i^q\right)^{\frac{1}{1-q}}, \qquad {}^1 D = \exp\!\left(-\sum_{i=1}^{S} p_i \ln p_i\right), \qquad {}^{\infty} D = \frac{1}{\max_i p_i}$$

guaranteeing the strict monotonicity invariant ${}^0 D \ge {}^{0.5} D \ge {}^1 D \ge {}^2 D \ge {}^{\infty} D$, alongside **Chao1** asymptotic richness, **Pielou** evenness, **clonality** ($1 - J$), **Morisita-Horn**, and **Jaccard** overlaps.

### 3.2 Affine-Gap Sequence Alignment, TCRdist & Clonal Lineages

`thymora.alignment` implements Gotoh's three-state affine-gap dynamic programming (`M`, `Ix`, `Iy`) for both global (`needleman_wunsch_affine`) and local (`smith_waterman_affine`) alignments over `BLOSUM62`, where a gap of length $k$ receives cost $g_{\text{open}} + (k - 1) g_{\text{extend}}$.

Weighted multi-loop **TCRdist** compares germline-anchored CDR1, CDR2, and trimmed CDR3 loops:

$$d_{\text{TCR}}(a, b) = d_{\text{loop}}(\text{CDR1}_a, \text{CDR1}_b) + d_{\text{loop}}(\text{CDR2}_a, \text{CDR2}_b) + 3 \, d_{\text{loop}}(\text{CDR3}_a, \text{CDR3}_b)$$

with single-residue mismatch costs $c(x,y) = \operatorname{clip}(4 - \text{BLOSUM62}_{x,y}, 1, 4)$.

`thymora.lineage` constructs rooted clonal lineage trees via:

- **Saitou-Nei Neighbor-Joining** for unrooted evolutionary topologies.
- **Chu-Liu / Edmonds Minimum Spanning Arborescence** with full directed-cycle contraction and unpacking rooted at the putative germline sequence.
- **Fitch Maximum Parsimony** bottom-up/top-down ancestral sequence inference annotated with replacement ($R$) and silent ($S$) codon mutations.
- **SHM Motif Enrichment** comparing observed mutation rates at `WRCY`/`RGYW` hotspots versus `SYC`/`GRS` coldspots.
- **BASELINe Selection Pressure Posterior** ($\Sigma$): maps a `Beta(1 + R, 1 + S)` posterior over replacement fraction $p$ onto log-odds selection pressure with exact Jacobian $|dp/d\Sigma| = p(1 - p)$:

$$\Sigma = \ln\!\left(\frac{p / (1 - p)}{p_0 / (1 - p_0)}\right)$$

### 3.3 Antigen Processing: 20S/i20S Proteasome & TAP1/TAP2 Transport

`thymora.processing` models the IFN-$\gamma$-inducible blend ($\gamma_{\text{IFN}} \in [0,1]$) between constitutive 20S and immunoproteasome i20S cleavage preferences across P3-P1' flanking residues:

$$s(P_3..P_1') = (1 - \gamma_{\text{IFN}}) s_{\text{20S}}(P_1) + \gamma_{\text{IFN}} s_{\text{i20S}}(P_1) + s(P_1') + 0.55 s(P_2) + 0.30 s(P_3)$$

Total proteasomal liberation combines N-terminal cleavage, C-terminal cleavage, and internal survival against premature cutting:

$$P_{\text{cleave}}(p) = P_N(p) \, P_C(p) \prod_{j=1}^{|p|-1} \left(1 - h_{\text{int}}(j)\right)$$

TAP1/TAP2 transport models Peters-style N1-N3 and C$\Omega$ free energies $\Delta G_{\text{TAP}}$ (kcal/mol) mapped through a Boltzmann logistic sigmoid, yielding overall processing efficiency $P_{\text{proc}}(p) = P_{\text{cleave}}(p) P_{\text{TAP}}(p)$ and log2 **Differential Agretopicity Index**:

$$\text{DAI} = \log_2\!\left(\frac{K_d^{\text{wt}}}{K_d^{\text{mut}}}\right)$$

### 3.4 MHC-I Thermodynamics, SMM, Bilinear Neural Encoder & Gibbs Deconvolution

`thymora.mhc_binding` and `thymora.neural` unite three layers:

1. **Boltzmann Free-Energy Thermodynamics** ($T = 310.15\text{ K}$, $RT \approx 0.6163\text{ kcal/mol}$):
   $$K_d\text{ (nM)} = 10^9 \exp\!\left(\frac{\Delta G}{R T}\right), \qquad \Delta G = R T \ln\!\left(10^{-9} K_d\right)$$
2. **Stabilized Matrix Method (SMM)** ridge regression fitted around curated HLA-I pocket anchor priors via closed-form Cholesky solve (`scipy.linalg.solve`):
   $$\mathbf{w} = (\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I})^{-1} \mathbf{X}^\top (\mathbf{y} - \mathbf{y}_{\text{prior}} - b)$$
3. **Pure-NumPy Bilinear Interaction Neural Network (`BilinearAffinityNet`)**: dual `Linear -> GELU -> Linear` encoders over flattened peptide physicochemical features (`5 Atchley + charge + hydropathy`) and 12-residue HLA pocket pseudo-sequences, combined through a Hadamard/bilinear dot product plus linear skip connection, trained with AdamW, cosine LR decay, gradient clipping, and exact analytical reverse-mode backpropagation verified against central finite differences ($< 10^{-5}$ relative error).

For unlabelled immunopeptidomics MS-eluted ligandomes, `gibbs_deconvolve_immunopeptidome` implements a **collapsed Dirichlet-multinomial Gibbs sampler** across $K$ HLA-I alleles plus a uniform contaminant/trash cluster ($K+1$):

$$\ln P(z_i = k \mid \mathbf{z}_{-i}, \mathbf{X}) = \ln(n_{k,-i} + \gamma) + \sum_{p=1}^{9} \ln\!\left(\frac{c_{k,p,x_{i,p}}^{-i} + \alpha_{k,p,x_{i,p}}}{n_{k,-i} + \sum_{a} \alpha_{k,p,a}}\right)$$

recording posterior assignment probabilities, Shannon information content $I_p = \log_2 20 - H_p$ (bits), log-likelihood traces, and Hubert-Arabie Adjusted Rand Index (ARI).

### 3.5 TCR-pMHC Structural Contact Energy & Neoantigen Fitness

`thymora.recognition` strips MHC anchor residues (P2 and P$\Omega$) to expose the solvent-facing peptide core and threads the trimmed TCR CDR3$\beta$ apex to minimize total binding free energy:

$$\Delta G_{\text{TCR-pMHC}} = 0.45\, RT \sum_{\text{pairs}} e^{\text{MJ}}_{ij} + \sum_{i,j} \frac{z_i z_j \ell_B (RT)}{r_{ij}} e^{-r_{ij}/\lambda_D} + \gamma_{\text{hyd}} \Delta A_{\text{buried}} + T\Delta S_{\text{loop}}$$

where $e^{\text{MJ}}_{ij}$ is the Betancourt-Thirumalai solvent-referenced Miyazawa-Jernigan potential, $\ell_B = 0.713\text{ nm}$ (Bjerrum length in water at 310 K), and $\lambda_D = 0.78\text{ nm}$ (Debye screening length at ~150 mM salt).

Foreignness probability $R_i$ sums Boltzmann-weighted Smith-Waterman alignments against a curated foreign viral/microbial epitope panel, while central-tolerance self-similarity $P_{\text{self}}$ penalizes homology to housekeeping self proteins. The Luksza-inspired clone-fitness score integrates cancer cell fraction (CCF), $\log_2(1 + \text{TPM})$, processing, affinity amplitude, foreignness, self-dissimilarity, and TCR contact complementarity.

### 3.6 Tandem-Minigene mRNA Vaccine Cassette Optimization

`thymora.vaccine` designs poly-epitope 27-mer tandem-minigene constructs:

1. **Submodular Greedy Subset Selection**: balances cumulative neoantigen priority, normalized HLA allele Shannon coverage entropy (hedging against single-allele LOH escape), and gene diversity.
2. **Junctional Neo-Epitope Scanner**: enumerates every synthetic 8–10mer spanning `[left_minigene | linker | right_minigene]` across all patient HLA alleles and penalizes spurious binders ($K_d < 500\text{ nM}$) via $\operatorname{clip}(\log_{10}(500 / K_d), 0, 3)$.
3. **Simulated Annealing + 2-opt Ordering**: optimizes epitope permutations (swap and segment reversal) and linker choices (`GGSGGS`, `GPGPG`, `AAY`, direct fusion) over memoized junction matrices.
4. **mRNA Synthesis Checks**: human-optimal reverse translation, GC window `[0.45, 0.68]`, Codon Adaptation Index (CAI), homopolymer run checks, and GRAVY hydrophobicity warnings.

### 3.7 Tumor-Immune Coevolution: RKF45 ODE, SDE & Gillespie SSA

`thymora.dynamics` evolves the 9-state system $\mathbf{y} = [T_s, T_e, T_b, E, R, D, X, V_{\text{vax}}, C_{\text{cpi}}]^\top$:

$$\begin{aligned}
\frac{dT_s}{dt} &= r_s T_s\!\left(1 - \frac{T_{\text{tot}}}{K}\right) - \frac{k_s E T_s}{1 + \alpha_R R + \alpha_X X_{\text{eff}}} - (\mu_{se} + \mu_{sb}) T_s \\
\frac{dT_e}{dt} &= r_e T_e\!\left(1 - \frac{T_{\text{tot}}}{K}\right) + \mu_{se} T_s - \frac{k_e E T_e}{1 + \alpha_R R + \alpha_X X_{\text{eff}}} - \mu_{eb} T_e \\
\frac{dT_b}{dt} &= r_b T_b\!\left(1 - \frac{T_{\text{tot}}}{K}\right) + \mu_{sb} T_s + \mu_{eb} T_e - k_b E T_b \\
\frac{dE}{dt} &= s_E (1 + g_V V_{\text{vax}})(0.25 + 0.75 D) + \frac{p_E (D + 0.25 A)}{0.45 + D + 0.25 A} \frac{E}{1 + 0.65 X_{\text{eff}}} - d_E E
\end{aligned}$$

where $X_{\text{eff}} = X \frac{K_{50}}{K_{50} + C_{\text{cpi}}}$ captures anti-PD-1 checkpoint blockade relief and $T_b$ represents `B2M`/HLA-LOH antigen-presentation-loss escape clones.

Three complementary solvers are provided:

- **Adaptive Dormand-Prince RK4(5)** with PI step-size control and exact breakpoint splitting at bolus `DoseEvent` timestamps.
- **Euler-Maruyama SDE** with multiplicative demographic and microenvironmental Wiener noise.
- **Exact Gillespie SSA** discrete birth-death-mutation jump simulator for small-population escape fixation and stochastic extinction.

Post-integration central finite-difference Jacobian linearization classifies regimes (`immune_elimination`, `stable_equilibrium`, `antigen_loss_escape`, `tumor_progression`) via dominant eigenvalue real part $\max \operatorname{Re}(\lambda_i)$.

### 3.8 Statistical Inference, Ranking Metrics & Global Sensitivity

`thymora.statistics` provides exact two-sided Fisher tests, beta-binomial overdispersion likelihood-ratio tests for longitudinal clonal expansion, step-up Benjamini-Hochberg FDR $q$-values, tie-corrected ROC-AUC, PR-AUC (average precision), NDCG@K, Spearman $\rho$, Brier score, non-parametric bootstrap CIs, Saltelli/Jansen variance-based **Sobol indices** ($S_i, S_{Ti}$), and **Morris elementary effects** ($\mu^*, \sigma$).

---

## Module Inventory

| Module | Subsystem | Primary Responsibilities |
| --- | --- | --- |
| `constants.py` | Reference Data | BLOSUM62, Miyazawa-Jernigan, Atchley, TRBV/D/J germlines, 10 HLA-I pockets, 20S/i20S & TAP matrices, human codon usage |
| `types.py` | Data Models | Validated dataclasses and domain exception guards across all subsystems |
| `sequences.py` | Biochemistry | Translation, Henderson-Hasselbalch charge/pI, GRAVY, MW, mutation candidate extraction, 27-mer minigenes, CAI/GC |
| `alignment.py` | Alignment | Gotoh affine-gap Smith-Waterman & Needleman-Wunsch, germline V/J assignment, multi-loop TCRdist |
| `recombination.py` | Repertoire | V(D)J generative model, exact nt/aa $P_{\text{gen}}$ DP, Zipf sampling, Hill spectrum, Chao1, Morisita-Horn, V-J matrix |
| `lineage.py` | Evolution | TCRdist clustering, Neighbor-Joining, Edmonds MSA, Fitch parsimony, SHM motifs, BASELINe $\Sigma$ posterior |
| `processing.py` | Antigen Prep | 20S/i20S cleavage blend, internal cut survival, TAP1/TAP2 $\Delta G$ transport, DAI |
| `neural.py` | ML Engine | Pure-NumPy `BilinearAffinityNet`, exact GELU backprop, AdamW, cosine LR, finite-difference gradient check |
| `mhc_binding.py` | Presentation | Boltzmann $K_d \leftrightarrow \Delta G$, SMM ridge solver, Neural-SMM ensemble, Collapsed-Gibbs motif deconvolution |
| `recognition.py` | TCR Binding | MJ + Debye-Huckel + hydrophobic threading, foreignness $R_i$, self-tolerance, Luksza neoantigen ranking |
| `vaccine.py` | Vaccine Design | Submodular selection, junctional off-target scanner, SA + 2-opt cassette optimization, mRNA diagnostics |
| `dynamics.py` | Dynamics | 9-state tumor-immune ODE (Dormand-Prince RKF45), SDE (Euler-Maruyama), Gillespie SSA, Jacobian stability |
| `statistics.py` | Inference | Fisher exact, beta-binomial LRT, BH FDR, ROC/PR/NDCG/Spearman/Brier, bootstrap CI, Sobol & Morris |
| `io_formats.py` | File I/O | FASTA, AIRR-seq TSV, somatic mutation CSV, deterministic JSON reports, optional Biopython adapter |
| `calibration.py` | Validation | Synthetic patient cohort generators, brute-force DP verifier, full benchmark suite |
| `viz.py` | Visualization | Pure 7-bit ASCII logos, heatmaps, phylogenetic trees, trajectories, ROC curves, cassette maps |
| `reporting.py` | Orchestration | End-to-end `run_patient_pipeline` executive dossier and benchmark formatter |
| `cli.py` | CLI | `argparse` interface exposing 7 operational subcommands with JSON export |

---

## CLI Reference

Both `thymora <command>` and `python -m thymora.cli <command>` expose seven subcommands with common `--seed`, `--output-json`, and `--no-ascii` options:

```bash
thymora demo --seed 42 --output-json reports/patient_dossier.json
thymora repertoire --seed 42 --n-clones 45 --radius 28
thymora deconvolve --seed 42 --n-peptides 120 --iterations 55
thymora prioritize --seed 42 --n-mutations 18 --ifn-gamma 0.65
thymora vaccine --seed 42 --n-mutations 16 --n-epitopes 6 --sa-steps 120
thymora simulate --seed 42 --days 120 --with-sde
thymora benchmark --seed 42
```

Four standalone end-to-end scripts live in `examples/`:

- `python examples/01_repertoire_vdj_and_lineage.py`
- `python examples/02_immunopeptidome_deconvolution.py`
- `python examples/03_neoantigen_vaccine_design.py`
- `python examples/04_tumor_immune_dynamics.py`

---

## SDK Walkthrough

```python
from thymora import (
    DEFAULT_PATIENT_ALLELES,
    MHCBindingPredictor,
    VDJModel,
    default_combination_regimen,
    generate_synthetic_mutations,
    optimize_vaccine_cassette,
    prioritize_neoantigens,
    solve_tumor_immune_ode,
)

alleles = list(DEFAULT_PATIENT_ALLELES[:6])
mutations = generate_synthetic_mutations(16, patient_alleles=alleles, seed=42)
mhc = MHCBindingPredictor(alleles=alleles, seed=42)

ranked = prioritize_neoantigens(mutations, alleles, predictor=mhc)
cassette = optimize_vaccine_cassette(ranked, mutations, alleles, predictor=mhc, n_epitopes=6)
traj = solve_tumor_immune_ode(t_end=120.0, doses=default_combination_regimen())

vdj = VDJModel()
event = vdj.sample_event(__import__("numpy").random.default_rng(42))
pgen = vdj.pgen_nucleotide_exact(event.cdr3_nt, v_gene=event.v_gene, j_gene=event.j_gene)
print(f"Top={ranked[0].candidate.mut_peptide} Kd={ranked[0].mut_binding.kd_nm:.1f}nM "
      f"VaxGC={cassette.gc_content:.2f} Regime={traj.stability_regime} Pgen={pgen:.2e}")
```

---

## Validation, Benchmarks & Invariants

Run `pytest -v` and `thymora benchmark` to verify every quantitative invariant:

| Subsystem Check | Method / Metric | Target Invariant | Measured (`--seed 42 --quick`) |
| --- | --- | --- | --- |
| Neural backpropagation | Analytical vs central finite difference | Max relative error $< 10^{-5}$ | `5.84e-06` |
| Exact V(D)J DP marginalization | DP vs independent brute-force enumeration | Relative error $< 10^{-10}$ | `4.44e-16` |
| Amino-acid vs nucleotide $P_{\text{gen}}$ | Codon-summed DP monotonicity | $P_{\text{gen}}(\text{aa}) \ge P_{\text{gen}}(\text{nt})$ | PASS |
| Hill diversity spectrum | Monotonicity across orders $q$ | ${}^0 D \ge {}^{0.5} D \ge {}^1 D \ge {}^2 D \ge {}^{\infty} D$ | PASS |
| MHC-I SMM / Neural-SMM ensemble | Held-out synthetic epitope ROC-AUC | $\text{AUC} \ge 0.80$ | `0.9937` / `0.9933` (rho `0.9866`, Brier `0.0470`) |
| Collapsed-Gibbs deconvolution | Adjusted Rand Index (ARI) vs truth | $\text{ARI} \ge 0.45$, posterior sums $= 1.0$ | `0.5529` (H drop `1.5357` bits) |
| Proteasome + TAP processing | Good vs disfavored cleavage ROC-AUC | $\text{AUC} \ge 0.80$ | `1.0000` |
| Dormand-Prince RKF45 | Exact scalar decay & 9-state positivity | Rel. error $< 10^{-6}$, drift $= 0.0$ | PASS (`0.0` drift) |
| Vaccine junction optimization | SA + 2-opt vs unoptimized direct fusion | Risk $\le$ baseline risk | `-60.8%` risk reduction |
| Global Sobol sensitivity ($S_{Ti}$) | Variance-based Saltelli/Jansen ranking | Top resistance driver identified | `escape_mutation_rate` (`0.811`) |
| Terminal visualization | Strict 7-bit ASCII sanitizer | `ord(c) < 128` across every view | PASS |

---

## Sample Terminal Output (7-bit ASCII)

```text
HLA Motif Logo: HLA-A*02:01 (max 4.32 bits)
bits
 4.3|
 3.6|    L                     V
 2.9|    L                     V
 2.2|    L                     V
 1.4|    L                     V
 0.7|    L     :     :         V
    +---------------------------
pos  P1 P2 P3 P4 P5 P6 P7 P8 P9

mRNA Vaccine Cassette (6 minigenes, 187 aa, 561 nt)
GC=62.4%  CAI=1.000  HLA_entropy=0.941  JunctionRisk=1.24 (vs 4.82, -74.3%)
  [TP53_01]=GGSGGS=[KRAS_02]=AAY=[BRAF_05]~GPGPG~[PIK3CA_03]=GGSGGS=[EGFR_04]
  key: =linker= safe | ~linker~ weak risk | !linker! strong risk
```

---

## Architectural Trade-offs & Known Limitations

- **Self-contained reference biophysics**: Built-in HLA-I pocket priors, 20S/i20S cleavage weights, TAP free energies, and V(D)J gene segments are curated approximations designed for reproducible offline execution rather than replacements for large-scale proprietary datasets (e.g., IEDB, NetMHCpan, IMGT/HLA full alleles).
- **MHC Class II & structural docking**: Current binding, deconvolution, and vaccine scanning target MHC Class I lengths (8–11mers); CD4+ MHC-II open-groove core alignment and atomistic pMHC-TCR MD refinement are outside scope.
- **Repertoire scaling**: Exact codon-level `pgen_amino_acid_exact` enumerates all germline trimming pairs per query and is best suited to focused candidate sets rather than multi-million-read sequencing runs without compiled indexing.
- **Clinical validity**: Synthetic parameterizations in `dynamics.py` illustrate nonlinear coevolution, checkpoint blockade relief, and `B2M`/HLA-LOH escape dynamics quantitatively, but patient-specific kinetic parameters require longitudinal clinical calibration.
- **No external web frontend**: All outputs remain headless Python API, structured JSON/CSV/AIRR-TSV/FASTA files, and pure 7-bit ASCII terminal plots for maximum cross-platform reliability.

---

## License

Released under the [MIT License](LICENSE).
