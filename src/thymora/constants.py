"""Physicochemical, germline, HLA-I, proteasome, TAP, and codon reference tables.

All matrices and constants are self-contained so the package runs with zero
external downloads or network access. Amino-acid ordering follows the standard
alphabet ``ACDEFGHIKLMNPQRSTVWY`` everywhere in Thymora.

References
----------
- Atchley et al. (2005) PNAS 102(18):6395-6400 (factor scores).
- Henikoff & Henikoff (1992) PNAS 89(22):10915-10919 (BLOSUM62).
- Miyazawa & Jernigan (1996) JMB 256(3):623-644 (contact potentials).
- Peters et al. (2003) J. Immunol. 171:1741-1747 (TAP affinity model).
- Kesmir et al. (2002) Protein Eng. 15:287-296 (20S/i20S cleavage motifs).
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Thermodynamic and physical constants
# ---------------------------------------------------------------------------
R_KCAL_MOL_K: float = 0.00198720425864083
T_PHYSIOLOGICAL_K: float = 310.15
RT_PHYSIOLOGICAL_KCAL: float = R_KCAL_MOL_K * T_PHYSIOLOGICAL_K  # ~0.6163 kcal/mol
BJERRUM_LENGTH_WATER_NM: float = 0.713  # at 310 K in aqueous medium (eps ~ 74)
DEBYE_LENGTH_PHYSIOL_NM: float = 0.78  # ~150 mM monovalent ionic strength
HYDROPHOBIC_BURIAL_KCAL_NM2: float = -1.65  # solvation gain per nm^2 buried nonpolar area

# Standard 20 amino acids and indexing
AMINO_ACIDS: str = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX: dict[str, int] = {aa: idx for idx, aa in enumerate(AMINO_ACIDS)}
N_AA: int = len(AMINO_ACIDS)
NUCLEOTIDES: str = "ACGT"
NT_TO_INDEX: dict[str, int] = {nt: idx for idx, nt in enumerate(NUCLEOTIDES)}

# Average residue molecular weights (Da, anhydrous residue mass)
AA_MOLECULAR_WEIGHT: dict[str, float] = {
    "A": 71.0788, "C": 103.1388, "D": 115.0886, "E": 129.1155, "F": 147.1766,
    "G": 57.0519, "H": 137.1411, "I": 113.1594, "K": 128.1741, "L": 113.1594,
    "M": 131.1926, "N": 114.1038, "P": 97.1167, "Q": 128.1307, "R": 156.1875,
    "S": 87.0782, "T": 101.1051, "V": 99.1326, "W": 186.2132, "Y": 163.1760,
}
WATER_MASS_DA: float = 18.01528

# Kyte-Doolittle hydropathy scale
KYTE_DOOLITTLE: dict[str, float] = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

# Approximate accessible surface area (nm^2) of residue in Gly-X-Gly tripeptide
AA_ASA_NM2: dict[str, float] = {
    "A": 1.13, "C": 1.40, "D": 1.51, "E": 1.83, "F": 2.18,
    "G": 0.85, "H": 1.94, "I": 1.82, "K": 2.11, "L": 1.80,
    "M": 2.04, "N": 1.58, "P": 1.43, "Q": 1.89, "R": 2.41,
    "S": 1.22, "T": 1.46, "V": 1.60, "W": 2.59, "Y": 2.29,
}

# Henderson-Hasselbalch pKa constants
PKA_NTERM: float = 9.69
PKA_CTERM: float = 2.34
PKA_SIDECHAIN_ACID: dict[str, float] = {"D": 3.65, "E": 4.25, "C": 8.18, "Y": 10.07}
PKA_SIDECHAIN_BASE: dict[str, float] = {"H": 6.00, "K": 10.53, "R": 12.48}

# Net electrostatic charge proxy at physiological pH 7.4
AA_CHARGE_PH74: dict[str, float] = {
    "A": 0.0, "C": -0.14, "D": -1.0, "E": -1.0, "F": 0.0,
    "G": 0.0, "H": 0.04, "I": 0.0, "K": 1.0, "L": 0.0,
    "M": 0.0, "N": 0.0, "P": 0.0, "Q": 0.0, "R": 1.0,
    "S": 0.0, "T": 0.0, "V": 0.0, "W": 0.0, "Y": 0.0,
}

# Atchley et al. (2005) 5 normalized biochemical factors:
# [Polarity, SecondaryStructure, MolecularVolume, CodonDiversity, Electrostatic]
ATCHLEY_FACTORS: np.ndarray = np.array([
    [-0.591, -1.302, -0.733,  1.570, -0.146],  # A
    [-1.343,  0.465, -0.862, -1.020, -0.255],  # C
    [1.050,  0.302, -3.656, -0.259, -3.242],  # D
    [1.357, -1.453,  1.477,  0.113, -0.837],  # E
    [-1.006, -0.590,  1.891, -0.397,  0.412],  # F
    [-0.384,  1.652,  1.330,  1.045,  2.064],  # G
    [0.336, -0.417, -1.673, -1.474, -0.078],  # H
    [-1.239, -0.547,  2.131,  0.393,  0.816],  # I
    [1.831, -0.561,  0.533, -0.277,  1.648],  # K
    [-1.019, -0.987, -1.505,  1.266, -0.912],  # L
    [-0.663, -1.524,  2.219, -1.005,  1.212],  # M
    [0.945,  0.828,  1.299, -0.169,  0.933],  # N
    [0.189,  2.081, -1.628,  0.421, -1.392],  # P
    [0.931, -0.179, -3.005, -0.503, -1.853],  # Q
    [1.538, -0.055,  1.502,  0.440,  2.897],  # R
    [-0.228,  1.399, -4.760,  0.670, -2.647],  # S
    [-0.032,  0.326,  2.213,  0.908,  1.313],  # T
    [-1.337, -0.279, -0.544,  1.242, -1.262],  # V
    [-0.595,  0.009,  0.672, -2.128, -0.184],  # W
    [0.260,  0.830,  3.097, -0.838,  1.512],  # Y
], dtype=np.float64)

# Standard BLOSUM62 symmetric 20x20 substitution matrix (alphabet: ACDEFGHIKLMNPQRSTVWY)
BLOSUM62: np.ndarray = np.array([
    [4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -2],  # A
    [0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2],  # C
    [-2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3],  # D
    [-1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2],  # E
    [-2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3],  # F
    [0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3],  # G
    [-2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2],  # H
    [-1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1],  # I
    [-1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2],  # K
    [-1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1],  # L
    [-1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1],  # M
    [-2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2],  # N
    [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3],  # P
    [-1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1],  # Q
    [-1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2],  # R
    [1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2],  # S
    [0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2],  # T
    [0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1],  # V
    [-3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2],  # W
    [-2, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7],  # Y
], dtype=np.float64)

# Miyazawa-Jernigan (1996) Table 3 shifted quasi-chemical contact energy matrix (in k_B T)
# Centered around solvent reference so hydrophobic pairs are strongly negative (favorable)
# and polar/charged like-charge pairs are weakly favorable to repulsive.
_MJ_RAW: np.ndarray = np.array([
    [  # A
        -2.72, -3.57, -1.70, -1.51, -4.81, -2.31, -2.41, -4.58, -1.31, -4.91,
        -3.94, -1.84, -2.03, -1.89, -1.83, -2.01, -2.32, -4.04, -3.82, -3.36,
    ],
    [  # C
        -3.57, -5.44, -2.41, -2.27, -5.80, -3.16, -3.60, -5.50, -1.95, -5.83,
        -4.99, -2.59, -3.07, -2.85, -2.57, -2.86, -3.11, -4.96, -4.95, -4.16,
    ],
    [  # D
        -1.70, -2.41, -1.21, -1.02, -3.48, -1.59, -2.32, -3.17, -1.68, -3.40,
        -2.57, -1.68, -1.33, -1.46, -2.29, -1.63, -1.80, -2.48, -2.84, -2.76,
    ],
    [  # E
        -1.51, -2.27, -1.02, -0.91, -3.56, -1.22, -2.15, -3.27, -1.80, -3.59,
        -2.89, -1.51, -1.26, -1.42, -2.27, -1.48, -1.74, -2.67, -2.99, -2.79,
    ],
    [  # F
        -4.81, -5.80, -3.48, -3.56, -7.26, -4.13, -4.77, -6.84, -3.36, -7.28,
        -6.56, -3.75, -4.25, -4.10, -3.98, -4.02, -4.28, -6.29, -6.16, -5.66,
    ],
    [  # G
        -2.31, -3.16, -1.59, -1.22, -4.13, -2.24, -2.15, -3.78, -1.15, -4.16,
        -3.39, -1.74, -1.87, -1.66, -1.72, -1.82, -2.08, -3.38, -3.42, -3.01,
    ],
    [  # H
        -2.41, -3.60, -2.32, -2.15, -4.77, -2.15, -3.05, -4.14, -1.35, -4.54,
        -3.98, -2.08, -2.25, -1.98, -2.16, -2.11, -2.42, -3.58, -3.98, -3.52,
    ],
    [  # I
        -4.58, -5.50, -3.17, -3.27, -6.84, -3.78, -4.14, -6.54, -3.01, -7.04,
        -6.02, -3.24, -3.76, -3.67, -3.63, -3.52, -4.03, -6.05, -5.78, -5.25,
    ],
    [  # K
        -1.31, -1.95, -1.68, -1.80, -3.36, -1.15, -1.35, -3.01, -0.12, -3.37,
        -2.48, -1.21, -0.97, -1.29, -0.59, -1.05, -1.31, -2.49, -2.69, -2.60,
    ],
    [  # L
        -4.91, -5.83, -3.40, -3.59, -7.28, -4.16, -4.54, -7.04, -3.37, -7.37,
        -6.48, -3.74, -4.20, -4.04, -4.03, -3.92, -4.34, -6.48, -6.14, -5.67,
    ],
    [  # M
        -3.94, -4.99, -2.57, -2.89, -6.56, -3.39, -3.98, -6.02, -2.48, -6.48,
        -5.46, -2.95, -3.45, -3.30, -3.12, -3.03, -3.51, -5.32, -5.55, -4.91,
    ],
    [  # N
        -1.84, -2.59, -1.68, -1.51, -3.75, -1.74, -2.08, -3.24, -1.21, -3.74,
        -2.95, -1.68, -1.53, -1.71, -1.64, -1.58, -1.88, -2.83, -3.07, -2.76,
    ],
    [  # P
        -2.03, -3.07, -1.33, -1.26, -4.25, -1.87, -2.25, -3.76, -0.97, -4.20,
        -3.45, -1.53, -1.75, -1.73, -1.70, -1.57, -1.90, -3.32, -3.73, -3.19,
    ],
    [  # Q
        -1.89, -2.85, -1.46, -1.42, -4.10, -1.66, -1.98, -3.67, -1.29, -4.04,
        -3.30, -1.71, -1.73, -1.54, -1.80, -1.49, -1.90, -3.07, -3.11, -2.97,
    ],
    [  # R
        -1.83, -2.57, -2.29, -2.27, -3.98, -1.72, -2.16, -3.63, -0.59, -4.03,
        -3.12, -1.64, -1.70, -1.80, -1.55, -1.62, -1.90, -3.07, -3.41, -3.16,
    ],
    [  # S
        -2.01, -2.86, -1.63, -1.48, -4.02, -1.82, -2.11, -3.52, -1.05, -3.92,
        -3.03, -1.58, -1.57, -1.49, -1.62, -1.67, -1.96, -3.05, -2.99, -2.78,
    ],
    [  # T
        -2.32, -3.11, -1.80, -1.74, -4.28, -2.08, -2.42, -4.03, -1.31, -4.34,
        -3.51, -1.88, -1.90, -1.90, -1.90, -1.96, -2.12, -3.46, -3.22, -3.01,
    ],
    [  # V
        -4.04, -4.96, -2.48, -2.67, -6.29, -3.38, -3.58, -6.05, -2.49, -6.48,
        -5.32, -2.83, -3.32, -3.07, -3.07, -3.05, -3.46, -5.52, -5.18, -4.62,
    ],
    [  # W
        -3.82, -4.95, -2.84, -2.99, -6.16, -3.42, -3.98, -5.78, -2.69, -6.14,
        -5.55, -3.07, -3.73, -3.11, -3.41, -2.99, -3.22, -5.18, -5.06, -4.66,
    ],
    [  # Y
        -3.36, -4.16, -2.76, -2.79, -5.66, -3.01, -3.52, -5.25, -2.60, -5.67,
        -4.91, -2.76, -3.19, -2.97, -3.16, -2.78, -3.01, -4.62, -4.66, -4.17,
    ],
], dtype=np.float64)

# Betancourt-Thirumalai (1999) solvent-referenced centering (zero mean baseline for Thr-Thr)
MIYAZAWA_JERNIGAN: np.ndarray = _MJ_RAW - np.mean(_MJ_RAW)

# Standard genetic code (DNA codons -> single-letter AA or '*')
CODON_TABLE: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

AA_TO_CODONS: dict[str, list[str]] = {aa: [] for aa in AMINO_ACIDS}
for _codon, _aa in CODON_TABLE.items():
    if _aa != "*":
        AA_TO_CODONS[_aa].append(_codon)

# Human relative synonymous codon usage weights (normalized per AA for mRNA CAI)
HUMAN_CODON_USAGE: dict[str, float] = {
    "TTT": 0.45, "TTC": 0.55, "TTA": 0.07, "TTG": 0.13,
    "TCT": 0.18, "TCC": 0.22, "TCA": 0.15, "TCG": 0.06,
    "TAT": 0.43, "TAC": 0.57, "TGT": 0.45, "TGC": 0.55,
    "TGG": 1.00, "CTT": 0.13, "CTC": 0.20, "CTA": 0.07,
    "CTG": 0.41, "CCT": 0.28, "CCC": 0.33, "CCA": 0.27,
    "CCG": 0.11, "CAT": 0.41, "CAC": 0.59, "CAA": 0.25,
    "CAG": 0.75, "CGT": 0.08, "CGC": 0.19, "CGA": 0.11,
    "CGG": 0.21, "ATT": 0.36, "ATC": 0.48, "ATA": 0.16,
    "ATG": 1.00, "ACT": 0.24, "ACC": 0.36, "ACA": 0.28,
    "ACG": 0.12, "AAT": 0.46, "AAC": 0.54, "AAA": 0.42,
    "AAG": 0.58, "AGT": 0.15, "AGC": 0.24, "AGA": 0.20,
    "AGG": 0.20, "GTT": 0.18, "GTC": 0.24, "GTA": 0.11,
    "GTG": 0.47, "GCT": 0.26, "GCC": 0.40, "GCA": 0.23,
    "GCG": 0.11, "GAT": 0.46, "GAC": 0.54, "GAA": 0.42,
    "GAG": 0.58, "GGT": 0.16, "GGC": 0.34, "GGA": 0.25,
    "GGG": 0.25,
}

# Optimal human codon per amino acid (used in mRNA vaccine design)
OPTIMAL_HUMAN_CODON: dict[str, str] = {
    aa: max(codons, key=lambda c: HUMAN_CODON_USAGE[c])
    for aa, codons in AA_TO_CODONS.items()
}

# ---------------------------------------------------------------------------
# Curated functional human TCR-beta germline genes (CDR3 flanking ends)
# ---------------------------------------------------------------------------
# Each TRBV entry: (name, 3'_nt_end_including_C104, cdr1_aa, cdr2_aa, prior_prob)
TRBV_GERMLINE: tuple[tuple[str, str, str, str, float], ...] = (
    ("TRBV2*01",    "TGTGCCAGCAGCGAA", "SNHLY",  "FYNNEI", 0.065),
    ("TRBV3-1*01",  "TGTGCCAGCAGCCAA", "LGHDT",  "YNNKEL", 0.055),
    ("TRBV4-1*01",  "TGCGCCAGCAGCCAA", "MGHRA",  "YSYEKL", 0.050),
    ("TRBV5-1*01",  "TGCGCCAGCAGCTTG", "SGHRS",  "YFSETQ", 0.095),
    ("TRBV6-5*01",  "TGTGCCAGCAGTTAC", "MNHEY",  "SVGAGI", 0.105),
    ("TRBV7-2*01",  "TGTGCCAGCAGCTTA", "SGHTA",  "FQGNSA", 0.090),
    ("TRBV7-9*01",  "TGTGCCAGCAGCTTA", "SEHNR",  "FQNEAQ", 0.085),
    ("TRBV9*01",    "TGTGCCAGCAGCGTA", "SGDLS",  "YYNGEE", 0.070),
    ("TRBV11-2*01", "TGTGCCAGCAGCTTA", "SGHAT",  "FQNNGV", 0.060),
    ("TRBV12-3*01", "TGTGCCAGCAGTTTA", "SGHNS",  "FNNNVP", 0.080),
    ("TRBV19*01",   "TGTGCCAGTAGTATA", "LNHDA",  "SQIVND", 0.075),
    ("TRBV20-1*01", "TGCAGTGCTAGAGAT", "DFQATT", "SNEGSKA", 0.090),
    ("TRBV28*01",   "TGTGCCAGCAGTTTA", "MDHEN",  "SYDVKM", 0.080),
)

# Each TRBD entry: (name, nt_sequence, prior_prob)
TRBD_GERMLINE: tuple[tuple[str, str, float], ...] = (
    ("TRBD1*01", "GGGACAGGGGGC",   0.52),
    ("TRBD2*01", "GGGACTAGCGGGGG", 0.48),
)

# Each TRBJ entry: (name, 5'_nt_start_through_F118, prior_prob)
TRBJ_GERMLINE: tuple[tuple[str, str, float], ...] = (
    ("TRBJ1-1*01", "TGAACACTGAAGCTTTCTTT", 0.095),
    ("TRBJ1-2*01", "CTAACTATGGCTACACCTTC", 0.100),
    ("TRBJ1-5*01", "TAGCAATCAGCCCCAGCATTTT", 0.075),
    ("TRBJ1-6*01", "TTCCTATAATTCACCCCTCCACTTT", 0.065),
    ("TRBJ2-1*01", "CTCCTACAATGAGCAGTTCTTC", 0.165),
    ("TRBJ2-2*01", "AACACCGGGGAGCTGTTTTTT", 0.090),
    ("TRBJ2-3*01", "AGCACAGATACGCAGTATTTT", 0.120),
    ("TRBJ2-5*01", "CCAAGAGACCCAGTACTTC", 0.100),
    ("TRBJ2-7*01", "CTCCTACGAGCAGTACTTC", 0.190),
)

# Dinucleotide Markov transition matrices (rows=prev nt ACGT, cols=next nt ACGT)
# Reflecting TdT G/C insertion bias in TCRB N1 (V-D, 5'->3') and N2 (D-J, 3'->5')
N_INSERT_MARKOV_VD: np.ndarray = np.array([
    [0.22, 0.24, 0.34, 0.20],  # from A
    [0.21, 0.27, 0.33, 0.19],  # from C
    [0.20, 0.26, 0.36, 0.18],  # from G
    [0.21, 0.25, 0.34, 0.20],  # from T
], dtype=np.float64)

N_INSERT_MARKOV_DJ: np.ndarray = np.array([
    [0.20, 0.32, 0.26, 0.22],  # from A
    [0.19, 0.35, 0.26, 0.20],  # from C
    [0.21, 0.33, 0.27, 0.19],  # from G
    [0.20, 0.31, 0.27, 0.22],  # from T
], dtype=np.float64)

# Initial nucleotide distribution at TdT start
N_INSERT_INIT_VD: np.ndarray = np.array([0.21, 0.25, 0.35, 0.19], dtype=np.float64)
N_INSERT_INIT_DJ: np.ndarray = np.array([0.20, 0.33, 0.27, 0.20], dtype=np.float64)

# Deletion length priors (0..MAX_DEL) for V3', D5', D3', J5'
VDJ_DEL_V_PROBS: np.ndarray = np.array([0.16, 0.18, 0.17, 0.14, 0.11, 0.09, 0.06, 0.05, 0.04])
VDJ_DEL_D5_PROBS: np.ndarray = np.array([0.14, 0.18, 0.16, 0.15, 0.12, 0.10, 0.08, 0.07])
VDJ_DEL_D3_PROBS: np.ndarray = np.array([0.14, 0.17, 0.16, 0.14, 0.12, 0.10, 0.09, 0.08])
VDJ_DEL_J_PROBS: np.ndarray = np.array([0.15, 0.17, 0.16, 0.14, 0.12, 0.09, 0.07, 0.05, 0.05])

# N-insertion length priors (0..MAX_INS)
VDJ_INS_VD_PROBS: np.ndarray = np.array([0.09, 0.12, 0.16, 0.18, 0.15, 0.12, 0.08, 0.05, 0.03, 0.02])
VDJ_INS_DJ_PROBS: np.ndarray = np.array([0.10, 0.14, 0.17, 0.18, 0.14, 0.11, 0.07, 0.05, 0.02, 0.02])

# Somatic hypermutation (SHM) nucleotide motif sets (for BCR/affinity-maturation lineage)
SHM_HOTSPOT_WRCY: tuple[str, ...] = ("AACA", "AACT", "AGCA", "AGCT", "TACA", "TACT", "TGCA", "TGCT")
SHM_HOTSPOT_RGYW: tuple[str, ...] = ("AGTA", "AGTT", "AGCA", "AGCT", "GGTA", "GGTT", "GGCA", "GGCT")
SHM_COLDSPOT_SYC: tuple[str, ...] = ("CCC", "CCT", "CGC", "CGT", "GCC", "GCT", "GGC", "GGT")
SHM_COLDSPOT_GRS: tuple[str, ...] = ("GAC", "GAG", "GGC", "GGG", "GTC", "GTG", "GAA")

# ---------------------------------------------------------------------------
# Antigen processing: 20S constitutive / i20S immunoproteasome & TAP1/TAP2
# ---------------------------------------------------------------------------
# Position-specific cleavage log-odds contributions for window P4..P2' around scissile bond
# Index 0=P4, 1=P3, 2=P2, 3=P1 (C-terminal residue of generated peptide), 4=P1', 5=P2'
PROTEASOME_20S_P1: dict[str, float] = {
    "A": 0.15, "C": -0.25, "D": -0.35, "E": 0.25, "F": 0.95,
    "G": -0.80, "H": 0.10, "I": 0.35, "K": 0.45, "L": 1.15,
    "M": 0.65, "N": -0.45, "P": -1.40, "Q": -0.10, "R": 0.55,
    "S": -0.35, "T": -0.20, "V": 0.50, "W": 0.60, "Y": 0.85,
}
PROTEASOME_I20S_P1: dict[str, float] = {
    "A": 0.10, "C": -0.20, "D": -1.10, "E": -0.95, "F": 1.35,
    "G": -0.90, "H": 0.20, "I": 0.45, "K": 0.80, "L": 1.30,
    "M": 0.85, "N": -0.50, "P": -1.60, "Q": -0.15, "R": 0.90,
    "S": -0.45, "T": -0.25, "V": 0.65, "W": 1.25, "Y": 1.30,
}
PROTEASOME_P1_PRIME: dict[str, float] = {
    "A": 0.45, "C": -0.15, "D": -0.30, "E": -0.25, "F": 0.20,
    "G": 0.35, "H": -0.10, "I": 0.10, "K": 0.15, "L": 0.15,
    "M": 0.10, "N": 0.05, "P": -1.25, "Q": 0.00, "R": 0.10,
    "S": 0.40, "T": 0.20, "V": 0.10, "W": -0.15, "Y": 0.05,
}
PROTEASOME_P2: dict[str, float] = {
    "A": 0.15, "C": -0.10, "D": -0.35, "E": -0.25, "F": -0.10,
    "G": -0.20, "H": -0.10, "I": 0.05, "K": -0.20, "L": 0.35,
    "M": 0.10, "N": -0.20, "P": -0.55, "Q": -0.15, "R": -0.15,
    "S": -0.10, "T": -0.05, "V": 0.25, "W": -0.25, "Y": -0.10,
}
PROTEASOME_P3: dict[str, float] = {
    "A": 0.10, "C": -0.05, "D": -0.20, "E": -0.10, "F": 0.05,
    "G": -0.15, "H": 0.05, "I": 0.15, "K": 0.10, "L": 0.20,
    "M": 0.05, "N": -0.10, "P": -0.35, "Q": -0.05, "R": 0.10,
    "S": 0.05, "T": 0.05, "V": 0.15, "W": 0.00, "Y": 0.05,
}

# TAP1/TAP2 binding free energy contributions (kcal/mol; negative = stronger transport)
# Adapted from Peters et al. (2003) consensus motif: N1-N3 + C-omega
TAP_DG_N1: dict[str, float] = {
    "A": 0.05, "C": 0.20, "D": 1.15, "E": 0.95, "F": -0.45,
    "G": 0.55, "H": -0.20, "I": -0.30, "K": -0.65, "L": -0.40,
    "M": -0.35, "N": 0.10, "P": 0.65, "Q": 0.15, "R": -0.75,
    "S": 0.10, "T": 0.05, "V": -0.25, "W": -0.35, "Y": -0.40,
}
TAP_DG_N2: dict[str, float] = {
    "A": -0.10, "C": 0.25, "D": 0.85, "E": 0.65, "F": -0.35,
    "G": 0.40, "H": 0.05, "I": -0.25, "K": -0.55, "L": -0.25,
    "M": -0.20, "N": 0.15, "P": 1.65, "Q": 0.05, "R": -0.60,
    "S": 0.10, "T": 0.00, "V": -0.30, "W": -0.25, "Y": -0.35,
}
TAP_DG_N3: dict[str, float] = {
    "A": 0.00, "C": 0.15, "D": 0.45, "E": 0.35, "F": -0.75,
    "G": 0.30, "H": -0.25, "I": -0.20, "K": -0.20, "L": -0.45,
    "M": -0.30, "N": 0.10, "P": 0.45, "Q": 0.10, "R": -0.25,
    "S": 0.15, "T": 0.05, "V": -0.15, "W": -0.70, "Y": -0.80,
}
TAP_DG_CMEGA: dict[str, float] = {
    "A": 0.35, "C": 0.55, "D": 1.65, "E": 1.50, "F": -1.45,
    "G": 1.25, "H": -0.15, "I": -0.70, "K": -0.85, "L": -1.25,
    "M": -0.95, "N": 0.90, "P": 1.35, "Q": 0.50, "R": -1.10,
    "S": 0.95, "T": 0.55, "V": -0.60, "W": -1.35, "Y": -1.40,
}

# ---------------------------------------------------------------------------
# Curated HLA Class I allele pocket pseudo-sequences (12 key contact residues)
# and biophysical anchor preference profiles (kcal/mol shift, negative = favorable)
# ---------------------------------------------------------------------------
HLA_ALLELE_SPECS: dict[str, dict[str, object]] = {
    "HLA-A*02:01": {
        "supertype": "A02",
        "pseudo_seq": "YFAMYGEKVAHT",
        "anchors": {
            1: {
                "L": -2.6, "M": -2.4, "I": -1.7, "V": -1.5, "Q": -1.0,
                "T": -0.6, "D": 1.8, "E": 1.7, "P": 2.1,
            },
            -1: {
                "V": -2.5, "L": -2.4, "I": -1.9, "A": -1.1, "M": -1.0,
                "T": -0.5, "D": 1.9, "E": 1.8, "K": 1.6, "R": 1.7,
            },
            0: {"F": -0.6, "Y": -0.5, "W": -0.4, "K": -0.4, "R": -0.3, "L": -0.3},
        },
        "background_bias": -4.6,
    },
    "HLA-A*01:01": {
        "supertype": "A01",
        "pseudo_seq": "YFAMYQENMAHT",
        "anchors": {
            1: {"T": -2.0, "S": -1.8, "M": -1.2, "L": -0.9, "V": -0.7, "K": 1.4, "R": 1.5, "P": 1.8},
            2: {"D": -2.3, "E": -2.1, "S": -0.7, "K": 1.5, "R": 1.6},
            -1: {"Y": -3.1, "F": -1.7, "W": -1.0, "L": -0.3, "K": 1.8, "R": 1.7, "D": 1.9},
        },
        "background_bias": -4.2,
    },
    "HLA-A*03:01": {
        "supertype": "A03",
        "pseudo_seq": "YFAMYQENVAQT",
        "anchors": {
            1: {
                "L": -2.1, "V": -1.9, "M": -1.8, "I": -1.6, "T": -1.3,
                "S": -0.9, "D": 1.8, "E": 1.7, "P": 2.0,
            },
            -1: {"K": -3.0, "R": -2.6, "Y": -1.3, "F": -0.7, "D": 2.1, "E": 2.0, "P": 1.8},
            0: {"K": -0.5, "R": -0.4, "A": -0.3, "S": -0.2},
        },
        "background_bias": -4.4,
    },
    "HLA-A*11:01": {
        "supertype": "A03",
        "pseudo_seq": "YYAMYQENVAQT",
        "anchors": {
            1: {
                "V": -2.1, "T": -1.9, "I": -1.8, "L": -1.6, "S": -1.3,
                "M": -1.2, "D": 1.7, "E": 1.6, "P": 1.9,
            },
            -1: {"K": -3.1, "R": -2.5, "H": -0.7, "D": 2.1, "E": 1.9, "L": 0.4},
            0: {"S": -0.4, "T": -0.3, "A": -0.3, "V": -0.3},
        },
        "background_bias": -4.5,
    },
    "HLA-A*24:02": {
        "supertype": "A24",
        "pseudo_seq": "YSAMYEEKVAHT",
        "anchors": {
            1: {"Y": -3.0, "F": -2.6, "W": -1.9, "M": -1.0, "D": 1.8, "E": 1.7, "K": 1.5},
            -1: {"F": -2.7, "L": -2.4, "I": -2.1, "W": -1.6, "Y": -1.0, "D": 1.9, "K": 1.7},
            0: {"K": -0.4, "R": -0.4, "S": -0.3, "N": -0.2},
        },
        "background_bias": -4.3,
    },
    "HLA-B*07:02": {
        "supertype": "B07",
        "pseudo_seq": "YYSEYRNIYAQT",
        "anchors": {
            1: {"P": -3.2, "A": -1.1, "S": -0.5, "D": 1.8, "E": 1.7, "K": 1.5, "R": 1.6},
            -1: {"L": -2.5, "M": -2.1, "F": -1.4, "V": -1.3, "I": -1.1, "D": 1.9, "E": 1.9, "K": 1.6},
            0: {"R": -0.9, "K": -0.7, "A": -0.4, "S": -0.3},
        },
        "background_bias": -4.5,
    },
    "HLA-B*08:01": {
        "supertype": "B08",
        "pseudo_seq": "YDSEYRNIFTNT",
        "anchors": {
            2: {"K": -2.3, "R": -2.2, "L": -0.6, "D": 1.7, "E": 1.6},
            4: {"K": -2.5, "R": -2.3, "H": -0.8, "D": 1.6, "E": 1.5},
            -1: {"L": -2.4, "V": -1.9, "I": -1.5, "M": -1.4, "D": 1.8, "K": 1.5},
            0: {"D": -0.4, "E": -0.4, "F": -0.3, "L": -0.3},
        },
        "background_bias": -4.3,
    },
    "HLA-B*35:01": {
        "supertype": "B07",
        "pseudo_seq": "YYATYRNIFTNT",
        "anchors": {
            1: {"P": -3.0, "A": -1.0, "V": -0.5, "D": 1.7, "E": 1.6, "K": 1.4},
            -1: {"Y": -2.7, "F": -2.2, "M": -1.9, "L": -1.6, "W": -1.3, "D": 1.9, "K": 1.6},
            0: {"S": -0.4, "A": -0.3, "K": -0.3, "P": -0.3},
        },
        "background_bias": -4.4,
    },
    "HLA-B*44:02": {
        "supertype": "B44",
        "pseudo_seq": "YYTKYREISTNT",
        "anchors": {
            1: {"E": -3.3, "D": -1.5, "Q": -0.5, "K": 1.9, "R": 1.8, "P": 1.7},
            -1: {"Y": -2.6, "F": -2.5, "W": -2.2, "L": -1.2, "D": 1.8, "E": 1.7, "K": 1.6},
            0: {"A": -0.4, "E": -0.4, "K": -0.3, "S": -0.3},
        },
        "background_bias": -4.2,
    },
    "HLA-C*07:02": {
        "supertype": "C07",
        "pseudo_seq": "YDSGYRENYALT",
        "anchors": {
            1: {"R": -2.2, "Y": -2.0, "H": -1.1, "F": -1.0, "D": 1.8, "E": 1.7},
            -1: {"L": -2.4, "Y": -2.1, "F": -1.8, "M": -1.3, "K": 1.4, "D": 1.7},
            0: {"V": -0.4, "R": -0.4, "Y": -0.3, "I": -0.3},
        },
        "background_bias": -4.1,
    },
}

# Curated reference foreign microbial/viral T-cell epitopes (IEDB-style homology panel)
FOREIGN_EPITOPE_PANEL: tuple[tuple[str, str], ...] = (
    ("GILGFVFTL", "Influenza-M1"),
    ("NLVPMVATV", "HCMV-pp65"),
    ("GLCTLVAML", "EBV-BMLF1"),
    ("CLGGLLTMV", "EBV-LMP2"),
    ("FMYSDFHFI", "Influenza-PA"),
    ("YLQPRTFLL", "SARS-CoV-2-S"),
    ("KLPDDFTGCV", "SARS-CoV-2-RBD"),
    ("SLYNTVATL", "HIV-Gag"),
    ("ILKEPVHGV", "HIV-RT"),
    ("LLWNGPMAV", "YFV-NS4B"),
    ("CINGVCWTV", "HCV-NS3"),
    ("KLVALGINAV", "HCV-NS3"),
    ("FLPSDFFPSV", "HBV-Core"),
    ("VTEHDTLLY", "HCMV-pp50"),
    ("YSEHPTFTSQY", "HCMV-pp65"),
    ("RAKFKQLL", "EBV-BZLF1"),
    ("FLRGRAYGL", "EBV-EBNA3A"),
    ("RPPIFIRRL", "EBV-EBNA3A"),
    ("SPRWYFYYL", "SARS-CoV-2-N"),
    ("TPRVTGGGAM", "HCMV-pp65"),
    ("IPYTSALEL", "HPV16-E6"),
    ("YMLDLQPETT", "HPV16-E7"),
    ("KASEKIFYV", "Adenovirus-hexon"),
    ("SLLMWITQC", "Pathogen-mimic-1"),
    ("ELAGIGILTV", "Pathogen-mimic-2"),
    ("RLRAEAQVK", "EBV-EBNA3A"),
    ("KRWIILGLNK", "HIV-Gag"),
    ("QYIKWPWYI", "SARS-CoV-2-S"),
    ("LPFDKSTIM", "EBV-LMP1"),
    ("EAAGIGILTV", "Cross-reactive-ref"),
)

# Representative self-proteome background peptides (thymic central-tolerance reference)
SELF_PROTEOME_PANEL: tuple[tuple[str, str], ...] = (
    ("ALGGLLAAV", "ACTB"),
    ("VLDSGDGVT", "ACTB"),
    ("LLGPEVAGL", "GAPDH"),
    ("KLVSWYDNE", "GAPDH"),
    ("VLQELNVTV", "ALB"),
    ("KLKECCEKP", "ALB"),
    ("YLLPAIVHI", "DDX5"),
    ("SLQELVSQL", "TUBA1A"),
    ("GLAPAVVLL", "EEF1A1"),
    ("ILVDNGSGK", "ACTA1"),
    ("FLSGGTTMY", "ACTG1"),
    ("KLADSVLKV", "HSPA8"),
    ("TLGPVDGRL", "NPM1"),
    ("VLAAGVAAV", "HNRNPC"),
    ("ALSDHHIYL", "ALDOA"),
    ("RLAALGGLL", "LMNA"),
    ("KPVSGNGLV", "RPS6"),
    ("SVDGQPVEL", "HSP90AA1"),
    ("YLDESKAVL", "ENO1"),
    ("EILQRLVKL", "VCP"),
    ("TPDTVKVAL", "PGK1"),
    ("RPDVAKLML", "PKM"),
    ("FLLGAAVVL", "CD74"),
    ("QLLKEEKEL", "MYH9"),
)

# Standard vaccine linkers (flexible / proteasomal cleavage-promoting spacers)
VACCINE_LINKERS: dict[str, str] = {
    "AAY": "AAY",
    "GGSGGS": "GGSGGS",
    "GPGPG": "GPGPG",
    "KK": "KK",
    "NONE": "",
}
