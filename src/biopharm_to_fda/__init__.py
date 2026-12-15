"""End-to-end automated oral biopharmaceutics, PBBM, and CMC regulatory pipeline.

Stages implemented:
1. BCS (ICH M9) and DCS (Butler-Dressman) classification + enabling formulation routing.
2. Dissolution QC automation: USP <711> S1/S2/S3, Moore-Flanner f1/f2 with all five
   FDA/EMA guardrails, BCa bootstrapped f2, and kinetic model fitting.
3. Level A / Multiple C / C / B IVIVC selector, Wagner-Nelson deconvolution, linear/non-linear
   correlation, convolution PK prediction, and FDA 1997 %PE internal/external audit.
4. Mechanistic multi-compartment GI-absorption PBBM + two-compartment PBPK ODE simulator
   (with optional PyTorch CUDA acceleration), exact mass-balance / ODE exposure auditing,
   Monte Carlo Virtual Bioequivalence (VBE) Safe Space mapping, and Biopharmaceutics
   Parameter Sensitivity Analysis (local OAT tornado + global LHS PRCC).
5. Module 3 eCTD CMC dossier auto-assembler, ICH M9 biowaiver checker, Q1/Q2 +/-5%
   excipient comparator, and FDA/EMA regulatory pathway router.

Scope note:
This open-source framework is designed for pharmaceutical R&D, biopharmaceutics modeling,
and education. Commercial GMP quality-control release decisions require validated software
under 21 CFR Part 11 and EU Annex 11 computerized system validation (CSV).
"""

__version__ = "1.1.0"
