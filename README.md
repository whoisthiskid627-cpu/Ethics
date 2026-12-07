# DAT Ethics Calculator

A dependency-free, browser-based calculator for exploring the information-theoretic measures described in the pasted Diachronic Authorship Theory (DAT v2) text.

## Run locally

Open `index.html` in a modern browser. No build step or package installation is required.
An internet connection is needed to load MathJax from jsDelivr and typeset the equations.

## Inputs and interpretation

The calculator accepts comma-separated probability vectors and semicolon- or newline-separated matrices. Every row must sum to 1, use the same frame and outcome counts, and contain probabilities between 0 and 1.

It computes a simplified, single-locus version of:

- Discrete channel capacity for baseline and post-action channels using the Blahut-Arimoto iteration.
- Forward KL divergence and target entropy for each plausible frame, then the worst normalized foreclosure.
- Jensen-Shannon divergence between the actual and disclosed frame distributions.
- Genuine authorship and the DAT v2 regret expression.

The page includes an expandable plain-language guide to the calculator formulas and the additional equations in the DAT v2 source text. It explains each formula, its variables, DAT v2's rationale, and which equations the simplified calculator does not implement. A separate SENS section compares at least two actions using user-entered estimates for each score term, weights, hard filters, and thresholds. It performs the score arithmetic but does not measure or verify the underlying SENS terms.

The DAT v3 section presents provisional foundational obligations and prohibitions, a preliminary admissibility screen, conflict-resolution commitments, and adversarial cases for further testing. DAT v3 is a normative proposal and is not implemented by the DAT v2 calculator.

The calculator reports infinite or finite regret under the entered assumptions; it does not issue a DAT v2 permissibility verdict. DAT v2 requires comparisons among actions and depends on assumptions that its source text itself describes as unresolved. Results are decision support under the entered model, not authoritative moral judgments.

For foreclosure, each entered P row is treated as the only remaining feasible distribution for that frame. The complete theory's infimum over feasible sets, model-uncertainty aggregation, and multi-locus minimax/leximin action comparison are not implemented. The tool therefore illustrates selected DAT v2 calculations; it is not a complete implementation of the theory.
