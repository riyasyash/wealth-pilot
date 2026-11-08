# Fair Lending and Non-Discrimination Standard

# SECTION 400: FAIR LENDING AND ANTI-DISCRIMINATION POLICY

## 4.1 Purpose and Scope
This section establishes the mandatory fair lending standards for Ashva Capital. Compliance with this policy is a condition of underwriting authority. Underwriters, automated decision engines, and risk models are strictly bound by the prohibitions and testing requirements detailed herein.

## 4.2 Prohibited Protected Attributes
Underwriters and algorithmic credit scoring models operated by Ashva Capital shall not consider, collect, or record the following protected attributes in any credit evaluation, pricing decision, credit limit assignment, or collection workflow:
1. Religion or religious denomination;
2. Caste, lineage, or tribal affiliation;
3. Gender, gender identity, or sexual orientation;
4. Marital status or familial obligations;
5. Age (except where a statutory minimum age of majority of 18 years is required to enter a binding contract);
6. Physical or mental disability;
7. Region of origin, birthplace, or nationality.

## 4.3 Prohibited Proxy Variables
To prevent indirect discrimination, the use of variables that serve as functional proxies for the protected attributes listed in Section 4.2 is strictly prohibited. The following data points are classified as prohibited proxies and shall be excised from all underwriting datasets and model feature stores:
1. Postal code or PIN code alone (unless paired with granular property-level asset valuation data approved by the Risk Committee);
2. Applicant first name and surname linguistic markers;
3. Specific institution of primary, secondary, or tertiary education attended;
4. Language or dialect used in the credit application interface or correspondence.

## 4.4 Disparate-Impact Testing Requirements
1. **Cadence:** The Chief Risk Officer and the Head of Data Science shall conduct formal disparate-impact testing on all active credit scoring models and underwriting rule sets on a strict quarterly basis, no later than the 15th calendar day following the end of each fiscal quarter.
2. **Thresholds:** A model or policy rule shall be deemed to generate an unlawful disparate impact if the selection rate for any protected class is less than 80% of the selection rate for the highest-performing demographic group (the Four-Fifths Rule).
3. **Remediation:** Any model failing the quarterly disparate-impact test must be quarantined within 48 hours, and its deployment authority is automatically revoked until recalibrated by the Model Risk Management team and re-approved by the Fair Lending Committee chaired by Chief Credit Officer Marcus Vance.

## 4.5 Void Rationale and Re-Run Protocol
1. **Void Status:** Any credit decision rationale, underwriting memo, or automated log entry that explicitly references, alludes to, or incorporates any protected attribute (Section 4.2) or prohibited proxy (Section 4.3) is legally and operationally void *ab initio*.
2. **Mandatory Re-Run:** Upon identification of a void rationale by an internal auditor, quality assurance officer, or automated compliance monitor, the underwriting file must be locked within two (2) business hours. The applicant's file must be completely purged of the offending data point and re-run through a sanitized underwriting pipeline by a secondary, independent underwriter within 24 hours of discovery.

## 4.6 Adverse-Action Notice Requirements
1. **Timing:** If a credit application is denied, or if counter-terms are offered that are less favorable than those requested, an Adverse-Action Notice must be dispatched to the applicant within five (5) business days of the final decision.
2. **Content:** The notice must explicitly state the primary substantive reasons for the adverse action, drawn directly from the automated decision engine's scorecard codes. Under no circumstances shall an adverse-action notice cite a prohibited attribute, a prohibited proxy, or a subjective assessment of character.
3. **Record Retention:** A copy of every Adverse-Action Notice, alongside the complete unmasked underwriting data file, must be archived in the Ashva Capital Compliance Repository for a mandatory minimum retention period of seven (7) years from the date of issuance.
