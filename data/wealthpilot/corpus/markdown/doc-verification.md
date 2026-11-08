# Document Verification and Fraud Screening Procedure

# ASHVA CAPITAL INTERNAL CREDIT POLICY MANUAL
**Document: SOP-CR-402**  
**Subject:** SME Document Verification and Fraud Hold Procedure  
**Effective Date:** 14 January 2025  
**Applies To:** All Credit Underwriters, Risk Operations, and Fraud Investigation Unit (FIU) personnel  
**Owner:** Chief Credit Officer  

---

## 1. PURPOSE AND SCOPE

1.1 This Standard Operating Procedure (SOP) defines the mandatory document collection, verification protocols, revenue reconciliation tolerances, and escalation pathways for all Small and Medium Enterprise (SME) credit applications processed through the Ashva Capital digital lending platform.

1.2 Compliance with this policy is mandatory for all underwriting personnel. Deviations without documented approval from the Chief Credit Officer or Head of Risk Operations constitute a critical policy breach.

---

## 2. MANDATORY DOCUMENT SET FOR SME APPLICATIONS

2.1 Every SME credit application must include the following unedited electronic documents before the file can advance to automated verification:

*   **2.1.1 Entity Identification:** Certificate of Incorporation, current Trade License, and Memorandum and Articles of Association (or equivalent constitutional documents).
*   **2.1.2 Tax Compliance:** Goods and Services Tax (GST) returns for the preceding twelve (12) consecutive months, filed via the national portal.
*   **2.1.3 Banking Records:** Electronic bank statements in native PDF format for the primary operating account(s) covering the preceding twelve (12) consecutive months. Scanned paper statements or password-locked files without prior exception approval from the Underwriting Manager are strictly prohibited.
*   **2.1.4 Financial Statements:** Audited financial statements (Balance Sheet, Profit and Loss Statement, and Cash Flow Statement) for the last two (2) financial years, bearing the stamp and Membership Identification Number of a certified practicing accountant.
*   **2.1.5 Ownership & Governance:** Valid government-issued photo identification and permanent residential address proof for all ultimate beneficial owners holding twenty-five percent (25%) or more equity stake.

---

## 3. VERIFICATION PROTOCOLS BY DOCUMENT TYPE

### 3.1 Bank Statements
3.1.1 Underwriters must run all submitted bank statements through the Ashva Analytics Engine to extract cash flows, average monthly balances, and return-item frequencies.  
3.1.2 The underwriter must cross-reference statement opening and closing balances for continuity gaps. Any temporal gap exceeding three (3) business days requires written justification from the applicant within forty-eight (48) hours.  
3.1.3 Inflows from related-party accounts or known sister concerns exceeding fifteen percent (15%) of total monthly inflows must be isolated and subtracted from the operational turnover calculation.

### 3.2 GST Returns
3.2.1 Underwriters shall perform an automated programmatic API query against the national GST registry to pull Form GSTR-3B and Form GSTR-1 data for the matching twelve-month period.  
3.2.2 The declared taxable turnover in GSTR-3B must be reconciled against the bank statement total credit turnover. Total annual GST-declared turnover must not deviate from total operational bank inflows by more than fifteen percent (15%).

### 3.3 Audited Financials
3.3.1 Underwriters must verify the auditor's license number against the regional regulatory board registry.  
3.3.2 The net profit after tax (NPAT), EBITDA, and current ratio derived from the audited statements must be entered into the Ashva Credit Scoring Matrix (ACSM-v4).  
3.3.3 Any qualification in the auditor's report regarding going-concern status, inventory valuation disputes, or unrecorded tax liabilities results in an immediate downgrade of the internal risk rating by two (2) notches.

---

## 4. REVENUE RECONCILIATION AND TOLERANCE THRESHOLDS

4.1 The system shall compare the annual operating revenue declared by the applicant in the initial loan application form against the verified revenue derived from the triangulation of bank statements, GST filings, and audited financials.

4.2 **Acceptance Tolerance:** If the declared revenue is within ten percent (10%) of the verified revenue, the figure is accepted, and processing continues.

4.3 **Discrepancy Threshold (Review):** If the difference between declared and verified revenue exceeds ten percent (10%), the system shall automatically assign reason code **DOC_MISMATCH**, suspend automated underwriting, and route the application to a human credit reviewer.

4.4 **Fraud Hold Threshold:** If the difference between declared and verified revenue exceeds twenty-five percent (25%), the system shall assign reason code **FRAUD_HOLD**, immediately freeze the application file, revoke portal access for the submitting broker/borrower, and trigger an alert to the Fraud Investigation Unit.

---

## 5. FRAUD RED FLAGS

5.1 The presence of any two (2) of the following red flags shall mandate the application of reason code **FRAUD_HOLD**, regardless of revenue reconciliation outcomes:

*   **5.1.1 Metadata Alteration:** PDF properties of bank statements or tax filings show creation or modification dates within forty-eight (48) hours of submission, or software modification signatures belonging to image editing suites.
*   **5.1.2 Font Inconsistencies:** Visual discrepancy in font types, sizes, or line alignments within a single bank statement line item or numeric cell.
*   **5.1.3 Round-Tripping Indicators:** Consistent, identical transfer amounts moving out of the applicant's account to an intermediary entity and returning within the same business day to inflate end-of-month balances.
*   **5.1.4 Address Discrepancies:** The IP address geographic location from which the application was submitted originates outside the declared operational jurisdiction of the SME by more than five hundred (500) kilometers.
*   **5.1.5 Statutory Default:** Non-matching GST Identification Numbers (GSTIN) across consecutive filing periods, or validation failure against the national tax database.

---

## 6. ESCALATION PATH

6.1 **Level 1 – Underwriter Review:**  
When an application receives reason code **DOC_MISMATCH**, the assigned underwriter has five (5) business days to request clarifying documents (e.g., ledgers, customer invoices) via the secure borrower portal. If the applicant resolves the variance satisfactorily, the underwriter documents the rationale and routes the file to the Senior Underwriter for override approval.

6.2 **Level 2 – Fraud Investigation Unit (FIU):**  
When an application receives reason code **FRAUD_HOLD**, the file is instantly transferred to the FIU queue managed by Marcus Vance, Head of Financial Crimes. The FIU shall conduct a forensic review within three (3) business days.

6.3 **Level 3 – Credit Committee Adjudication:**  
If the FIU clears the file of fraud intent but confirms structural data falsification, the file escalates to the Regional Credit Committee (comprising Sarah Jenkins, Director of Risk; David O'Connor, Senior Credit Officer; and the Chief Credit Officer). A unanimous vote of two (2) members is required to decline the application permanently or permit a resubmission under restricted terms.

6.4 **Appeals:**  
Applicants flagged under **FRAUD_HOLD** and subsequently declined have no right of appeal within ninety (90) calendar days from the date of decline. Re-applications submitted prior to this window must be systematically rejected by the onboarding gateway.

---
*End of Policy Document SOP-CR-402*
