# Internal Risk Grading and Pricing Grid

### ASHVA CAPITAL INTERNAL CREDIT POLICY MANUAL
**Document Ref:** ACPM-2024-V4  
**Section 4:** Risk Grading Methodology and Underwriting Parameters  
**Effective Date:** 01 November 2024  
**Author:** Chief Credit Officer  

---

#### 4.1 Risk Grading Architecture

1. **Hierarchy and Assignment.** The Ashva Capital underwriting system shall evaluate every credit application and assign an internal risk grade ranging from A1 (lowest risk) to D2 (highest risk). 

2. **Determination Rule.** An application shall be assigned the best risk grade for which it simultaneously satisfies both the minimum Debt Service Coverage Ratio (DSCR) and the minimum bureau score thresholds set forth in Table 4.1. Underwriters and automated decision engines shall not interpolate between grades.

#### Table 4.1: Risk Grading Matrix

| Risk Grade | Minimum DSCR | Minimum Bureau Score | Indicative Spread (bps over Base) | Indicative Interest Rate (Base = 9.50%) | Maximum Tenor (Months) | Minimum Collateral Coverage (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A1** | 2.00 | 750 | +150 bps | 11.00% | 84 | 0% |
| **A2** | 1.75 | 700 | +200 bps | 11.50% | 72 | 25% |
| **B1** | 1.50 | 650 | +275 bps | 12.25% | 60 | 50% |
| **B2** | 1.35 | 600 | +350 bps | 13.00% | 60 | 75% |
| **C1** | 1.25 | 550 | +450 bps | 14.00% | 48 | 100% |
| **C2** | 1.15 | 500 | +575 bps | 15.25% | 36 | 125% |
| **D1** | 1.00 | 450 | +725 bps | 16.75% | 24 | 150% |
| **D2** | < 1.00 | < 450 | +900 bps | 18.50% | 12 | 150% |

3. **Lending Base Rate Definition.** The lending base rate of Ashva Capital is fixed at 9.50 percent per annum. The indicative interest rate charged to the borrower shall be the sum of the base rate and the applicable risk grade spread.

---

#### 4.2 Tenor Restrictions and Exceptions

1. **Tenor Cap Enforcement.** The maximum loan tenor offered to a borrower shall not exceed the maximum tenor permitted by the assigned risk grade in Table 4.1, nor shall it exceed the maximum tenor permitted for the borrower’s industry sector under Section 9 of this manual, whichever threshold is shorter.

2. **Tenor Exception Trigger.** If a borrower requests a loan tenor that exceeds the applicable limit determined under Clause 4.2.1, the underwriting system shall apply reason code `TENOR_ABOVE_LIMIT` and route the file directly to a human credit reviewer. Automated approval is strictly prohibited when `TENOR_ABOVE_LIMIT` is flagged.

---

#### 4.3 Collateral Valuation and Coverage Rules

1. **Collateral Coverage Calculation.** Collateral cover is expressed as a mandatory percentage of the total approved loan amount. Valuations must be established in accordance with Ashva Capital Collateral Valuation Standards (Document CVS-12).

2. **Collateral Shortfall Trigger.** If the verified market value of the pledged collateral is less than the required percentage of the loan amount specified for the assigned risk grade in Table 4.1, the underwriting system shall apply reason code `COLLATERAL_SHORTFALL`.

3. **Routing of Deficiencies.** Any application flagged with `COLLATERAL_SHORTFALL` shall be stripped of auto-approval eligibility and routed to a human credit reviewer for exception processing or structural mitigation.

---

#### 4.4 Automated Approval Parameters

1. **Auto-Approval Eligibility by Grade.** Applications assigned risk grades A1, A2, B1, B2, and C1 are eligible for automated underwriting approval, provided the requested loan amount does not exceed 1,000,000 rupees (one million Indian Rupees), and no exception reason codes (`TENOR_ABOVE_LIMIT`, `COLLATERAL_SHORTFALL`) are present.

2. **Prohibition for Grades C2 and Below.** Risk grades C2, D1, and D2 are ineligible for automated approval under any circumstances, regardless of loan size. All applications falling into grades C2, D1, and D2 shall be routed to a designated human underwriter for manual review and sign-off.
