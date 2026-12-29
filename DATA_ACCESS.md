# Data access and analytical metadata

Source: UK Data Service study 6614, Understanding Society, 22nd edition, December 2026, DOI https://doi.org/10.5255/UKDA-SN-6614-23. Obtain the Stata edition through https://datacatalogue.ukdataservice.ac.uk/studies/study/6614 using the service's registration and End User Licence access process. This repository does not grant access to the microdata or permission to redistribute them. The source ZIP must also contain its wave questionnaires for the preparation scripts' wording checks.

## Source files

The study release contains waves 1–16. This analysis uses waves 3, 5, 7, 9, 11 and 13, whose variable prefixes are `c`, `e`, `g`, `i`, `k`, `m`. The preparation reads `*_indresp.dta`, `*_indall.dta`, `*_egoalt.dta`, and `xwaveid.dta` from the `ukhls` directory inside the ZIP. Wave questionnaire PDFs supply the harmonisation checks and remain in the private execution directory.

## Variables

| Purpose | Source variables | Use |
|---|---|---|
| Linking | `pidp`, `hidp`, `ppid`, `apidp`, `relationship_dv` | Reciprocal, same-household adult partner links, checked against spouse/cohabiting/civil-partner relationships |
| Demographics | `age_dv`, `sex_dv`, `intdaty_dv`, `intdatm_dv` | Age spline, recorded sex, observation period |
| Parental presence | `lvrel1`, `lvrel2`, `lvrel9`, `lvrel10` | Mother, father, step-parent or adoptive parent living outside the household. Binary presence indicator |
| Kin counts | `lvrel3`, `lvrel4`, `lvrel5`, `nrels3`, `nrels4`, `nrels5` | Non-residential children, siblings and grandchildren; validated absence zero, negative missing codes not zero |
| Care participation | `aidxhh` | Regular unpaid service/help to a sick, disabled or elderly person outside household |
| Recipients | `naidxhh`, `aidhu1`, `aidhu2` | Count and first two recipient relationship categories; code 1 parent/in-law and code 5 friend/neighbour |
| Design | `psu`, `strata`, `m_indinub_lw` | Wave-13 longitudinal adult interview weight and complete available PSU/stratum frame |

Selected non-residential count measures include step/adoptive relationships according to questionnaire wording; half-sibling wording differs in the earliest wave. They do not enumerate every kin category. Full operational rules are in `manuscript/code/kinship/01_prepare.py` and `bernoulli/code/data_model.py`.

## Analytical domains

- Balanced kinship cohort: 12,002 people, 72,012 person-wave records across six waves.
- Waves 5–13 before excluding care-item missingness: 60,010 records.
- Usable any-care response before classifying recipients: 59,975 records after excluding 35 unknown care responses.
- All three full-sample models: 59,645 records from 12,002 people, after excluding another 330 records with incomplete/unspecified recipient classification.
- Parental/in-law outcome: 4,928 events from 2,398 people; 32 same-sex-partnered people with events.
- Friend/neighbour outcome: 1,622 events from 1,070 people; ten same-sex-partnered people with events.
- Recipient models include 132 people observed in same-sex partnerships. Group membership can change; distinct-person group counts are not mutually exclusive.
- Full design frame: 10,952 PSUs in 1,966 strata; no singleton strata.

The cohort is selected for complete kinship histories, valid partnership classification and positive final-wave longitudinal weight. It is not a sequence of representative UK cross-sections. Final-wave weights do not remove all complete-case selection. A relationship absent from the first two recipients is not necessarily absent from the complete care network.

## Comparing the two parental measures

The unprefixed respondent identifier is pidp. A ppid of −8 denotes no linked co-resident partner. Unresolved links are excluded. For a partner classification, require reciprocal within-household identifiers, adult ages, valid sex codes and a compatible ego-alter relationship. For matched respondents also require an eligible interview for the partner in the same wave, with the same PSU and stratum. The respondent-only indicator uses the respondent’s own parents. The expanded indicator takes the maximum of the two reports for matched interviews and keeps the original report for interviews without a linked partner.

The full sample has 41,870 partnered interviews. Of these, 24,064 records form 12,032 reciprocal couple-waves for 2,456 couples. The main comparison adds 17,775 interviews without a linked partner, giving 41,839 interviews from 9,156 people. It excludes 17,806 interviews with a partner but without a usable partner interview. The sample has 5,470 reports of any care, including 3,277 parental or in-law reports and 1,274 friend or neighbour reports.

Classify non-carers as zero on all outcomes. For carers require a positive recipient count, a first category in 1 through 6 and a second category in 1 through 6 whenever the count exceeds one. Code 97 is unspecified. Codes 1 and 5 among either of the first two classify the two target outcomes. The groups may overlap. No inference about additional recipients is made. The age spline knots are 20, 35, 50, 65 and 85. Recorded sex uses the survey code 2 for female. Wave 5 and a linked different-sex partner are the reference categories.

## Derived indicators

`S` is the sibling–child–grandchild subtotal. Model covariates are `log(1+S)`, descendant fraction, three-category entropy and total-variation composition change between adjacent selected waves, plus current-zero, previous-zero and both-positive flags. Parental presence is separate. No four-category total adds the parental probability to relative counts. Full verticalisation and intergenerational balance are not identified by these measurements.

The same-sex/different-sex classification uses partners' recorded sex, not sexual identity or gender identity. No-linked-partner records are not automatically single or without family. Friends/neighbours are not automatically chosen family.
