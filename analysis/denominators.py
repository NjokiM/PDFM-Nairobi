#!/usr/bin/env python3
"""
denominators.py -- population denominators for the Nairobi burden estimates.

WHY THIS FILE EXISTS
--------------------
KDHS 2022 measures physical IPV only among WOMEN 15-49. The outcome is
therefore a count of women, and the population it multiplies must be the
women-15-49 population of each cell -- not the total population.

Stages 13 and 16 originally did `burden = prevalence * pop_total`, which
multiplies a women-only prevalence by men, children and the elderly: roughly
a 3.1x overstatement (total population is 1/0.3196 = 3.13x the women 15-49
population in Nairobi). Stage 16 then also duplicated the result into a
"men" column (rate_ipv_men = rate_ipv_women), doubling it again.

PROVENANCE OF THE SHARES
------------------------
Kenya 2019 Population and Housing Census, Volume III (Distribution of
Population by Age and Sex), Table 2.3 -- county distribution by single year
of age and sex. Retrieved from the openAFRICA mirror of the KNBS release:
    distribution-of-population-by-age-sex-county-and-sub-county-kenya-2019-census-volume-iii.csv
Nairobi City, sub-county "ALL", ages 15-49 summed:

    female 15-49 = 1,405,171
    male   15-49 = 1,362,609
    total        = 4,396,828   (Volume III total; Volume I prints 4,397,073
                                because intersex persons are not distributed
                                by age in Volume III -- a 245-person, 0.006%
                                difference)

    women 15-49 share = 1,405,171 / 4,396,828 = 0.3195874  (5 dp: 0.31959)
    men   15-49 share = 1,362,609 / 4,396,828 = 0.3099073  (5 dp: 0.30991)

These are NAIROBI-specific, not national. The national share is 0.2543
(12,094,679 / 47,564,296); using it would understate Nairobi's women 15-49
population by 20% because Nairobi's age structure is far more adult.

ASSUMPTIONS THAT REMAIN
-----------------------
* The census shares are applied uniformly within Nairobi. The 1 km grid does
  not carry age/sex structure, so no sub-county variation is modelled.
* Population is WorldPop total (all ages); multiplying by the census share
  gives an estimate of women 15-49 per cell, not a census count.
* KDHS physical IPV is not measured among men. Any male IPV figure is an
  assumption, never a measurement.
"""
from __future__ import annotations

# --- Kenya 2019 census, Volume III, Table 2.3 (Nairobi City, "ALL") --------
NAIROBI_CENSUS_FEMALE_15_49 = 1_405_171
NAIROBI_CENSUS_MALE_15_49 = 1_362_609
NAIROBI_CENSUS_TOTAL = 4_396_828

WOMEN_15_49_SHARE = NAIROBI_CENSUS_FEMALE_15_49 / NAIROBI_CENSUS_TOTAL  # 0.3195874
MEN_15_49_SHARE = NAIROBI_CENSUS_MALE_15_49 / NAIROBI_CENSUS_TOTAL      # 0.3099073

DENOMINATOR_NOTE = (
    "Burden denominators are Nairobi women/men aged 15-49, using Kenya 2019 "
    "census Volume III Table 2.3 shares (women {w:.5f}, men {m:.5f} of total "
    "population). KDHS 2022 physical IPV is measured among women 15-49 only; "
    "no male IPV prevalence is measured, so male IPV burden is not estimable."
).format(w=WOMEN_15_49_SHARE, m=MEN_15_49_SHARE)


def women_15_49(total_pop):
    """Women aged 15-49 from a total-population count."""
    return total_pop * WOMEN_15_49_SHARE


def men_15_49(total_pop):
    """Men aged 15-49 from a total-population count."""
    return total_pop * MEN_15_49_SHARE


if __name__ == "__main__":
    print(f"women 15-49 share {WOMEN_15_49_SHARE:.6f}")
    print(f"men   15-49 share {MEN_15_49_SHARE:.6f}")
    print(f"total/women ratio {1 / WOMEN_15_49_SHARE:.3f}")
