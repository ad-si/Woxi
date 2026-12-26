#!/usr/bin/env python3
"""Build crates/woxi-data/resources/country_organizations.tsv.gz, the lists
behind CountryData[country, "InternationalOrganizations"].

Source: the "International organization participation" entries of the
CIA World Factbook (public domain), via the JSON mirror at
https://github.com/factbook/factbook.json (looked up the same way as in
gen_country_flag_descriptions.py).

The Factbook abbreviates organizations ("AfDB", "G-77", "PIF"); ORG_NAMES
turns them into the Wolfram Language's organization names. Organizations
without a Wolfram Language name, and participations that are not
full memberships (associate members, observers, partners, candidates,
NGOs, suspended members, ...), are left out.

Input: scripts/country_data_entities.tsv (entity and iso3 columns).

Output columns (tab separated, one country per line):
    entity  organizations
  organizations  the organization names, separated by "|", in the order
                 the Factbook lists them; empty when the country belongs
                 to none
Countries the Factbook has no entry for are omitted.

Usage: uv run scripts/gen_country_organizations.py
"""

import csv
import gzip
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor

from gen_country_flag_descriptions import (
    CODES_CSV,
    ENTITIES,
    EXTRA,
    FACTBOOK_URL,
    REGIONS,
    ROOT,
    fetch,
)

OUT = ROOT / "crates" / "woxi-data" / "resources" / "country_organizations.tsv.gz"

ORG_NAMES = {
    "ABEDA": "ArabBankForEconomicDevelopmentInAfrica",
    "ACP": "AfricanCaribbeanAndPacificGroup",
    "ADB": "AsianDevelopmentBank",
    "AFESD": "ArabFundForEconomicAndSocialDevelopment",
    "AMF": "ArabMonetaryFund",
    "AMU": "ArabMaghrebUnion",
    "ANZUS": "AustraliaNewZealandUnitedStatesSecurityTreaty",
    "APEC": "AsiaPacificEconomicCooperation",
    "APT": "AsiaPacificTelecommunity",
    "ARF": "ASEANRegionalForum",
    "ASEAN": "ASEAN",
    "AU": "AfricanUnion",
    "AfDB": "AfricanDevelopmentBank",
    "Arctic Council": "ArcticCouncil",
    "Australia Group": "AustraliaGroup",
    "BA": "BalticAssembly",
    "BCIE": "CentralAmericanBankForEconomicIntegration",
    "BDEAC": "CentralAfricanStatesDevelopmentBank",
    # The Wolfram Language's spelling of this name.
    "BIMSTEC":
        "BayOfBengalIniativeForMultisectoralTechnicalAndEconomicCoopertion",
    "BIS": "BIS",
    "BSEC": "BlackSeaEconomicCooperationZone",
    "Benelux": "BeneluxEconomicUnion",
    "C": "Commonwealth",
    "CABEI": "CentralAmericanBankForEconomicIntegration",
    "CACM": "CentralAmericanCommonMarket",
    "CAEU": "CouncilOfArabEconomicUnity",
    "CAN": "AndeanCommunityOfNations",
    "CBSS": "CouncilOfTheBalticSeaStates",
    "CDB": "CaribbeanDevelopmentBank",
    "CE": "CouncilOfEurope",
    "CEI": "CentralEuropeanInitiative",
    "CEMAC": "EconomicAndMonetaryCommunityOfCentralAfrica",
    "CEPGL": "EconomicCommunityOfTheGreatLakesCountries",
    "CERN": "EuropeanOrganizationForNuclearResearch",
    "CIS": "CommonwealthOfIndependentStates",
    "COMESA": "CommonMarketForEasternAndSouthernAfrica",
    "CP": "ColomboPlan",
    "CSN": "SouthAmericanCommunityOfNations",
    "Caricom": "CaribbeanCommunityAndCommonMarket",
    "Commonwealth of Nations": "Commonwealth",
    "D-8": "Developing8",
    "EADB": "EastAfricanDevelopmentBank",
    "EAPC": "EuroAtlanticPartnershipCouncil",
    "EAS": "EastAsiaSummit",
    "EBRD": "EBRD",
    "ECO": "EconomicCooperationOrganization",
    "ECOWAS": "EconomicCommunityOfWestAfricanStates",
    "EFTA": "EuropeanFreeTradeAssociation",
    "EIB": "EuropeanInvestmentBank",
    "EMU": "EMU",
    "ESA": "ESA",
    "ESCAP": "EconomicAndSocialCommissionForAsiaAndThePacific",
    "EU": "EU",
    "Entente": "CouncilOfTheEntente",
    "FAO": "FoodAndAgricultureOrganization",
    "FZ": "FrancZone",
    "G-10": "GroupOf10",
    "G-15": "GroupOf15",
    "G-24": "GroupOf24",
    "G-3": "GroupOf3",
    "G-5": "GroupOf5",
    "G-6": "GroupOf6",
    "G-7": "GroupOf7",
    "G-77": "GroupOf77",
    "G-8": "GroupOf8",
    "G-9": "GroupOf9",
    "GCC": "GulfCooperationCouncil",
    "GUAM": "OrganizationForDemocracyAndEconomicDevelopment",
    "IADB": "InterAmericanDevelopmentBank",
    "IAEA": "IAEA",
    "IBRD": "IBRD",
    # The Factbook's "ICC" is the International Chamber of Commerce and its
    # "ICCt" the International Criminal Court, which the Wolfram Language
    # calls "ICC".
    "ICAO": "InternationalCivilAviationOrganization",
    "ICC": "InternationalChamberOfCommerce",
    "ICCt": "ICC",
    "ICRM": "RedCrossRedCrescentMovement",
    "IDA": "InternationalDevelopmentAssociation",
    "IDB": "IslamicDevelopmentBank",
    "IEA": "InternationalEnergyAgency",
    "IFAD": "InternationalFundForAgriculturalDevelopment",
    "IFC": "InternationalFinanceCorporation",
    "IFRCS": "RedCrossRedCrescentSocieties",
    "IGAD": "InterGovernmentalAuthorityOnDevelopment",
    "IHO": "InternationalHydrographicOrganization",
    "ILO": "ILO",
    "IMF": "IMF",
    "IMO": "IMO",
    "IOC": "InternationalOlympicCommittee",
    "IOM": "InternationalOrganizationForMigration",
    "IPU": "InterParliamentaryUnion",
    "ISO": "InternationalOrganizationForStandardization",
    "ITU": "InternationalTelecommunicationUnion",
    "InOC": "IndianOceanCommission",
    "Interpol": "Interpol",
    "LAES": "LatinAmericanEconomicSystem",
    "LAIA": "LatinAmericanIntegrationAssociation",
    "LAS": "ArabLeague",
    "MIGA": "MultilateralInvestmentGeographicAgency",
    "MINURSO": "UNMissionForTheReferendumInWesternSahara",
    "MINUSTAH": "UNStabilizationMissionInHaiti",
    "MONUC": "UNOrganizationMissionInTheDemocraticRepublicOfTheCongo",
    "Mercosur": "Mercosur",
    "NAFTA": "NorthAmericanFreeTradeAgreement",
    "NAM": "NonAlignedMovement",
    "NATO": "NATO",
    "NC": "NordicCouncil",
    "NEA": "NuclearEnergyAgency",
    "NIB": "NordicInvestmentBank",
    "NSG": "NuclearSuppliersGroup",
    "OAPEC": "OrganizationOfArabPetroleumExportingCountries",
    "OAS": "OAS",
    "OECD": "OrganizationForEconomicCooperationAndDevelopment",
    "OECS": "OrganizationOfEasternCaribbeanStates",
    "OIC": "OrganizationOfTheIslamicConference",
    "OIF": "InternationalOrganizationOfTheFrenchSpeakingWorld",
    "OPANAL":
        "AgencyForTheProhibitionOfNuclearWeaponsInLatinAmericaAndTheCaribbean",
    "OPCW": "OrganizationForTheProhibitionOfChemicalWeapons",
    "OPEC": "OPEC",
    "OSCE": "OSCE",
    "PCA": "PermanentCourtOfArbitration",
    "PFP": "PartnershipForPeace",
    "PIF": "PacificIslandsForum",
    "Paris Club": "ParisClub",
    "RG": "RioGroup",
    "SAARC": "SouthAsianAssociationForRegionalCooperation",
    "SACEP": "SouthAsiaCooperativeEnvironmentProgram",
    "SACU": "SouthernAfricanCustomsUnion",
    "SADC": "SouthernAfricanDevelopmentCommunity",
    "SCO": "ShanghaiCooperationOrganization",
    "SECI": "SoutheastEuropeanCooperativeInitiative",
    "SPC": "PacificCommunity",
    "Sparteca": "SouthPacificRegionalTradeAndEconomicCooperationAgreement",
    "UN": "UN",
    "UN Security Council": "UNSecurityCouncil",
    "UNCTAD": "UNConferenceOnTradeAndDevelopment",
    "UNDOF": "UNDisengagementObserverForce",
    "UNESCO": "UNESCO",
    "UNFICYP": "UNPeaceKeepingForceInCyprus",
    "UNHCR": "UNHCR",
    "UNIDO": "UNIndustrialDevelopmentOrganization",
    "UNIFIL": "UNInterimForceInLebanon",
    "UNITAR": "UNInstituteForTrainingAndResearch",
    "UNMIL": "UNMissionInLiberia",
    "UNMIS": "UNMissionInTheSudan",
    "UNMOGIP": "UNMilitaryObserverGroupInIndiaAndPakistan",
    "UNOCI": "UNOperationInIvoryCoast",
    "UNRWA": "UNReliefAndWorksAgency",
    "UNSC": "UNSecurityCouncil",
    "UNTSO": "UNTruceSupervisionOrganization",
    "UNWTO": "WorldTourismOrganization",
    "UPU": "UniversalPostalUnion",
    "WADB": "WestAfricanDevelopmentBank",
    "WAEMU": "WestAfricanEMU",
    "WCO": "WorldCustomsOrganization",
    "WEU": "WEU",
    "WFTU": "WFTU",
    "WHO": "WHO",
    "WIPO": "WorldIntellectualPropertyOrganization",
    "WMO": "WorldMeteorologicalOrganization",
    "WTO": "WTO",
    "ZC": "ZanggerCommittee",
}

# Memberships that ended but that the Factbook still lists.
ENDED = {
    ("UnitedKingdom", "EU"),  # left on 31 January 2020
}

# A participation qualified with one of these words is no (full) membership.
NON_MEMBER = re.compile(
    r"associate|observer|NGO|partner|correspondent|candidate|applicant|"
    r"dialogue|suspend|signatory|subscriber|engagement|cooperating|"
    r"pending|excluded",
    re.I,
)


def split_top_level(text: str) -> list[str]:
    """Split at the commas that are not inside parentheses."""
    items, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(depth - 1, 0)
        elif ch == "," and depth == 0:
            items.append(text[start:i])
            start = i + 1
    items.append(text[start:])
    return items


def organizations(text: str) -> list[str]:
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("&nbsp;", " ").replace("\xa0", " ")
    names = []
    for item in split_top_level(text):
        # "…do not participate: ADB" keeps the part after the colon.
        item = " ".join(item.rsplit(":", 1)[-1].split())
        match = re.match(r"^(.*?)\s*(?:\((.*)\))?$", item)
        abbreviation, qualifier = match.group(1), match.group(2) or ""
        abbreviation = re.sub(r"^G- (\d)", r"G-\1", abbreviation)
        if NON_MEMBER.search(qualifier):
            continue
        name = ORG_NAMES.get(abbreviation)
        if name and name not in names:
            names.append(name)
    return names


def squash(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def participation(fips: str) -> tuple[str, str] | None:
    """The Factbook entry's short country name and its participations."""
    for region in REGIONS:
        data = fetch(FACTBOOK_URL.format(region, fips))
        if data is None:
            continue
        government = json.loads(data).get("Government", {})
        short = (
            government.get("Country name", {})
            .get("conventional short form", {})
            .get("text", "")
        )
        entry = government.get("International organization participation", {})
        text = entry.get("text")
        return (short, text) if text is not None else None
    return None


def main() -> None:
    rows = csv.DictReader(io.StringIO(fetch(CODES_CSV).decode("utf-8")))
    fips_of = {
        r["ISO3166-1-Alpha-3"]: r["FIPS"].strip().lower()[:2]
        for r in rows
        if len(r["FIPS"].strip()) >= 2
    }

    entities = []
    for line in ENTITIES.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        entity, iso3 = line.split("\t")[:2]
        code = EXTRA.get(entity) or fips_of.get(iso3)
        if code is None:
            print(f"no FIPS code for {entity}")
            continue
        entities.append((entity, code))

    with ThreadPoolExecutor(16) as pool:
        entries = list(pool.map(lambda e: participation(e[1]), entities))

    codes = [code for _, code in entities]
    lines = ["# International organizations: CIA World Factbook (public "
             "domain). Regenerate with scripts/gen_country_organizations.py"]
    for (entity, code), entry in zip(entities, entries):
        if entry is None:
            print(f"no Factbook organization entry for {entity} ({code})")
            continue
        short, text = entry
        # Entities sharing a code (the Netherlands and Bonaire, Sint
        # Eustatius and Saba) get the entry only if it is about them.
        if codes.count(code) > 1 and squash(short) != squash(entity):
            print(f"the Factbook entry {code} is about {short}, not {entity}")
            continue
        names = [n for n in organizations(text) if (entity, n) not in ENDED]
        lines.append(f"{entity}\t{'|'.join(names)}")

    with gzip.open(OUT, "wt", compresslevel=9) as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines) - 1} countries to {OUT}")


if __name__ == "__main__":
    main()
