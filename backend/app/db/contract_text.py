"""Wording of the synthetic contracts: turns a ``ContractSpec`` into its text.

Every varying clause has three wordings, so two contracts with the same value do
not necessarily read the same. A clause whose value is None is left out.
"""

from __future__ import annotations

from collections.abc import Callable

from app.db.contract_corpus import (
    AMENDMENT,
    BY_NUMBER,
    SECTION_OF,
    ContractSpec,
    NdaTerms,
    QualityTerms,
    SupplyTerms,
)

# ---------------------------------------------------------------------------
# Force Majeure variants (critical for CRAG evaluation — Blueprint §2.1.3)
# ---------------------------------------------------------------------------

FM_VARIANTS: list[str] = [
    # Variant 0 — Standard FM
    """\
SECTION 18 — FORCE MAJEURE

18.1  Neither party shall be liable for any failure or delay in performance \
to the extent that such failure or delay is caused by circumstances beyond \
that party's reasonable control, including but not limited to: acts of God, \
war, armed conflict, terrorism, civil unrest, fire, flood, earthquake, \
explosion, epidemic, labour strike or lockout, or any act or omission of \
any governmental authority ("Force Majeure Event").

18.2  The party affected shall notify the other party in writing within ten \
(10) business days of the occurrence of a Force Majeure Event, describing \
the nature of the event, its expected duration, and the steps being taken \
to mitigate its effects.

18.3  The obligations of the affected party shall be suspended for the \
duration of the Force Majeure Event. Both parties shall use commercially \
reasonable efforts to resume performance as soon as practicable.

18.4  If a Force Majeure Event continues for more than one hundred eighty \
(180) days, either party may terminate this Agreement upon thirty (30) days \
written notice without liability to the other party.""",
    # Variant 1 — Extended FM with Pandemic clause
    """\
SECTION 18 — FORCE MAJEURE

18.1  Neither party shall be liable for any failure or delay in performance \
caused by a Force Majeure Event. For the purposes of this Agreement, a \
"Force Majeure Event" includes: acts of God, war, terrorism, fire, flood, \
earthquake, natural disaster, epidemic, pandemic, public health emergency \
declared by the World Health Organization (WHO) or a national government, \
governmental sanctions or trade embargoes, quarantine restrictions, and \
actions of public authorities.

18.2  Pandemic-Specific Provisions. In the event of a pandemic or public \
health emergency, the Supplier shall: (a) activate its documented pandemic \
response plan within forty-eight (48) hours of a WHO declaration; \
(b) designate an alternate supply chain route; and (c) provide the Buyer \
with weekly status updates. Pricing may be renegotiated if raw material \
costs increase by more than fifteen percent (15%) due to pandemic-related \
supply disruptions.

18.3  The affected party shall provide written notice within five (5) \
business days of the onset of a Force Majeure Event. Failure to provide \
timely notice shall result in forfeiture of Force Majeure protections for \
delays preceding the notice.

18.4  No Force Majeure Event shall excuse payment obligations for goods \
already delivered.""",
    # Variant 2 — FM with automatic price-adjustment trigger
    """\
SECTION 18 — FORCE MAJEURE

18.1  A "Force Majeure Event" means any event beyond the reasonable control \
of a party, including acts of God, labour disputes, governmental actions, \
fire, flood, natural disaster, or war.

18.2  Automatic Price-Adjustment Right. Where a Force Majeure Event causes \
a sustained increase in the Supplier's raw material costs exceeding ten \
percent (10%) for a consecutive period of thirty (30) days or more, the \
Supplier shall have the right to initiate a price renegotiation. The Buyer \
must respond to any such request within fifteen (15) business days. Should \
the parties fail to agree on revised pricing within thirty (30) days of \
the renegotiation request, either party may terminate the affected purchase \
orders without penalty.

18.3  Notice of a Force Majeure Event must be given in writing within seven \
(7) calendar days of occurrence. Notices shall include a written estimate \
of expected duration and impact on delivery schedules.

18.4  Mitigation obligation: the affected party shall take all commercially \
reasonable steps to minimise the impact and duration of any Force Majeure \
Event, including sourcing materials from alternative suppliers.""",
    # Variant 3 — FM limited to 90 days then termination right
    """\
SECTION 18 — FORCE MAJEURE

18.1  Definition. A "Force Majeure Event" means any event or circumstance \
beyond a party's reasonable control that prevents or delays performance, \
including but not limited to: natural disasters, acts of war or terrorism, \
civil disturbance, governmental restrictions, strikes, or pandemics.

18.2  Notice Requirement. The party claiming Force Majeure relief must \
provide written notice to the other party within forty-eight (48) hours of \
the Force Majeure Event. Such notice must describe: (i) the nature of the \
event; (ii) its expected duration; and (iii) the specific obligations \
affected. Failure to provide timely notice shall result in the claiming \
party bearing liability for any resulting damages.

18.3  90-Day Limit. Force Majeure relief shall not excuse non-performance \
for a period exceeding ninety (90) calendar days. If the Force Majeure \
Event continues beyond ninety (90) days, the non-affected party shall have \
the right to terminate this Agreement upon seven (7) days written notice, \
without liability for termination fees, penalties, or damages.

18.4  Partial Performance. Where a Force Majeure Event affects only part \
of the Supplier's obligations, the Supplier shall continue to fulfil all \
unaffected obligations at the prices and on the terms specified herein.""",
    # Variant 4 — BCP (Business Continuity Plan) obligation
    """\
SECTION 18 — FORCE MAJEURE

18.1  Force Majeure. Neither party shall be in breach of this Agreement if \
performance is prevented or impeded by a Force Majeure Event. Events \
qualifying as Force Majeure include: acts of nature, war, terrorism, riots, \
fire, flood, earthquake, governmental action, power outages of more than \
seventy-two (72) hours, or epidemic/pandemic declared by competent \
authorities.

18.2  Business Continuity Obligation. The Supplier represents and warrants \
that it maintains a documented Business Continuity Plan ("BCP") addressing \
supply chain disruptions. The Supplier shall: \
(a) provide a copy of its current BCP to the Buyer upon request; \
(b) notify the Buyer within forty-eight (48) hours of activating its BCP; \
(c) provide monthly BCP status reports during any active Force Majeure \
Event; and (d) conduct a post-event review within sixty (60) days of \
resuming normal operations.

18.3  Supplier's failure to maintain or activate a BCP in accordance with \
industry standards shall constitute a material breach of this Agreement and \
shall negate any Force Majeure defence available to the Supplier.

18.4  Audit Right. The Buyer reserves the right to audit the Supplier's \
BCP compliance annually and during any active Force Majeure Event.""",
]

_BUYER = "Adventure Works Cycles, Inc."
_BUYER_ADDRESS = "1 Microsoft Way, Redmond, WA 98052, USA"

_WORDS = {
    0.25: "one quarter",
    0.5: "one half",
    0.75: "three quarters",
    0.8: "zero point eight",
    1.25: "one and one-quarter",
    1.5: "one and one-half",
    2.5: "two and one-half",
}
_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _words(n: float) -> str:
    if n in _WORDS:
        return _WORDS[n]
    i = int(n)
    if i < 20:
        return _ONES[i]
    if i < 100:
        return _TENS[i // 10] + (f"-{_ONES[i % 10]}" if i % 10 else "")
    rest = i % 100
    return f"{_ONES[i // 100]} hundred" + (f" {_words(rest)}" if rest else "")


def _n(n: float) -> str:
    """``forty-five (45)``: the way contracts write a number."""
    return f"{_words(n)} ({n:g})"


# One entry per term that an amendment may change, three wordings each. The
# amendment repeats the same sentence with the new value.
_CLAUSES: dict[str, tuple[str, Callable[[float], tuple[str, str, str]]]] = {
    "payment_days": (
        "4.1  Standard Terms.",
        lambda n: (
            f"Payment shall be due net {_n(n)} days from the date of Supplier's invoice, "
            "provided that the invoice is accurate and complete.",
            f"Buyer shall pay each correct invoice within {_n(n)} days after the invoice date.",
            f"Invoices fall due {_n(n)} days after they are issued, unless Buyer disputes them.",
        ),
    ),
    "price_cap_pct": (
        "3.2  Price Stability.",
        lambda n: (
            "Prices remain fixed for the first year of the Initial Term. Thereafter, Supplier may "
            f"propose price adjustments of no more than {_n(n)} percent per annum.",
            "After the first contract year, prices may rise once a year, and by at most "
            f"{_n(n)} percent.",
            f"Any annual price increase is limited to {_n(n)} percent and may not take effect "
            "during the first year of the Initial Term.",
        ),
    ),
    "replacement_days": (
        "12.2  Replacement.",
        lambda n: (
            "Upon notice of rejection, Supplier shall, at Buyer's election: (a) replace "
            f"non-conforming Goods within {_n(n)} days; or (b) issue a full credit note.",
            f"Supplier has {_n(n)} days from notice of rejection to deliver conforming Goods, "
            "or shall credit the price in full if Buyer prefers.",
            f"Rejected Goods shall be replaced within {_n(n)} days at no charge. Buyer may "
            "instead ask for a full credit note.",
        ),
    ),
    "liability_months": (
        "14.2  Cap on Liability.",
        lambda n: (
            "EACH PARTY'S TOTAL CUMULATIVE LIABILITY UNDER THIS AGREEMENT SHALL NOT EXCEED THE "
            f"AMOUNTS PAID OR PAYABLE IN THE {_n(n).upper()} MONTHS PRECEDING THE CLAIM.",
            "The aggregate liability of either party is limited to the fees paid or payable in "
            f"the {_n(n)} months before the event that gave rise to the claim.",
            f"Neither party is liable for more than the total purchase value of the {_n(n)} "
            "months preceding the claim.",
        ),
    ),
    "termination_days": (
        "16.1  Termination for Convenience.",
        lambda n: (
            f"Either party may terminate this Agreement at any time upon {_n(n)} days written "
            "notice to the other party.",
            "This Agreement may be ended by either party without giving a reason, subject to "
            f"{_n(n)} days prior notice in writing.",
            f"A party that wishes to leave this Agreement without cause shall give {_n(n)} days "
            "written notice.",
        ),
    ),
}

_CLAUSE_TITLES = {
    "payment_days": "Payment Terms",
    "price_cap_pct": "Pricing and Volume Commitments",
    "replacement_days": "Non-Conforming Goods",
    "liability_months": "Limitation of Liability",
    "termination_days": "Termination",
}


def _clause(name: str, value: float, wording: int) -> str:
    heading, versions = _CLAUSES[name]
    return f"{heading} {versions(value)[wording]}"


def _renewal(terms: SupplyTerms) -> str:
    days = terms.renewal_notice_days
    if days is None:
        return (
            "This Agreement ends on the expiry date. It does not renew automatically; an "
            "extension requires a written agreement signed by both parties."
        )
    return (
        "Upon expiry of the Initial Term, this Agreement shall automatically renew for "
        "successive one-year periods unless either party provides written notice of non-renewal "
        f"at least {_n(days)} days prior to the end of the then-current term.",
        "The term is extended by one year at a time, unless a party objects in writing no later "
        f"than {_n(days)} days before it ends.",
        f"A party that does not want the yearly automatic renewal shall say so in writing {_n(days)} "
        "days or more before the current term runs out.",
    )[terms.wording]


def _late_delivery(terms: SupplyTerms) -> str:
    if terms.late_penalty is None:
        return ""
    weekly, maximum = terms.late_penalty
    text = (
        f"For each full week of delay Supplier shall pay {_n(weekly)} percent of the value of the "
        f"delayed Goods, up to a maximum of {_n(maximum)} percent.",
        f"Goods delivered late are subject to a price reduction of {_n(weekly)} percent per week, "
        f"capped at {_n(maximum)} percent of their value.",
        f"Supplier owes liquidated damages of {_n(weekly)} percent of the delayed order value per "
        f"week, and no more than {_n(maximum)} percent in total.",
    )[terms.wording]
    return f"""
SECTION 6 — LATE DELIVERY

6.1  Penalty for Late Delivery. {text}
6.2  Notice of Delay. Supplier shall tell Buyer without delay when a Delivery Date is at risk.
"""


def _warranty(terms: SupplyTerms) -> str:
    if terms.warranty_months is None:
        return ""
    n = _n(terms.warranty_months)
    text = (
        f"Supplier warrants that the Goods are free from defects in material and workmanship for "
        f"{n} months from delivery.",
        f"The warranty period is {n} months and starts on the date of delivery.",
        f"Supplier shall repair or replace, free of charge, any Good that proves defective within "
        f"{n} months of delivery.",
    )[terms.wording]
    return f"""
SECTION 13 — WARRANTY

13.1  Warranty Period. {text}
13.2  Exclusions. The warranty does not cover normal wear or damage caused by improper use.
"""


_INCOTERMS = {
    "TQ": "DAP (Delivered At Place)",
    "FAB": "FOB (Free On Board)",
    "LUC": "CIF (Cost, Insurance and Freight)",
    "CON": "EXW (Ex Works)",
    "AWC": "DDP (Delivered Duty Paid)",
    "HAN": "FCA (Free Carrier)",
    "SHA": "EXW (Ex Works)",
    "PAC": "CFR (Cost and Freight)",
    "NOR": "CIF (Cost, Insurance and Freight)",
    "AUS": "FOB (Free On Board)",
    "CAN": "CFR (Cost and Freight)",
    "BRA": "FOB (Free On Board)",
    "KOR": "DAP (Delivered At Place)",
}
_GOVERNING_LAW = {
    "TQ": "the laws of Germany",
    "HAN": "the laws of Germany",
    "LUC": "the laws of Switzerland",
    "CON": "the laws of England and Wales",
    "SHA": "the laws of England and Wales",
    "NOR": "the laws of Sweden",
}


def incoterm_of(account_number: str) -> str:
    return _INCOTERMS.get(account_number.split("-")[0], "DAP (Delivered At Place)")


def governing_law_of(account_number: str) -> str:
    return _GOVERNING_LAW.get(account_number.split("-")[0], "the State of Washington, USA")


def _header(
    title: str, number: str, supplier: str, account: str, effective: str, expiry: str, extra: str
) -> str:
    return f"""\
{title}
{"=" * len(title)}
Contract No.: {number}
Date:         {effective}
Buyer:        {_BUYER}, {_BUYER_ADDRESS}
Supplier:     {supplier}
Account:      {account}
Effective:    {effective}
Expiry:       {expiry}
{extra}"""


def _signatures(supplier: str, date: str) -> str:
    return f"""\
IN WITNESS WHEREOF, the parties have executed this Agreement as of the date first written above.

ADVENTURE WORKS CYCLES, INC.
By: ______________________________
Name: Chief Procurement Officer

{supplier.upper()}
By: ______________________________
Name: Authorised Signatory
Date: {date}
"""


def supply_agreement(
    *,
    number: str,
    supplier_name: str,
    account_number: str,
    effective_date: str,
    expiry_date: str,
    subject: str,
    terms: SupplyTerms,
    manual_version: int = 1,
    terminated_on: str | None = None,
) -> str:
    """Text of one supply agreement, divided into numbered sections."""
    t, w = terms, terms.wording
    percent, spend = t.discount
    interest = (
        f"Undisputed amounts not paid when due shall bear interest at {_n(t.late_interest_pct)} "
        "percent per month, or the maximum rate permitted by law, whichever is lower.",
        f"Interest of {_n(t.late_interest_pct)} percent per month accrues on overdue undisputed "
        "invoices.",
        f"If Buyer pays late, Supplier may charge {_n(t.late_interest_pct)} percent interest for "
        "each month of delay.",
    )[w]
    discount = (
        f"Buyer shall be entitled to a volume discount of {_n(percent)} percent on annual spend "
        f"exceeding USD {spend:,}.",
        f"Once annual purchases pass USD {spend:,}, a discount of {_n(percent)} percent applies.",
        f"Supplier grants a rebate of {_n(percent)} percent when Buyer orders for more than USD "
        f"{spend:,} in a year.",
    )[w]
    ended = (
        f"Terminated:   {terminated_on} (ended early by written notice)\n" if terminated_on else ""
    )
    return f"""\
{_header("SUPPLY AGREEMENT", number, supplier_name, account_number, effective_date, expiry_date,
         ended + "Subject:      " + subject)}

RECITALS

WHEREAS, Buyer desires to purchase {subject} from Supplier;
WHEREAS, Supplier desires to supply such goods on the terms and conditions set forth herein;
NOW, THEREFORE, in consideration of the mutual covenants contained herein, the parties agree as follows:

SECTION 1 — DEFINITIONS

1.1  "Agreement" means this Supply Agreement together with all Exhibits attached hereto.
1.2  "Goods" means {subject} and all related items listed in Exhibit A — Product Schedule.
1.3  "Purchase Order" or "PO" means a written order issued by Buyer referencing this Agreement.
1.4  "Delivery Date" means the date specified in the applicable Purchase Order.
1.5  "Specifications" means the technical requirements set forth in Exhibit B — Technical Specifications.

SECTION 2 — TERM AND RENEWAL

2.1  Initial Term. This Agreement shall commence on {effective_date} and shall continue in full force \
and effect until {expiry_date} (the "Initial Term"), unless terminated earlier in accordance with \
Section 16.
2.2  Renewal. {_renewal(t)}
2.3  Survival. Sections 14 (Limitation of Liability) and 20 (Governing Law) shall survive \
termination or expiry of this Agreement.

SECTION 3 — PRICING AND VOLUME COMMITMENTS

3.1  Pricing. The prices for Goods shall be as set forth in the Purchase Order, which shall be consistent \
with Exhibit A. Prices are in United States Dollars (USD) unless otherwise specified.
{_clause("price_cap_pct", t.price_cap_pct, w)}
3.3  Volume Discounts. {discount}

SECTION 4 — PAYMENT TERMS

{_clause("payment_days", t.payment_days, w)}
4.2  Disputes. Buyer may withhold payment of disputed amounts, provided that Buyer notifies Supplier in \
writing within {_n(t.dispute_days)} business days of receipt of the invoice.
4.3  Late Payment. {interest}
4.4  Currency. All invoices shall be denominated and paid in United States Dollars unless mutually agreed \
in writing.

SECTION 5 — SHIPMENT AND DELIVERY

5.1  Incoterms. Goods shall be delivered {incoterm_of(account_number)} to Buyer's designated facility.
5.2  Packing. Supplier shall pack all Goods in a manner suitable for safe transport.
5.3  Risk of Loss. Risk of loss and title to Goods shall transfer to Buyer in accordance with the \
applicable Incoterms designation.
5.4  Shipping Documentation. Each shipment shall be accompanied by a packing slip, certificate of \
conformance, and, where applicable, a certificate of origin.
5.5  Partial Shipments. Partial shipments are permissible only with Buyer's prior written consent.
{_late_delivery(t)}
SECTION 10 — QUALITY REQUIREMENTS

10.1  Standards. All Goods shall conform to the Specifications, to all applicable ISO standards \
(including ISO 9001:2015), and to all applicable laws and regulations.
10.2  Non-Conforming Goods. Supplier shall immediately notify Buyer upon discovery of any non-conformance \
in Goods already shipped, including the quantity and the corrective action.
10.3  Traceability. Supplier shall maintain full batch and lot traceability for all Goods for a minimum \
of {_n(t.traceability_years)} years from the date of shipment.

SECTION 11 — INSPECTION RIGHTS

11.1  Incoming Inspection. Buyer shall have the right to inspect all Goods within \
{_n(t.inspection_days)} business days of receipt.
11.2  On-Site Audits. Buyer may audit Supplier's manufacturing facilities and quality records up to \
{_n(t.audits_per_year)} times per calendar year.

SECTION 12 — NON-CONFORMING GOODS

12.1  Rejection. Buyer may reject Goods that do not conform to the Specifications.
{_clause("replacement_days", t.replacement_days, w)}
12.3  Costs. All costs associated with the return, replacement, or disposal of non-conforming Goods \
shall be borne by Supplier.
{_warranty(t)}
SECTION 14 — LIMITATION OF LIABILITY

14.1  Exclusion of Consequential Damages. IN NO EVENT SHALL EITHER PARTY BE LIABLE TO THE OTHER FOR \
ANY INDIRECT, INCIDENTAL, SPECIAL, PUNITIVE, OR CONSEQUENTIAL DAMAGES ARISING OUT OF OR RELATED TO \
THIS AGREEMENT.
{_clause("liability_months", t.liability_months, w)}
14.3  Exceptions. The limitations in Sections 14.1 and 14.2 shall not apply to: (a) breaches of \
confidentiality; (b) intellectual property infringement; (c) gross negligence or wilful misconduct; \
or (d) any claims for personal injury or death.

SECTION 16 — TERMINATION

{_clause("termination_days", t.termination_days, w)}
16.2  Termination for Cause. Either party may terminate this Agreement immediately upon written notice \
if the other party: (a) commits a material breach and fails to cure it within {_n(t.cure_days)} days \
of written notice; (b) becomes insolvent; or (c) engages in fraudulent, corrupt, or illegal activity.
16.3  Effect of Termination. Upon termination, all outstanding Purchase Orders shall be cancelled, \
subject to payment for Goods already shipped.

{FM_VARIANTS[t.fm_variant]}

SECTION 20 — GOVERNING LAW AND DISPUTE RESOLUTION

20.1  Governing Law. This Agreement shall be governed by and construed in accordance with \
{governing_law_of(account_number)}, without regard to its conflict-of-laws principles.
20.2  Negotiation. The parties shall first attempt to resolve any dispute through good-faith negotiation \
between senior representatives within thirty (30) days of written notice of a dispute.
20.3  Arbitration. If negotiation fails, disputes shall be finally resolved by binding arbitration under \
the rules of the International Chamber of Commerce (ICC). The arbitration shall take place in Geneva, \
Switzerland, and shall be conducted in the English language.

EXHIBIT A — PRODUCT SCHEDULE
See attached Purchase Order schedule, updated quarterly.

EXHIBIT B — TECHNICAL SPECIFICATIONS
See Supplier Quality Manual v{manual_version}.0, incorporated herein by reference.

{_signatures(supplier_name, effective_date)}"""


def _nda(spec: ContractSpec, supplier: str, account: str, t: NdaTerms) -> str:
    years = (
        f"The duty of confidentiality lasts {_n(t.confidentiality_years)} years from the date of "
        "each disclosure.",
        f"Confidential Information shall be protected for {_n(t.confidentiality_years)} years after "
        "it was disclosed.",
        f"The obligations of this Agreement end {_n(t.confidentiality_years)} years after the "
        "disclosure of the information concerned.",
    )[t.wording]
    return f"""\
{_header("NON-DISCLOSURE AGREEMENT", spec.number, supplier, account, str(spec.effective),
         str(spec.expiry), "Subject:      " + spec.subject)}

SECTION 1 — PURPOSE

1.1  The parties exchange technical and commercial information in order to assess and carry out \
their supply relationship.

SECTION 2 — CONFIDENTIAL INFORMATION

2.1  "Confidential Information" means drawings, prices, forecasts, samples, and any other non-public \
information that one party discloses to the other, in any form.
2.2  Information is not confidential if it is public, was already known to the recipient, or was \
developed independently.

SECTION 3 — OBLIGATIONS

3.1  The recipient shall use Confidential Information only for the purpose of Section 1 and shall share \
it only with employees and advisers who need to know it.

SECTION 4 — DURATION OF CONFIDENTIALITY

4.1  {years}

SECTION 5 — RETURN OF INFORMATION

5.1  On request, the recipient shall return or destroy all Confidential Information within \
{_n(t.return_days)} days and confirm this in writing.

SECTION 6 — TERM AND TERMINATION

6.1  This Agreement starts on {spec.effective} and ends on {spec.expiry}. Either party may end it \
earlier with {_n(t.notice_days)} days written notice.

SECTION 7 — GOVERNING LAW

7.1  This Agreement shall be governed by {governing_law_of(account)}.

{_signatures(supplier, str(spec.effective))}"""


def _quality(spec: ContractSpec, supplier: str, account: str, t: QualityTerms) -> str:
    ppm = (
        f"The defect rate of delivered Goods shall not exceed {t.max_ppm} parts per million (ppm).",
        f"Supplier shall keep the share of defective parts at or below {t.max_ppm} ppm.",
        f"A quarterly defect rate above {t.max_ppm} ppm is a breach of the quality target.",
    )[t.wording]
    return f"""\
{_header("QUALITY AGREEMENT", spec.number, supplier, account, str(spec.effective),
         str(spec.expiry), "Subject:      " + spec.subject)}

SECTION 1 — SCOPE

1.1  This Agreement applies to all Goods that Supplier delivers under any supply agreement with the \
Buyer. The supply agreement prevails in commercial matters, this Agreement in quality matters.

SECTION 2 — QUALITY TARGET

2.1  {ppm}

SECTION 3 — DEFECT NOTIFICATION

3.1  Supplier shall inform the Buyer within {_n(t.alert_hours)} hours when it suspects that defective \
Goods have been shipped.

SECTION 4 — CORRECTIVE ACTION

4.1  Supplier shall submit a complete 8D corrective action report within {_n(t.report_days)} business \
days of a complaint.

SECTION 5 — QUALITY RECORDS

5.1  Supplier shall keep inspection and test records for {_n(t.record_years)} years.

SECTION 6 — CHANGE MANAGEMENT

6.1  Supplier shall announce changes to materials, processes, or production sites {_n(t.change_notice_days)} \
days in advance and shall not introduce them without written approval.

SECTION 7 — TERM

7.1  This Agreement starts on {spec.effective} and ends on {spec.expiry}.

{_signatures(supplier, str(spec.effective))}"""


def _amendment(spec: ContractSpec, supplier: str, account: str) -> str:
    parent = BY_NUMBER[spec.parent or ""]
    if spec.changed_field:
        name, value = spec.changed_field, float(spec.new_value or 0)
        section = SECTION_OF[name]
        title = _CLAUSE_TITLES[name].upper()
        wording = parent.terms.wording if isinstance(parent.terms, SupplyTerms) else 0
        clause = _clause(name, value, wording)
        change = f"""\
SECTION {section} — {title} (AMENDED)

With effect from {spec.effective}, clause {clause.split()[0]} of contract {parent.number} is deleted and \
replaced by the following text:
{clause}"""
    else:
        change = f"""\
SECTION 21 — ADMINISTRATION (AMENDED)

With effect from {spec.effective}: {spec.admin_change}"""
    return f"""\
{_header("AMENDMENT", spec.number, supplier, account, str(spec.effective), str(spec.expiry),
         f"Amends:       {parent.number}" + chr(10) + "Subject:      " + spec.subject)}

RECITALS

Buyer and Supplier are parties to supply agreement {parent.number} dated {parent.effective} (the \
"Principal Agreement") and wish to change it as set out below.

{change}

SECTION 22 — REMAINING TERMS

All other terms of the Principal Agreement remain unchanged and in full force and effect.

{_signatures(supplier, str(spec.effective))}"""


def render(spec: ContractSpec, supplier_name: str, account_number: str) -> str:
    """Full text of any contract of the corpus."""
    if spec.contract_type == AMENDMENT:
        return _amendment(spec, supplier_name, account_number)
    if isinstance(spec.terms, NdaTerms):
        return _nda(spec, supplier_name, account_number, spec.terms)
    if isinstance(spec.terms, QualityTerms):
        return _quality(spec, supplier_name, account_number, spec.terms)
    if not isinstance(spec.terms, SupplyTerms):
        raise TypeError(f"{spec.number} has no terms")
    return supply_agreement(
        number=spec.number,
        supplier_name=supplier_name,
        account_number=account_number,
        effective_date=str(spec.effective),
        expiry_date=str(spec.expiry),
        subject=spec.subject,
        terms=spec.terms,
        manual_version=spec.index,
        terminated_on=str(spec.terminated_on) if spec.terminated_on else None,
    )
