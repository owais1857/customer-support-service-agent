"""Materialize the 24 Markdown store policy files under data/policies/."""

from pathlib import Path

from support_agent.config import get_settings

POLICIES: dict[str, str] = {
    "POL-RET-01_standard_return_window.md": """\
doc_id: POL-RET-01
title: Standard Return Window & Condition Requirements
category: returns

# Standard Return Window & Condition Requirements

## 14-Day Return Window
VoltCraft Electronics gives customers 14 calendar days after the verified carrier delivery date
to return an order for a standard refund. Day 14 is the final day an item qualifies for standard
return processing. Return requests submitted on Day 15 or later are classified as out-of-window
and cannot be auto-approved; they must be routed to a Store Manager for exception review.

## Item Condition Requirements
Returned products must include the original manufacturer packaging, serial number label, power
adapters, cables, and manuals. Items returned with missing accessories or visible cosmetic wear
may be subject to a partial refund deduction reviewed by a Store Manager.
""",
    "POL-RET-02_open_box_restocking_fees.md": """\
doc_id: POL-RET-02
title: Open-Box Restocking Fees
category: returns

# Open-Box Restocking Fees

## Standard 15% Open-Box Restocking Fee
Opened electronics returned for buyer's remorse—including laptops, keyboards, mice, USB hubs,
and over-ear headphones—incur a 15% open-box restocking fee deducted from the refund amount.
Unopened items with intact factory seals qualify for a 100% full refund with zero restocking fee.

## Restocking Fee Waivers for Defective Items
The 15% open-box restocking fee is completely waived when the returned product is verified as
defective, dead on arrival, or shipped incorrectly by VoltCraft Electronics.
""",
    "POL-RET-03_refund_methods_and_timelines.md": """\
doc_id: POL-RET-03
title: Refund Methods & Processing Timelines
category: returns

# Refund Methods & Processing Timelines

## Original Payment Method Settlement
Approved refunds are issued exclusively back to the original payment method used at checkout
(credit card, debit card, or storefront gift balance). VoltCraft Electronics does not issue cash
refunds or transfers to third-party accounts.

## Bank & Card Posting Windows
Once a refund is authorized in our system, funds typically settle within 3 to 5 business days
for major credit cards and up to 7 business days for debit cards, depending on the issuing bank.
""",
    "POL-RET-04_automated_vs_manager_refunds.md": """\
doc_id: POL-RET-04
title: Automated Refund Caps & Manager Approval Rules
category: returns

# Automated Refund Caps & Manager Approval Rules

## Autonomous Full Refund Cap ($50 Limit)
Eligible full refunds for items priced at $50.00 or less—returned within the 14-day delivery
window in standard condition—may be approved and processed automatically after explicit customer
confirmation.

## High-Value & Velocity Escalation Triggers
Any refund exceeding $50.00 requires Store Manager review and approval before funds are released.
Additionally, customers are limited to a maximum of 2 autonomous refunds within any rolling 90-day
period; a 3rd refund request within 90 days automatically routes to a Store Manager regardless of
dollar amount.
""",
    "POL-RET-05_partial_refunds_and_exceptions.md": """\
doc_id: POL-RET-05
title: Partial Refunds & Out-of-Window Exceptions
category: returns

# Partial Refunds & Out-of-Window Exceptions

## Partial Refund Deductions
Partial refunds—such as keeping a cosmetically scuffed item for a partial credit or returning a
product missing original cables—are never executed autonomously. All partial refund amounts must
be evaluated and approved by a Store Manager.

## Out-of-Window Return Exceptions
Return requests submitted after Day 14 post-delivery are ineligible for automated approval. A
Store Manager may grant a one-time store credit exception up to Day 30 if the item remains
unopened or exhibits an early manufacturing defect.
""",
    "POL-RET-06_non_returnable_items.md": """\
doc_id: POL-RET-06
title: Non-Returnable & Final-Sale Items
category: returns

# Non-Returnable & Final-Sale Items

## Hygiene & Digital Exclusions
Opened in-ear earbuds, foam ear tips, and hygiene-sealed ear cushions cannot be returned for
buyer's remorse once the sanitary seal is broken. Digital gift cards, software license keys, and
downloadable calibration profiles are non-refundable once delivered.

## Clearance & Final-Sale Merchandise
Items explicitly marked as Final Sale or Clearance on the product page cannot be returned unless
the product arrives physically damaged or fails to power on out of the box.
""",
    "POL-WAR-01_audio_and_headphones_warranty.md": """\
doc_id: POL-WAR-01
title: Audio & Headphones Warranty Coverage
category: warranty

# Audio & Headphones Warranty Coverage

## 1-Year Limited Audio Warranty
All headphones, wireless headsets, studio microphones, and portable DACs sold by VoltCraft
Electronics carry a 1-year limited warranty from the delivery date covering manufacturing defects
such as driver failure, Bluetooth pairing module faults, headband hinge fractures under normal
use, and charging port defects.

## Audio Warranty Exclusions
The 1-year audio warranty does not cover liquid immersion, crushed earcups from accidental drops,
cosmetic scratches, or normal ear-pad wear over time. Battery capacity decline below 75% within
12 months is covered; gradual normal aging is excluded.
""",
    "POL-WAR-02_peripherals_and_accessories_warranty.md": """\
doc_id: POL-WAR-02
title: Peripherals & Accessories Warranty Coverage
category: warranty

# Peripherals & Accessories Warranty Coverage

## Keyboards, Mice & USB Hubs (1-Year Warranty)
Mechanical keyboards, ergonomic mice, webcams, and docking stations are covered by a 1-year
limited warranty covering switch chattering, sensor failure, and dead USB ports under standard
desk use.

## Chargers & Braided Cables (2-Year Warranty)
VoltCraft GaN wall chargers, surge protectors, and braided USB-C cables carry an extended 2-year
limited warranty against power-delivery failure, frayed stress reliefs, and connector detachment.
""",
    "POL-WAR-03_laptops_and_tablets_warranty.md": """\
doc_id: POL-WAR-03
title: Laptops & Tablets Warranty Coverage
category: warranty

# Laptops & Tablets Warranty Coverage

## Manufacturer Warranty Routing
After the initial 14-day VoltCraft store return window closes, laptops and tablets are covered by
the original manufacturer's 1-year hardware warranty. VoltCraft support provides proof-of-purchase
invoices to expedite manufacturer RMA claims.

## Display & Battery Standards
Display panels qualify for warranty replacement if 3 or more dead or permanently bright pixels
appear within the viewing area. Cracked screens and liquid spills are excluded from standard
hardware warranty coverage.
""",
    "POL-WAR-04_damaged_on_arrival_claims.md": """\
doc_id: POL-WAR-04
title: Damaged-on-Arrival (DOA) Claims
category: warranty

# Damaged-on-Arrival (DOA) Claims

## 48-Hour Reporting Window
If a shipment arrives with visible transit damage or a broken product inside, customers should
report the damaged-on-arrival claim within 48 hours of carrier delivery. Keep the outer shipping
box and inner foam inserts until the claim is resolved.

## Manager Verification for Damage Claims
All damaged-on-arrival claims require Store Manager review to verify carrier claim eligibility and
authorize either a zero-fee replacement shipment or a full refund with a prepaid return label.
""",
    "POL-WAR-05_defective_replacement_vs_refund.md": """\
doc_id: POL-WAR-05
title: Defective Replacement vs. Refund Options
category: warranty

# Defective Replacement vs. Refund Options

## Choosing Replacement or Refund
Within the 14-day return window, customers with a verified defective item may choose either a
full refund (with restocking fee waived) or an identical replacement unit subject to warehouse
stock availability.

## Defective Return Shipping Coverage
VoltCraft Electronics covers 100% of return shipping costs for verified defective or dead-on-
arrival items via a prepaid domestic return label.
""",
    "POL-SHP-01_domestic_shipping_tiers.md": """\
doc_id: POL-SHP-01
title: Domestic Shipping Tiers & Cutoff Times
category: shipping

# Domestic Shipping Tiers & Cutoff Times

## Delivery Speeds & Free Shipping Threshold
VoltCraft Electronics ships across the contiguous United States with three tiers: Standard
Ground (3 to 5 business days, free on orders of $75 or more, otherwise $6.99), Expedited 2-Day
($14.99), and Overnight Express ($29.99).

## Same-Day Dispatch Cutoff
Orders placed before 2:00 PM Eastern Time on business days (Monday through Friday, excluding
federal holidays) enter fulfillment the same day. Orders placed after 2:00 PM ET begin processing
on the next business day.
""",
    "POL-SHP-02_split_and_partial_shipments.md": """\
doc_id: POL-SHP-02
title: Split & Partial Multi-Item Shipments
category: shipping

# Split & Partial Multi-Item Shipments

## Warehouse Split Shipments
Multi-item orders may ship in separate packages from regional fulfillment centers so in-stock
accessories arrive faster. Customers are never charged additional shipping fees when VoltCraft
splits an order into multiple shipments.

## Line-Item Tracking & Status
Each line item in a split order receives its own carrier, tracking number, and delivery timestamp.
The 14-day return window for each item starts individually on that specific item's delivery date.
""",
    "POL-SHP-03_delayed_and_stuck_shipments.md": """\
doc_id: POL-SHP-03
title: Delayed & Stuck Shipments
category: shipping

# Delayed & Stuck Shipments

## Carrier Delay Thresholds
Weather disruptions and carrier hub backlogs can occasionally delay packages by 1 to 2 business
days past the original estimate. If a package shows no carrier tracking scan for more than 48
business hours, VoltCraft support can open an official carrier trace investigation.

## Expedited Shipping Fee Refunds
If an Expedited 2-Day or Overnight package misses its guaranteed delivery window due to a carrier
delay unrelated to severe weather or an incomplete address, a Store Manager can refund the
shipping fee upon request.
""",
    "POL-SHP-04_lost_or_stolen_packages.md": """\
doc_id: POL-SHP-04
title: Lost or Stolen Packages
category: shipping

# Lost or Stolen Packages

## Marked Delivered But Not Received
Carriers occasionally mark packages as delivered slightly before physical drop-off. Customers
should wait 48 hours, check side porches, mailrooms, and neighbors, and then contact support if
the package still has not appeared.

## Missing Package Investigation & Manager Review
Packages confirmed missing after 48 hours—or suspected stolen—are escalated to a Store Manager to
file a carrier loss affidavit and authorize a replacement or refund.
""",
    "POL-SHP-05_return_shipping_labels.md": """\
doc_id: POL-SHP-05
title: Return Shipping Labels & Label Fees
category: shipping

# Return Shipping Labels & Label Fees

## Prepaid Return Label Cost
For standard buyer's remorse returns, VoltCraft provides a printable prepaid USPS or UPS return
label for a flat $6.99 fee deducted from the final refund. Customers may alternatively ship using
their own insured carrier at their own expense.

## Free Return Labels
Prepaid return shipping labels are completely free ($0.00 deduction) when the return is caused by
a defective item, transit damage, or a VoltCraft warehouse fulfillment error.
""",
    "POL-ORD-01_order_cancellation_rules.md": """\
doc_id: POL-ORD-01
title: Order & Line-Item Cancellation Rules
category: orders

# Order & Line-Item Cancellation Rules

## PENDING Status Cancellation Window
Individual line items can be canceled only while their live fulfillment status is PENDING (prior
to carrier handoff or warehouse packing). In a multi-item order, canceling one PENDING item does
not affect other items in the same order.

## Already-Shipped Items Cannot Be Canceled
Once an item reaches SHIPPED or DELIVERED status, cancellation is no longer possible because the
package is already with the carrier. Customers must wait for delivery and initiate a standard
14-day return instead.
""",
    "POL-ORD-02_address_and_item_modifications.md": """\
doc_id: POL-ORD-02
title: Shipping Address & Order Modifications
category: orders

# Shipping Address & Order Modifications

## Pre-Shipment Address Changes
Shipping address corrections can only be requested while every item in the order remains in
PENDING status. Once a carrier label is generated, address rerouting requires contacting the
carrier directly and is not guaranteed.

## Swapping Products or Quantities
VoltCraft Electronics cannot directly edit an item's SKU, color, or quantity after checkout due
to payment authorization locks. To change a PENDING item, cancel that line item and place a new
order for the desired product.
""",
    "POL-ORD-03_promo_codes_and_bundles.md": """\
doc_id: POL-ORD-03
title: Promo Codes & Multi-Item Bundle Returns
category: orders

# Promo Codes & Multi-Item Bundle Returns

## Promo Code Eligibility
Only one promotional code may be applied per order, and promo codes cannot be retroactively
applied more than 24 hours after checkout. Expired seasonal coupons cannot be honored.

## Returning Part of a Discounted Bundle
When a customer returns one item from a discounted product bundle while keeping the remaining
items, the refund is recalculated so the kept items are charged at their standalone retail price,
deducting the forfeited bundle discount from the refund.
""",
    "POL-ORD-04_gift_orders_and_receipts.md": """\
doc_id: POL-ORD-04
title: Gift Orders, Gift Notes & Gift Returns
category: orders

# Gift Orders, Gift Notes & Gift Returns

## Gift Receipts & Store Credit Returns
Items purchased as gifts follow the standard 14-day return window from delivery. Gift recipients
returning an item with a gift receipt receive VoltCraft store credit equal to the item's purchase
price so the original purchaser is not notified.

## Refunds to Original Purchaser
If a cash or card refund is requested instead of store credit on a gift order, the refund can only
be returned to the original purchaser's payment method upon verification of the purchaser account.
""",
    "POL-SUP-01_account_verification_and_privacy.md": """\
doc_id: POL-SUP-01
title: Account Verification & Customer Privacy
category: support

# Account Verification & Customer Privacy

## Login Requirement for Account Operations
Unauthenticated Guest visitors can browse store policies and ask general policy questions. Viewing
order status, tracking numbers, canceling items, or requesting refunds strictly requires signing
into the verified customer account that placed the order.

## Cross-Account Privacy Protection
Support agents never disclose order details, shipping addresses, or refund history belonging to
another customer's account, even if a caller provides an order number or email address.
""",
    "POL-SUP-02_human_agent_escalation.md": """\
doc_id: POL-SUP-02
title: Human Agent & Store Manager Escalation
category: support

# Human Agent & Store Manager Escalation

## Immediate Human Handoff on Request
Any customer who explicitly asks to speak with a human agent, representative, or Store Manager is
transferred immediately without being forced through automated troubleshooting loops.

## Manager Review Response Time
Escalated tickets and manager approval handoffs are reviewed in the order received during business
hours (Monday through Friday, 9:00 AM to 6:00 PM ET), with a target response time of 2 business
hours.
""",
    "POL-SUP-03_price_match_policy.md": """\
doc_id: POL-SUP-03
title: 7-Day Price Match Guarantee
category: support

# 7-Day Price Match Guarantee

## Eligible Price Match Claims
VoltCraft Electronics matches lower advertised prices on identical, in-stock model numbers sold
directly by authorized US electronics retailers within 7 calendar days of purchase. Approved price
matches are credited back to the original payment method by a Store Manager.

## Price Match Exclusions
Third-party marketplace resellers, auction sites, refurbished listings, doorbuster flash sales,
and Black Friday or Cyber Monday promotional events are excluded from price matching.
""",
    "POL-SUP-04_battery_and_hazmat_return_safety.md": """\
doc_id: POL-SUP-04
title: Lithium-Ion Battery Return & Shipping Safety
category: support

# Lithium-Ion Battery Return & Shipping Safety

## Standard Lithium-Ion Battery Returns
Devices containing intact lithium-ion batteries (such as wireless headphones, power banks, and
laptops) must be returned via ground shipping only in rigid packaging with the UN3481 lithium-ion
handling label affixed to the outer box.

## Swollen or Damaged Batteries Cannot Be Shipped
Products with visibly swollen, punctured, leaking, or overheating lithium-ion batteries must never
be mailed back to VoltCraft Electronics. Contact support immediately for Store Manager review and
local hazardous-waste disposal guidance.
""",
}


def write_policy_corpus(policies_dir: Path, *, overwrite: bool = True) -> int:
    """Write all policy Markdown files into policies_dir. Returns file count written."""
    policies_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for filename, body in sorted(POLICIES.items()):
        target = policies_dir / filename
        if overwrite or not target.exists():
            target.write_text(body.strip() + "\n", encoding="utf-8")
            written += 1
    return written


if __name__ == "__main__":
    settings = get_settings()
    count = write_policy_corpus(settings.policies_dir)
    print(f"Wrote {count} policy Markdown files to {settings.policies_dir}")