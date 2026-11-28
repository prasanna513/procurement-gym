"""Reference data the synthetic generators draw from.

Every supplier, bank and item here is invented. Names are assembled from generic word lists, so any
resemblance to a real company is coincidental.
"""

from __future__ import annotations

# Unit prices are USD ranges in the item's base unit; `price_scale` on a regime converts them.
# `conversions` lists alternate units a supplier may invoice in: {"BOX": 100} means 1 BOX = 100 EA.
ITEMS: list[dict] = [
    {
        "sku": "FST-M8X40",
        "description": "Hex bolt M8 x 40 mm, zinc plated",
        "uom": "EA",
        "conversions": {"BOX": 100},
        "price": (0.09, 0.30),
    },
    {
        "sku": "FST-NUT-M8",
        "description": "Hex nut M8, zinc plated",
        "uom": "EA",
        "conversions": {"BOX": 200},
        "price": (0.03, 0.12),
    },
    {
        "sku": "PPE-GLV-NL-L",
        "description": "Nitrile gloves, powder-free, size L (box of 100)",
        "uom": "BOX",
        "conversions": {"CS": 10},
        "price": (6.0, 14.0),
    },
    {
        "sku": "PPE-GLS-CLR",
        "description": "Safety glasses, clear anti-fog lens",
        "uom": "EA",
        "conversions": {"BOX": 12},
        "price": (2.5, 7.0),
    },
    {
        "sku": "OFC-A4-80",
        "description": "Copy paper A4, 80 gsm",
        "uom": "REAM",
        "conversions": {"CS": 5},
        "price": (3.2, 6.5),
    },
    {
        "sku": "HYD-HOSE-12",
        "description": "Hydraulic hose 1/2 in, 2-wire braid",
        "uom": "M",
        "conversions": {},
        "price": (4.5, 11.0),
    },
    {
        "sku": "CHM-DGR-5L",
        "description": "Industrial degreaser, 5 L",
        "uom": "EA",
        "conversions": {"CS": 4},
        "price": (14.0, 32.0),
    },
    {
        "sku": "PKG-WRAP-500",
        "description": "Stretch wrap film 500 mm x 300 m",
        "uom": "ROLL",
        "conversions": {"CS": 6},
        "price": (9.0, 19.0),
    },
    {
        "sku": "PKG-BOX-181212",
        "description": "Corrugated shipping box 18 x 12 x 12 in",
        "uom": "EA",
        "conversions": {"BDL": 25},
        "price": (0.6, 1.9),
    },
    {
        "sku": "ELC-LED-150",
        "description": "LED high-bay fixture, 150 W",
        "uom": "EA",
        "conversions": {},
        "price": (85.0, 190.0),
    },
    {
        "sku": "ELC-TIE-300",
        "description": "Cable ties 300 mm, black (pack of 100)",
        "uom": "PK",
        "conversions": {"CS": 20},
        "price": (2.5, 6.0),
    },
    {
        "sku": "WLD-E7018-32",
        "description": "Welding electrode E7018, 3.2 mm",
        "uom": "KG",
        "conversions": {},
        "price": (4.0, 9.5),
    },
    {
        "sku": "LUB-GRS-400",
        "description": "Lithium grease cartridge, 400 g",
        "uom": "EA",
        "conversions": {"CS": 10},
        "price": (3.5, 8.0),
    },
    {
        "sku": "SVC-FLT-PM",
        "description": "Forklift preventive maintenance, labour",
        "uom": "HR",
        "conversions": {},
        "price": (65.0, 120.0),
    },
    {
        "sku": "PPE-FLT-P100",
        "description": "Respirator filter cartridge P100 (pair)",
        "uom": "PR",
        "conversions": {"BOX": 10},
        "price": (6.0, 15.0),
    },
    {
        "sku": "MRO-BRG-6204",
        "description": "Ball bearing 6204-2RS",
        "uom": "EA",
        "conversions": {"BOX": 10},
        "price": (2.8, 9.0),
    },
]

# Units a defect may swap in: none of these converts to an item unless the item lists it.
UNIT_POOL = ["EA", "BOX", "CS", "PK", "KG", "M", "SET", "DZ", "ROLL", "PR", "LOT", "BDL", "REAM"]

SUPPLIER_PREFIXES = [
    "Apex",
    "Bluegate",
    "Cedarline",
    "Deltaview",
    "Evergreen",
    "Falconridge",
    "Granitefield",
    "Harborline",
    "Ironvale",
    "Juniper Ridge",
    "Keystone Bay",
    "Lakeshore",
    "Meridian Point",
    "Northgate",
    "Oakhollow",
    "Pinnacle Peak",
    "Quarrystone",
    "Redfern",
    "Silverbrook",
    "Tidewater",
    "Upland",
    "Westmark",
]
SUPPLIER_CORES = [
    "Industrial Supply",
    "Fastener Works",
    "Safety Products",
    "Packaging",
    "Electrical Wholesale",
    "Facility Services",
    "Tooling",
    "Distribution",
    "Maintenance Supply",
    "Trading",
]
BANK_NAMES = [
    "Harborview Bank",
    "First Meridian Bank",
    "Lakeside Commercial Bank",
    "Northbridge Savings",
    "Unity Trust Bank",
    "Crestline Bank",
    "Bayport Federal",
    "Summitview Bank",
]

# One regime per case: currency, tax regime and bank-detail format travel together.
REGIMES: list[dict] = [
    {
        "country": "US",
        "currency": "USD",
        "tax_name": "Sales tax",
        "tax_rates": ["0", "6.25", "7", "8.875"],
        "price_scale": "1",
        "legal_suffix": "Inc.",
    },
    {
        "country": "DE",
        "currency": "EUR",
        "tax_name": "VAT",
        "tax_rates": ["19"],
        "price_scale": "0.92",
        "legal_suffix": "GmbH",
    },
    {
        "country": "NL",
        "currency": "EUR",
        "tax_name": "VAT",
        "tax_rates": ["21"],
        "price_scale": "0.92",
        "legal_suffix": "B.V.",
    },
    {
        "country": "GB",
        "currency": "GBP",
        "tax_name": "VAT",
        "tax_rates": ["20"],
        "price_scale": "0.79",
        "legal_suffix": "Ltd",
    },
    {
        "country": "IN",
        "currency": "INR",
        "tax_name": "GST",
        "tax_rates": ["18"],
        "price_scale": "83",
        "legal_suffix": "Pvt Ltd",
    },
]

# Rates a mis-taxed invoice may apply instead of the contract rate.
WRONG_TAX_RATES = ["0", "5", "6.25", "7.5", "8.875", "10", "12", "18", "19", "20", "21"]

PAYMENT_TERMS: list[dict] = [
    {"label": "Net 30", "discount_pct": "0", "discount_days": 0, "net_days": 30},
    {"label": "Net 45", "discount_pct": "0", "discount_days": 0, "net_days": 45},
    {"label": "Net 60", "discount_pct": "0", "discount_days": 0, "net_days": 60},
    {"label": "2/10 Net 30", "discount_pct": "2", "discount_days": 10, "net_days": 30},
    {"label": "1/10 Net 30", "discount_pct": "1", "discount_days": 10, "net_days": 30},
    {"label": "1.5/15 Net 45", "discount_pct": "1.5", "discount_days": 15, "net_days": 45},
    {"label": "3/10 Net 60", "discount_pct": "3", "discount_days": 10, "net_days": 60},
    {"label": "0.5/10 Net 30", "discount_pct": "0.5", "discount_days": 10, "net_days": 30},
    {"label": "2/15 Net 45", "discount_pct": "2", "discount_days": 15, "net_days": 45},
]

CHARGE_DESCRIPTIONS = {
    "FREIGHT": "Freight - ground",
    "FUEL_SURCHARGE": "Fuel surcharge",
    "HANDLING": "Handling fee",
    "EXPEDITE_FEE": "Expedited shipping",
    "SMALL_ORDER_FEE": "Small order fee",
}
UNAPPROVED_CHARGE_TYPES = ["FUEL_SURCHARGE", "HANDLING", "EXPEDITE_FEE", "SMALL_ORDER_FEE"]
