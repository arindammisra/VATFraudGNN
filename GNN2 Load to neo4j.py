# -*- coding: utf-8 -*-
"""
Created on Thu Apr 16 05:43:11 2026

@author: arind
"""

"""
=============================================================================
VAT FRAUD DETECTION — NEO4J DATA LOADER
=============================================================================
Loads the synthetic CSV data into Neo4j Desktop, creating the full
property graph with:

  Node labels:
    (:Company)        — every supplier / buyer in the dataset
    (:Industry)       — NACE / SIC industry sector
    (:TaxAuthority)   — per-country tax body (HMRC, BZSt, DGFiP …)
    (:FraudNetwork)   — known carousel ring or shell network

  Relationship types:
    (c1)-[:SELLS_TO {tx attributes}]->(c2)
    (c)-[:REGISTERED_IN]->(ta:TaxAuthority)
    (c)-[:OPERATES_IN]->(i:Industry)
    (c1)-[:CONTROLS {ownership_pct}]->(c2)
    (c)-[:MEMBER_OF]->(fn:FraudNetwork)

Prerequisites:
  • Neo4j Desktop running with a local DBMS started.
  • A database named "vatfraud" created (or update NEO4J_DB below).
  • Python neo4j driver: pip install neo4j
  • CSV files in ./data/ (run 01_generate_synthetic_data.py first).
=============================================================================
"""

import sys
import time
import math
from pathlib import Path

import pandas as pd
from neo4j import GraphDatabase

# ── Connection settings — update to match your Neo4j Desktop DBMS ─────────────
NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "qwertyui"       # ← change to your password
NEO4J_DB       = "vatfraud"       # ← create this DB in Neo4j Desktop first
                                   #   (or use "neo4j" for the default DB)

DATA_DIR = Path("data")

# ── batch-write helper ─────────────────────────────────────────────────────────

TAX_AUTHORITIES = {
    "GB": "HMRC (UK)",
    "DE": "Bundeszentralamt für Steuern",
    "FR": "Direction Générale des Finances Publiques",
    "NL": "Belastingdienst",
    "ES": "Agencia Tributaria",
    "IT": "Agenzia delle Entrate",
    "PL": "Krajowa Administracja Skarbowa",
    "BE": "Service Public Fédéral Finances",
}


def batch_write(session, query: str, rows: list[dict], batch_size: int = 500,
                label: str = "") -> None:
    """Execute a parameterised Cypher query in batches."""
    total   = len(rows)
    batches = math.ceil(total / batch_size)
    for i in range(batches):
        chunk = rows[i * batch_size: (i + 1) * batch_size]
        session.run(query, rows=chunk)
        pct = min(100, round((i + 1) / batches * 100))
        print(f"\r      {label}: {pct:3d}%  ({min((i+1)*batch_size, total):,}/{total:,})",
              end="", flush=True)
    print()


def run_loader():
    print("━" * 70)
    print("  VAT FRAUD GRAPH — NEO4J LOADER")
    print("━" * 70)

    # ── verify data files ────────────────────────────────────────────────────
    required = ["companies.csv", "transactions.csv", "ownership.csv", "fraud_networks.csv"]
    for f in required:
        if not (DATA_DIR / f).exists():
            sys.exit(f"[ERROR] Missing: {DATA_DIR / f}  — run 01_generate_synthetic_data.py first.")

    df_companies = pd.read_csv(DATA_DIR / "companies.csv")
    df_tx        = pd.read_csv(DATA_DIR / "transactions.csv")
    df_ownership = pd.read_csv(DATA_DIR / "ownership.csv")
    df_networks  = pd.read_csv(DATA_DIR / "fraud_networks.csv")

    print(f"\n  Loaded CSVs:")
    print(f"    companies:    {len(df_companies):,}")
    print(f"    transactions: {len(df_tx):,}")
    print(f"    ownership:    {len(df_ownership):,}")
    print(f"    networks:     {len(df_networks):,}")

    # ── connect ───────────────────────────────────────────────────────────────
    print(f"\n  Connecting to Neo4j at {NEO4J_URI} …")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
        print("  ✓  Connected successfully.\n")
    except Exception as e:
        sys.exit(f"[ERROR] Cannot connect to Neo4j: {e}\n"
                 f"  Check NEO4J_URI / credentials and that your DBMS is running.")

    with driver.session(database=NEO4J_DB) as session:

        # ── STEP 1: Clear existing data ───────────────────────────────────────
        print("[STEP 1] Clearing existing data …")
        session.run("MATCH (n) DETACH DELETE n")
        print("         ✓  Database cleared.\n")

        # ── STEP 2: Constraints & indexes ────────────────────────────────────
        print("[STEP 2] Creating constraints and indexes …")
        constraints = [
            "CREATE CONSTRAINT company_id IF NOT EXISTS FOR (c:Company) REQUIRE c.company_id IS UNIQUE",
            "CREATE CONSTRAINT vat_number IF NOT EXISTS FOR (c:Company) REQUIRE c.vat_number IS UNIQUE",
            "CREATE CONSTRAINT industry_code IF NOT EXISTS FOR (i:Industry) REQUIRE i.code IS UNIQUE",
            "CREATE CONSTRAINT tax_auth IF NOT EXISTS FOR (t:TaxAuthority) REQUIRE t.country IS UNIQUE",
            "CREATE CONSTRAINT fraud_net IF NOT EXISTS FOR (f:FraudNetwork) REQUIRE f.network_id IS UNIQUE",
            "CREATE INDEX company_fraud IF NOT EXISTS FOR (c:Company) ON (c.is_fraudulent)",
            "CREATE INDEX company_country IF NOT EXISTS FOR (c:Company) ON (c.country)",
            "CREATE INDEX tx_date IF NOT EXISTS FOR ()-[r:SELLS_TO]-() ON (r.invoice_date)",
        ]
        for cql in constraints:
            try:
                session.run(cql)
            except Exception:
                pass   # already exists
        print("         ✓  Done.\n")

        # ── STEP 3: Industry nodes ────────────────────────────────────────────
        print("[STEP 3] Creating Industry nodes …")
        industry_rows = [
            {"code": code, "description": desc}
            for code, desc in {
                "5065": "Electronics wholesale",
                "5045": "Computer & peripheral equipment",
                "5169": "Chemical products wholesale",
                "5094": "Jewelry & silverware",
                "4911": "Electric services",
                "7372": "Software & IT services",
                "5040": "Professional equipment",
                "5900": "Retail – general merchandise",
                "6159": "Federal-sponsored credit",
            }.items()
        ]
        batch_write(session,
            "UNWIND $rows AS row "
            "MERGE (i:Industry {code: row.code}) "
            "SET i.description = row.description",
            industry_rows, label="Industry nodes")

        # ── STEP 4: TaxAuthority nodes ────────────────────────────────────────
        print("[STEP 4] Creating TaxAuthority nodes …")
        ta_rows = [{"country": k, "name": v} for k, v in TAX_AUTHORITIES.items()]
        batch_write(session,
            "UNWIND $rows AS row "
            "MERGE (t:TaxAuthority {country: row.country}) "
            "SET t.name = row.name",
            ta_rows, label="TaxAuthority nodes")

        # ── STEP 5: FraudNetwork nodes ────────────────────────────────────────
        print("[STEP 5] Creating FraudNetwork nodes …")
        net_rows = (
            df_networks[["network_id", "fraud_type", "ring_size"]]
            .drop_duplicates()
            .to_dict("records")
        )
        batch_write(session,
            "UNWIND $rows AS row "
            "MERGE (f:FraudNetwork {network_id: row.network_id}) "
            "SET f.fraud_type = row.fraud_type, f.ring_size = row.ring_size",
            net_rows, label="FraudNetwork nodes")

        # ── STEP 6: Company nodes ─────────────────────────────────────────────
        print("[STEP 6] Creating Company nodes …")
        company_rows = df_companies.to_dict("records")
        batch_write(session, """
            UNWIND $rows AS row
            MERGE (c:Company {company_id: row.company_id})
            SET
              c.name                      = row.name,
              c.vat_number                = row.vat_number,
              c.country                   = row.country,
              c.industry_code             = row.industry_code,
              c.industry_desc             = row.industry_desc,
              c.registration_date         = row.registration_date,
              c.company_age_days          = toInteger(row.company_age_days),
              c.employees                 = toInteger(row.employees),
              c.annual_turnover           = toFloat(row.annual_turnover),
              c.num_directors             = toInteger(row.num_directors),
              c.credit_score              = toInteger(row.credit_score),
              c.vat_rate                  = toFloat(row.vat_rate),
              c.filed_vat_returns         = toInteger(row.filed_vat_returns),
              c.vat_deregistered          = toBoolean(row.vat_deregistered),
              c.missing_trader            = toBoolean(row.missing_trader),
              c.avg_monthly_transactions  = toInteger(row.avg_monthly_transactions),
              c.cross_border_ratio        = toFloat(row.cross_border_ratio),
              c.currency                  = row.currency,
              c.is_fraudulent             = toBoolean(row.is_fraudulent),
              c.fraud_type                = row.fraud_type,
              c.total_sales_amount        = toFloat(row.total_sales_amount),
              c.num_sales_tx              = toInteger(row.num_sales_tx),
              c.avg_sale_amount           = toFloat(row.avg_sale_amount),
              c.max_sale_amount           = toFloat(row.max_sale_amount),
              c.total_purchase_amount     = toFloat(row.total_purchase_amount),
              c.num_purchase_tx           = toInteger(row.num_purchase_tx),
              c.unique_buyers             = toInteger(row.unique_buyers),
              c.unique_sellers            = toInteger(row.unique_sellers),
              c.total_vat_charged         = toFloat(row.total_vat_charged),
              c.total_vat_paid            = toFloat(row.total_vat_paid),
              c.vat_net_position          = toFloat(row.vat_net_position),
              c.rapid_growth_flag         = toBoolean(row.rapid_growth_flag)
        """, company_rows, batch_size=250, label="Company nodes")

        # Add :FraudCompany label for quick querying
        session.run(
            "MATCH (c:Company) WHERE c.is_fraudulent = true SET c:FraudCompany"
        )

        # ── STEP 7: Company → Industry relationships ──────────────────────────
        print("[STEP 7] Creating OPERATES_IN relationships …")
        batch_write(session,
            "UNWIND $rows AS row "
            "MATCH (c:Company {company_id: row.company_id}) "
            "MATCH (i:Industry {code: row.industry_code}) "
            "MERGE (c)-[:OPERATES_IN]->(i)",
            df_companies[["company_id", "industry_code"]].to_dict("records"),
            label="OPERATES_IN rels")

        # ── STEP 8: Company → TaxAuthority relationships ──────────────────────
        print("[STEP 8] Creating REGISTERED_IN relationships …")
        batch_write(session,
            "UNWIND $rows AS row "
            "MATCH (c:Company {company_id: row.company_id}) "
            "MATCH (t:TaxAuthority {country: row.country}) "
            "MERGE (c)-[:REGISTERED_IN]->(t)",
            df_companies[["company_id", "country"]].to_dict("records"),
            label="REGISTERED_IN rels")

        # ── STEP 9: SELLS_TO transaction relationships ────────────────────────
        print("[STEP 9] Creating SELLS_TO relationships …")
        tx_rows = df_tx.to_dict("records")
        batch_write(session, """
            UNWIND $rows AS row
            MATCH (s:Company {company_id: row.seller_id})
            MATCH (b:Company {company_id: row.buyer_id})
            CREATE (s)-[:SELLS_TO {
              transaction_id:   row.transaction_id,
              invoice_number:   row.invoice_number,
              base_amount:      toFloat(row.base_amount),
              vat_amount:       toFloat(row.vat_amount),
              total_amount:     toFloat(row.total_amount),
              vat_rate_applied: toFloat(row.vat_rate_applied),
              is_intra_eu:      toBoolean(row.is_intra_eu),
              invoice_date:     row.invoice_date,
              payment_days:     toInteger(row.payment_days),
              goods_category:   row.goods_category,
              is_fraudulent:    toBoolean(row.is_fraudulent),
              fraud_flag:       row.fraud_flag
            }]->(b)
        """, tx_rows, batch_size=500, label="SELLS_TO rels")

        # ── STEP 10: CONTROLS ownership relationships ─────────────────────────
        print("[STEP 10] Creating CONTROLS relationships …")
        if len(df_ownership) > 0:
            batch_write(session, """
                UNWIND $rows AS row
                MATCH (a:Company {company_id: row.controller_id})
                MATCH (b:Company {company_id: row.controlled_id})
                MERGE (a)-[:CONTROLS {
                  ownership_pct:     toFloat(row.ownership_pct),
                  relationship_type: row.relationship_type,
                  established_date:  row.established_date
                }]->(b)
            """, df_ownership.to_dict("records"), label="CONTROLS rels")

        # ── STEP 11: MEMBER_OF fraud network relationships ────────────────────
        print("[STEP 11] Creating MEMBER_OF relationships …")
        batch_write(session,
            "UNWIND $rows AS row "
            "MATCH (c:Company {company_id: row.company_id}) "
            "MATCH (f:FraudNetwork {network_id: row.network_id}) "
            "MERGE (c)-[:MEMBER_OF {fraud_type: row.fraud_type}]->(f)",
            df_networks.to_dict("records"),
            label="MEMBER_OF rels")

        # ── STEP 12: Verify ───────────────────────────────────────────────────
        print("\n[STEP 12] Verifying graph …")
        result = session.run("MATCH (n) RETURN labels(n)[0] AS label, count(n) AS cnt ORDER BY cnt DESC")
        print("\n  Node counts:")
        for rec in result:
            print(f"    {rec['label']:<20} {rec['cnt']:>6,}")

        result = session.run("MATCH ()-[r]->() RETURN type(r) AS rel_type, count(r) AS cnt ORDER BY cnt DESC")
        print("\n  Relationship counts:")
        for rec in result:
            print(f"    {rec['rel_type']:<20} {rec['cnt']:>6,}")

    driver.close()
    print(f"\n{'━'*70}")
    print("  GRAPH LOADING COMPLETE  ✓")
    print(f"{'━'*70}")
    print("\n  Open Neo4j Browser at http://localhost:7474")
    print("  and run the queries in 03_cypher_exploration.cypher")
    print(f"{'━'*70}\n")


if __name__ == "__main__":
    run_loader()