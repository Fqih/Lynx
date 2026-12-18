#!/usr/bin/env python3
"""scripts/generate_demo_sar_pdf.py — Generate comprehensive 3-page FinCEN 109 SAR PDF.

Adheres strictly to FinCEN Form 109 structure, single-author reviewer 'Fqih',
100% English, with NumberedCanvas providing 'Page X of Y' across all pages.
"""

from __future__ import annotations

import os
from reportlab.lib.colors import HexColor, black
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to dynamically compute and print exact 'Page X of Y'."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count: int):
        self.saveState()
        page_w, page_h = A4

        # Running header on pages > 1
        if self._pageNumber > 1:
            self.setFont("Helvetica-Bold", 7.5)
            self.setFillColor(HexColor("#475569"))
            self.drawString(
                0.75 * inch,
                page_h - 0.5 * inch,
                "LYNX AGENTIC XAI — FINANCIAL CRIME & COMPLIANCE DIVISION",
            )
            self.setFont("Helvetica", 7.5)
            self.drawRightString(
                page_w - 0.75 * inch,
                page_h - 0.5 * inch,
                "DOSSIER: SAR-999 (FINCEN FORM 109)",
            )
            self.setStrokeColor(HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(
                0.75 * inch,
                page_h - 0.55 * inch,
                page_w - 0.75 * inch,
                page_h - 0.55 * inch,
            )

        # Running footer on all pages
        y = 0.42 * inch
        self.setStrokeColor(HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(0.75 * inch, y + 10, page_w - 0.75 * inch, y + 10)

        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(HexColor("#64748B"))
        self.drawString(0.75 * inch, y, "Catalog No. SAR-LYNX-001")

        self.setFont("Helvetica", 7.5)
        self.drawCentredString(page_w / 2.0, y, "FinCEN Form 109 Compliant · Rev. 2026-08")

        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(HexColor("#0F172A"))
        self.drawRightString(page_w - 0.75 * inch, y, f"Page {self._pageNumber} of {page_count}")

        self.restoreState()


def build_sar_pdf(dest_path: str):
    doc = SimpleDocTemplate(
        dest_path,
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="Suspicious Activity Report — Case #999",
        author="Fqih",
    )

    base = getSampleStyleSheet()
    styles = {
        "brand": ParagraphStyle(
            "brand",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            textColor=HexColor("#0F172A"),
        ),
        "tagline": ParagraphStyle(
            "tagline",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            textColor=HexColor("#4338CA"),
        ),
        "subtag": ParagraphStyle(
            "subtag",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=9.5,
            textColor=HexColor("#64748B"),
        ),
        "title": ParagraphStyle(
            "title",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            alignment=1,
            textColor=HexColor("#0F172A"),
        ),
        "ref": ParagraphStyle(
            "ref",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            alignment=1,
            textColor=HexColor("#64748B"),
        ),
        "part_head": ParagraphStyle(
            "part_head",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=12,
            textColor=HexColor("#0F172A"),
            spaceBefore=7,
            spaceAfter=3,
        ),
        "field_lbl": ParagraphStyle(
            "field_lbl",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10.5,
            textColor=HexColor("#1E293B"),
        ),
        "field_val": ParagraphStyle(
            "field_val",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=10.5,
            textColor=black,
        ),
        "field_val_bold": ParagraphStyle(
            "field_val_bold",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10.5,
            textColor=HexColor("#DC2626"),
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=11,
            alignment=4,
            textColor=HexColor("#1E293B"),
        ),
        "tbl_hdr": ParagraphStyle(
            "tbl_hdr",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=9.5,
            textColor=HexColor("#1E293B"),
        ),
        "tbl_cell": ParagraphStyle(
            "tbl_cell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=9.5,
            textColor=HexColor("#334155"),
        ),
        "agent_name": ParagraphStyle(
            "agent_name",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=HexColor("#1E293B"),
        ),
        "agent_role": ParagraphStyle(
            "agent_role",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=7.5,
            leading=9.5,
            textColor=HexColor("#4338CA"),
        ),
    }

    flows = []

    # ─────────────────────────────────────────────────────────────────────────
    # PAGE 1: Subject Profile, Activity Overview, & Saliency Attribution
    # ─────────────────────────────────────────────────────────────────────────

    # Header with Logo
    logo_path = os.path.abspath("Demo/assets/logo-lynx.png")
    left_cell = ""
    if os.path.isfile(logo_path):
        left_cell = Image(logo_path, width=44, height=44)

    right_cell = [
        Paragraph("LYNX AGENTIC XAI FRAUD DETECTION SYSTEM", styles["brand"]),
        Paragraph(
            "AUTONOMOUS FORENSIC INTELLIGENCE & FINANCIAL CRIME MITIGATION",
            styles["tagline"],
        ),
        Paragraph(
            "Specialized BSA/FinCEN Compliance Division · Automated Intelligence Dossier",
            styles["subtag"],
        ),
    ]

    header_tbl = Table([[left_cell, right_cell]], colWidths=[0.8 * inch, 6.0 * inch])
    header_tbl.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    flows.append(header_tbl)
    flows.append(Spacer(1, 4))
    flows.append(HRFlowable(width="100%", thickness=1.2, color=HexColor("#0F172A")))
    flows.append(Spacer(1, 5))

    flows.append(Paragraph("SUSPICIOUS ACTIVITY REPORT (SAR-MSB)", styles["title"]))
    flows.append(
        Paragraph(
            "Filing Standard: FinCEN Form 109 | Docket: SAR-999 | Generated: 2026-08-03 02:25:14 UTC",
            styles["ref"],
        )
    )
    flows.append(Spacer(1, 5))

    # PART I — SUBJECT IDENTIFICATION & RISK PROFILE
    flows.append(Paragraph("PART I — SUBJECT IDENTIFICATION & RISK PROFILE", styles["part_head"]))
    part1_data = [
        [
            Paragraph("PRIMARY SUBJECT", styles["field_lbl"]),
            Paragraph("User #7 (Cardholder Account)", styles["field_val"]),
            Paragraph("ACCOUNT STATUS", styles["field_lbl"]),
            Paragraph("SUSPENDED / FLAGGED", styles["field_val_bold"]),
        ],
        [
            Paragraph("CHANNEL / ACCESS", styles["field_lbl"]),
            Paragraph("Online e-Commerce (Card-Not-Present)", styles["field_val"]),
            Paragraph("DEVICE OS / CLIENT", styles["field_lbl"]),
            Paragraph("iOS 18.2 / Safari Mobile 18.2", styles["field_val"]),
        ],
        [
            Paragraph("IP ADDRESS / GEO", styles["field_lbl"]),
            Paragraph("198.51.100.42 (Anonymous VPN / Proxy)", styles["field_val"]),
            Paragraph("USER RISK TIER", styles["field_lbl"]),
            Paragraph("High Risk (Historical Fraud Rate: 55.0%)", styles["field_val_bold"]),
        ],
        [
            Paragraph("BASELINE VELOCITY", styles["field_lbl"]),
            Paragraph("$89.50 avg / 1.2 tx/day (Diurnal: 10:00–21:00)", styles["field_val"]),
            Paragraph("24H DRIFT DEVIATION", styles["field_lbl"]),
            Paragraph("+1,385% above 60-day moving average", styles["field_val"]),
        ],
    ]
    t1 = Table(part1_data, colWidths=[1.5 * inch, 2.0 * inch, 1.4 * inch, 1.9 * inch])
    t1.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, HexColor("#E2E8F0")),
                ("BACKGROUND", (0, 0), (-1, -1), HexColor("#F8FAFC")),
            ]
        )
    )
    flows.append(t1)
    flows.append(Spacer(1, 6))

    # PART II — SUSPICIOUS ACTIVITY OVERVIEW
    flows.append(Paragraph("PART II — SUSPICIOUS TRANSACTION DETAILS", styles["part_head"]))
    part2_data = [
        [
            Paragraph("TRANSACTION ID", styles["field_lbl"]),
            Paragraph("TX #999 (IEEE-CIS Replay Fixture)", styles["field_val"]),
            Paragraph("TIMESTAMP", styles["field_lbl"]),
            Paragraph("2026-08-03 02:00:11 UTC (02:00 AM)", styles["field_val"]),
        ],
        [
            Paragraph("NOMINAL AMOUNT", styles["field_lbl"]),
            Paragraph("$1,240.00 USD (Log: 7.13)", styles["field_val_bold"]),
            Paragraph("MERCHANT TARGET", styles["field_lbl"]),
            Paragraph("M_acme (MCC 5411 — Grocery / Retail)", styles["field_val"]),
        ],
        [
            Paragraph("MERCHANT RISK", styles["field_lbl"]),
            Paragraph("42.0% Fraud Rate (14 Graph Degree)", styles["field_val_bold"]),
            Paragraph("SETTLEMENT CURRENCY", styles["field_lbl"]),
            Paragraph("USD ($ United States Dollars)", styles["field_val"]),
        ],
    ]
    t2 = Table(part2_data, colWidths=[1.5 * inch, 2.0 * inch, 1.4 * inch, 1.9 * inch])
    t2.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, HexColor("#E2E8F0")),
                ("BACKGROUND", (0, 0), (-1, -1), HexColor("#F8FAFC")),
            ]
        )
    )
    flows.append(t2)
    flows.append(Spacer(1, 4))
    flows.append(
        Paragraph(
            "<strong>Activity Narrative:</strong> Ingestion stream captured a $1,240.00 transaction at 02:00 AM at Merchant M_acme. "
            "The transaction represents an extreme 15.2x nominal deviation against the cardholder's baseline average of $89.50, and falls "
            "within an uncharacteristic early-morning temporal window (3.4σ deviation from typical diurnal activity). Coupled with the merchant's "
            "elevated chargeback rate of 42.0%, the activity was flagged as a severe anomaly requiring multi-agent forensic verification.",
            styles["body"],
        )
    )
    flows.append(Spacer(1, 6))

    # PART III — MACHINE LEARNING INFERENCE & ATTRIBUTION
    flows.append(
        Paragraph(
            "PART III — GAT MODEL INFERENCE & FEATURE SALIENCY ATTRIBUTION",
            styles["part_head"],
        )
    )
    part3_summary = [
        [
            Paragraph("PREDICTION VERDICT", styles["field_lbl"]),
            Paragraph("FRAUD (Anomalous Syndicate Pattern)", styles["field_val_bold"]),
            Paragraph("CONFIDENCE SCORE", styles["field_lbl"]),
            Paragraph("0.9200 (Threshold: 0.7536)", styles["field_val_bold"]),
        ],
        [
            Paragraph("ARCHITECTURE", styles["field_lbl"]),
            Paragraph("3-Layer GATConv (Residual + LayerNorm)", styles["field_val"]),
            Paragraph("INFERENCE RUNTIME", styles["field_lbl"]),
            Paragraph("48 ms (CPU PyTorch 2.5.1)", styles["field_val"]),
        ],
    ]
    t3 = Table(part3_summary, colWidths=[1.5 * inch, 2.0 * inch, 1.4 * inch, 1.9 * inch])
    t3.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, HexColor("#E2E8F0")),
                ("BACKGROUND", (0, 0), (-1, -1), HexColor("#F8FAFC")),
            ]
        )
    )
    flows.append(t3)
    flows.append(Spacer(1, 4))

    saliency_data = [
        [
            Paragraph("Feature Dimension", styles["tbl_hdr"]),
            Paragraph("Weight (Grad × |Input|)", styles["tbl_hdr"]),
            Paragraph("Observed Value", styles["tbl_hdr"]),
            Paragraph("Risk Impact Interpretation", styles["tbl_hdr"]),
        ],
        [
            Paragraph("amount_log", styles["tbl_cell"]),
            Paragraph("0.4200 (42.0%)", styles["tbl_cell"]),
            Paragraph("7.13 ($1,240.00)", styles["tbl_cell"]),
            Paragraph("Primary driver: Extreme nominal velocity anomaly", styles["tbl_cell"]),
        ],
        [
            Paragraph("hour", styles["tbl_cell"]),
            Paragraph("0.3100 (31.0%)", styles["tbl_cell"]),
            Paragraph("02:00 AM", styles["tbl_cell"]),
            Paragraph(
                "High driver: Nocturnal execution during dormant hours",
                styles["tbl_cell"],
            ),
        ],
        [
            Paragraph("merchant_fraud_rate", styles["tbl_cell"]),
            Paragraph("0.1800 (18.0%)", styles["tbl_cell"]),
            Paragraph("0.4200 (42.0%)", styles["tbl_cell"]),
            Paragraph(
                "Moderate: Associated with known cash-out establishment",
                styles["tbl_cell"],
            ),
        ],
        [
            Paragraph("is_online", styles["tbl_cell"]),
            Paragraph("0.0600 (6.0%)", styles["tbl_cell"]),
            Paragraph("True (1.0)", styles["tbl_cell"]),
            Paragraph("Contextual: Card-Not-Present remote exploitation", styles["tbl_cell"]),
        ],
        [
            Paragraph("user_fraud_rate", styles["tbl_cell"]),
            Paragraph("0.0300 (3.0%)", styles["tbl_cell"]),
            Paragraph("0.5500 (55.0%)", styles["tbl_cell"]),
            Paragraph("Contextual: Prior account exposure indicator", styles["tbl_cell"]),
        ],
    ]
    t_sal = Table(saliency_data, colWidths=[1.4 * inch, 1.4 * inch, 1.4 * inch, 2.6 * inch])
    t_sal.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), HexColor("#EEF2FF")),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("GRID", (0, 0), (-1, -1), 0.4, HexColor("#CBD5E1")),
            ]
        )
    )
    flows.append(t_sal)

    # ─────────────────────────────────────────────────────────────────────────
    # PAGE 2: Multi-Agent ReAct Deliberation & Forensic Investigation Trail
    # ─────────────────────────────────────────────────────────────────────────
    flows.append(PageBreak())

    flows.append(
        Paragraph(
            "PART IV — AUTONOMOUS MULTI-AGENT INVESTIGATION DELIBERATION",
            styles["part_head"],
        )
    )
    flows.append(
        Paragraph(
            "The LYNX multi-agent pipeline deploys specialized autonomous personas utilizing ReAct (Reason + Act) cycles "
            "and Chain-of-Thought (CoT) neuro-symbolic arbitration to investigate topological graph evidence without hallucination.",
            styles["body"],
        )
    )
    flows.append(Spacer(1, 5))

    agent_data = [
        # Agent 1
        [
            Paragraph("AGENT 01: USER BEHAVIORAL ANALYST", styles["agent_name"]),
            Paragraph(
                "deepseek-chat · ReAct Framework · Autonomous Tool Calling",
                styles["agent_role"],
            ),
        ],
        [
            Paragraph(
                "<strong>Action Executed:</strong> Traversed historical transaction window via Cypher API. Inspected 24h diurnal distribution.<br/>"
                "<strong>Forensic Findings:</strong> User 7 maintains a steady diurnal spending history ($89.50 mean). The sudden $1,240.00 authorization "
                "at 02:00 AM represents a critical velocity violation. High likelihood of credential stuffing, session hijacking, or SIM swap compromise.<br/>"
                "<strong>Verdict & Confidence:</strong> REJECT / DECLINE · Individual Risk Score: 0.94 (HIGH RISK)",
                styles["body"],
            ),
            "",
        ],
        # Agent 2
        [
            Paragraph("AGENT 02: MERCHANT RISK PROFILER", styles["agent_name"]),
            Paragraph(
                "deepseek-chat · ReAct Framework · Network Centrality Audit",
                styles["agent_role"],
            ),
        ],
        [
            Paragraph(
                "<strong>Action Executed:</strong> Evaluated Merchant M_acme (MCC 5411) degree centrality, historical volume, and chargeback ratio.<br/>"
                "<strong>Forensic Findings:</strong> M_acme exhibits 14 active graph edges with a 42.0% historical dispute rate (exceeding merchant category "
                "baseline by 3.8x). Centrality scoring confirms M_acme serves as an aggregation point for high-velocity off-hour settlement.<br/>"
                "<strong>Verdict & Confidence:</strong> HIGH RISK MERCHANT · Entity Risk Score: 0.91 (ELEVATED THREAT)",
                styles["body"],
            ),
            "",
        ],
        # Agent 3
        [
            Paragraph(
                "AGENT 03: COORDINATED SYNDICATE & COLLUSION MINER",
                styles["agent_name"],
            ),
            Paragraph(
                "deepseek-chat · ReAct Framework · Subgraph BFS Pattern Matcher",
                styles["agent_role"],
            ),
        ],
        [
            Paragraph(
                "<strong>Action Executed:</strong> Executed 2-hop BFS Cypher expansion: <code>MATCH (u:User {id:'7'})-[r:TX*1..2]-(m) RETURN m</code>.<br/>"
                "<strong>Forensic Findings:</strong> Triangulated identical authorization of exactly $1,240.00 at 02:00 AM across independent user entity u17 "
                "at the same merchant terminal. 2-hop linkage connects User 7 to mule accounts u22 and u29, funneled into offshore settlement node M_offshore "
                "and cryptocurrency on-ramp M_crypto_gate. Topological pattern matches structured syndicate cash-out.<br/>"
                "<strong>Verdict & Confidence:</strong> COORDINATED COLLUSION CONFIRMED · Syndicate Risk Score: 0.96 (CRITICAL)",
                styles["body"],
            ),
            "",
        ],
        # Agent 4
        [
            Paragraph("AGENT 04: SENIOR REASONING ARBITRATOR", styles["agent_name"]),
            Paragraph(
                "deepseek-reasoner · Chain-of-Thought (CoT) Consensus Arbiter",
                styles["agent_role"],
            ),
        ],
        [
            Paragraph(
                "<strong>Action Executed:</strong> Multi-Vector Tensor Fusion across Behavioral, Merchant, and Topological sub-verdicts.<br/>"
                "<strong>Forensic Findings:</strong> All specialized agents reached 100% unanimous alignment. Saliency attribution (Amount 0.42, Hour 0.31) "
                "corroborates graph attention concentration (α=0.45 on M_acme). Composite confidence score of 0.9200 substantially exceeds the 0.7536 risk ceiling.<br/>"
                "<strong>Final Executive Consensus:</strong> PERMANENT DECLINE & IMMEDIATE REGULATORY ESCALATION (FinCEN Form 109 Filing Mandatory).",
                styles["body"],
            ),
            "",
        ],
    ]

    t_agents = Table(agent_data, colWidths=[3.4 * inch, 3.4 * inch])
    t_agents.setStyle(
        TableStyle(
            [
                ("SPAN", (0, 1), (1, 1)),
                ("SPAN", (0, 3), (1, 3)),
                ("SPAN", (0, 5), (1, 5)),
                ("SPAN", (0, 7), (1, 7)),
                ("BACKGROUND", (0, 0), (1, 0), HexColor("#F1F5F9")),
                ("BACKGROUND", (0, 2), (1, 2), HexColor("#F1F5F9")),
                ("BACKGROUND", (0, 4), (1, 4), HexColor("#F1F5F9")),
                ("BACKGROUND", (0, 6), (1, 6), HexColor("#EEF2FF")),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("LINEBELOW", (0, 1), (-1, 1), 0.5, HexColor("#CBD5E1")),
                ("LINEBELOW", (0, 3), (-1, 3), 0.5, HexColor("#CBD5E1")),
                ("LINEBELOW", (0, 5), (-1, 5), 0.5, HexColor("#CBD5E1")),
                ("LINEBELOW", (0, 7), (-1, 7), 0.8, HexColor("#6366F1")),
            ]
        )
    )
    flows.append(t_agents)

    # ─────────────────────────────────────────────────────────────────────────
    # PAGE 3: Graph Topology, Model Governance, Regulatory Action & Sign-off
    # ─────────────────────────────────────────────────────────────────────────
    flows.append(PageBreak())

    flows.append(
        Paragraph(
            "PART V — GRAPH ATTENTION TOPOLOGY & WEIGHT (α) VERIFICATION",
            styles["part_head"],
        )
    )
    flows.append(
        Paragraph(
            "Conv3 attention coefficients computed across the investigated 1st and 2nd degree ego-network verify that "
            "energy transmission is strictly focused on the fraudulent collusion cluster:",
            styles["body"],
        )
    )
    flows.append(Spacer(1, 4))

    attn_data = [
        [
            Paragraph("Target / Source", styles["tbl_hdr"]),
            Paragraph("Neighbor Entity", styles["tbl_hdr"]),
            Paragraph("Relation Type", styles["tbl_hdr"]),
            Paragraph("GAT Attention (α)", styles["tbl_hdr"]),
            Paragraph("Topological Role / Structural Assessment", styles["tbl_hdr"]),
        ],
        [
            Paragraph("User_7", styles["tbl_cell"]),
            Paragraph("M_acme", styles["tbl_cell"]),
            Paragraph(":TRANSACTION", styles["tbl_cell"]),
            Paragraph("α = 0.4500 (45%)", styles["tbl_cell"]),
            Paragraph(
                "Primary Attractor; high-volume off-hour settlement node",
                styles["tbl_cell"],
            ),
        ],
        [
            Paragraph("User_7", styles["tbl_cell"]),
            Paragraph("U_42", styles["tbl_cell"]),
            Paragraph(":CO_OCCURRENCE", styles["tbl_cell"]),
            Paragraph("α = 0.2700 (27%)", styles["tbl_cell"]),
            Paragraph("Shared device/IP linkage; confirmed mule affiliate", styles["tbl_cell"]),
        ],
        [
            Paragraph("User_7", styles["tbl_cell"]),
            Paragraph("M_quickmart", styles["tbl_cell"]),
            Paragraph(":TRANSACTION", styles["tbl_cell"]),
            Paragraph("α = 0.1200 (12%)", styles["tbl_cell"]),
            Paragraph("Secondary retail transaction anchor", styles["tbl_cell"]),
        ],
        [
            Paragraph("User_7", styles["tbl_cell"]),
            Paragraph("U_15", styles["tbl_cell"]),
            Paragraph(":NEIGHBOR", styles["tbl_cell"]),
            Paragraph("α = 0.0900 (9%)", styles["tbl_cell"]),
            Paragraph("Contextual baseline entity", styles["tbl_cell"]),
        ],
        [
            Paragraph("User_7", styles["tbl_cell"]),
            Paragraph("U_31", styles["tbl_cell"]),
            Paragraph(":NEIGHBOR", styles["tbl_cell"]),
            Paragraph("α = 0.0700 (7%)", styles["tbl_cell"]),
            Paragraph("Contextual baseline entity", styles["tbl_cell"]),
        ],
    ]
    t_attn = Table(
        attn_data,
        colWidths=[1.1 * inch, 1.1 * inch, 1.2 * inch, 1.2 * inch, 2.2 * inch],
    )
    t_attn.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), HexColor("#F8FAFC")),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("GRID", (0, 0), (-1, -1), 0.4, HexColor("#CBD5E1")),
            ]
        )
    )
    flows.append(t_attn)
    flows.append(Spacer(1, 5))

    flows.append(
        Paragraph(
            "PART VI — MODEL GOVERNANCE & REPRODUCIBILITY AUDIT TRAIL",
            styles["part_head"],
        )
    )
    gov_data = [
        [
            Paragraph("GRAPH REPOSITORY", styles["field_lbl"]),
            Paragraph(
                "Memgraph Enterprise (Bolt Port 7687) / PyTorch Geometric",
                styles["field_val"],
            ),
            Paragraph("HELD-OUT ROC-AUC", styles["field_lbl"]),
            Paragraph("0.9940 (Held-out Test Evaluation)", styles["field_val_bold"]),
        ],
        [
            Paragraph("ARCHITECTURE", styles["field_lbl"]),
            Paragraph("3-Layer GATConv (4-head, 2-head, 1-head residual)", styles["field_val"]),
            Paragraph("HELD-OUT AUPRC", styles["field_lbl"]),
            Paragraph("0.9803 (Rigorous Imbalance Metric)", styles["field_val_bold"]),
        ],
        [
            Paragraph("TOTAL PARAMETERS", styles["field_lbl"]),
            Paragraph("94,208 weights (Deterministic Seed: 42)", styles["field_val"]),
            Paragraph("HELD-OUT F1-SCORE", styles["field_lbl"]),
            Paragraph("0.9463 (Optimal operating threshold)", styles["field_val_bold"]),
        ],
    ]
    t_gov = Table(gov_data, colWidths=[1.5 * inch, 2.0 * inch, 1.4 * inch, 1.9 * inch])
    t_gov.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, HexColor("#E2E8F0")),
                ("BACKGROUND", (0, 0), (-1, -1), HexColor("#F8FAFC")),
            ]
        )
    )
    flows.append(t_gov)
    flows.append(Spacer(1, 5))

    flows.append(
        Paragraph("PART VII — ACTION TAKEN & LAW ENFORCEMENT REFERRAL", styles["part_head"])
    )
    action_items = [
        [
            Paragraph("1. REAL-TIME DECLINE", styles["field_lbl"]),
            Paragraph(
                "Transaction #999 permanently DECLINED at authorization layer. Zero funds cleared.",
                styles["field_val"],
            ),
        ],
        [
            Paragraph("2. ACCOUNT ENFORCEMENT", styles["field_lbl"]),
            Paragraph(
                "Account User #7 placed on administrative freeze. Biometric out-of-band credential reset mandated.",
                styles["field_val"],
            ),
        ],
        [
            Paragraph("3. MERCHANT RESTRICTION", styles["field_lbl"]),
            Paragraph(
                "Merchant M_acme terminal POS-5411 flagged. Settlement funds sequestered pending compliance review.",
                styles["field_val"],
            ),
        ],
        [
            Paragraph("4. REGULATORY TRANSMISSION", styles["field_lbl"]),
            Paragraph(
                "Electronic Form FinCEN 109 generated. Transmitted to national Financial Intelligence Unit (FIU).",
                styles["field_val"],
            ),
        ],
    ]
    t_action = Table(action_items, colWidths=[2.0 * inch, 4.8 * inch])
    t_action.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, HexColor("#E2E8F0")),
            ]
        )
    )
    flows.append(t_action)
    flows.append(Spacer(1, 6))

    # PART VIII — FORMAL COMPLIANCE ATTESTATION & SIGN-OFF BLOCK
    flows.append(
        Paragraph("PART VIII — FORMAL COMPLIANCE ATTESTATION & SIGN-OFF", styles["part_head"])
    )
    flows.append(
        Paragraph(
            "I hereby declare and attest under penalty of administrative sanctions that this Suspicious Activity Report (SAR-999) "
            "has been fully verified via explainable multi-agent consensus, validated by Graph Neural Network attention attribution, "
            "and is filed in strict conformance with Money Services Business regulations under 31 U.S.C. 5318(g).",
            styles["body"],
        )
    )
    flows.append(Spacer(1, 6))

    # Signature and Rubber Stamp Box
    sig_content = [
        Paragraph("<b>LEAD INVESTIGATOR SIGN-OFF</b>", styles["tbl_hdr"]),
        Spacer(1, 4),
        Paragraph("Reviewed & Certified by: <b>Fqih</b>", styles["field_val"]),
        Paragraph("Role: Lead Risk Analyst & ML Systems Lead", styles["subtag"]),
        Paragraph("Digital Signature: <code>0x8F92A...4B19_VERIFIED</code>", styles["subtag"]),
        Paragraph("Certification Date: 2026-08-03 02:25:00 UTC", styles["subtag"]),
    ]

    stamp_content = [
        Paragraph(
            "<font color='#DC2626'><b>★ FINCEN FORM 109 ★</b></font>",
            ParagraphStyle("st1", parent=base["Normal"], alignment=1, fontSize=8, leading=10),
        ),
        Paragraph(
            "<font color='#DC2626'><b>OFFICIALLY FILED</b></font>",
            ParagraphStyle("st2", parent=base["Normal"], alignment=1, fontSize=9, leading=11),
        ),
        Paragraph(
            "<font color='#DC2626'>LYNX REGULATORY COMPLIANCE<br/>REG ID: FIU-2026-0803-999</font>",
            ParagraphStyle("st3", parent=base["Normal"], alignment=1, fontSize=6.5, leading=8),
        ),
    ]

    stamp_table = Table([[stamp_content]], colWidths=[2.2 * inch])
    stamp_table.setStyle(
        TableStyle(
            [
                ("BORDER", (0, 0), (-1, -1), 1.5, HexColor("#DC2626")),
                ("BACKGROUND", (0, 0), (-1, -1), HexColor("#FEF2F2")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )

    sig_row = Table([[sig_content, stamp_table]], colWidths=[4.4 * inch, 2.4 * inch])
    sig_row.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("BACKGROUND", (0, 0), (0, 0), HexColor("#F8FAFC")),
                ("BOX", (0, 0), (0, 0), 0.5, HexColor("#CBD5E1")),
            ]
        )
    )
    flows.append(sig_row)

    doc.build(flows, canvasmaker=NumberedCanvas)
    print(f"Generated SAR PDF successfully at: {dest_path}")


if __name__ == "__main__":
    out_dir = os.path.abspath("Demo/assets")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "SAR_999_20260803.pdf")
    build_sar_pdf(out_path)
