from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

DARK = RGBColor(0x1E, 0x29, 0x3B)
ACCENT = RGBColor(0x3B, 0x82, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_BG = RGBColor(0xF1, 0xF5, 0xF9)
GRAY = RGBColor(0x94, 0xA3, 0xB8)
DARK_TEXT = RGBColor(0x1E, 0x29, 0x3B)
CARD_BG = RGBColor(0x27, 0x36, 0x4D)

def add_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color

def add_shape(slide, left, top, width, height, color):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape

def add_round_shape(slide, left, top, width, height, color):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape

def add_text_box(slide, left, top, width, height, text, font_size=18, bold=False, color=DARK_TEXT, alignment=PP_ALIGN.LEFT, font_name="Calibri"):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.font.name = font_name
    p.alignment = alignment
    return txBox

def add_rich_text(slide, left, top, width, height, lines):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, (text, font_size, bold, color, space_after) in enumerate(lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = text
        p.font.size = Pt(font_size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.font.name = "Calibri"
        p.space_after = Pt(space_after)
    return txBox

def set_page_num(slide, num, total):
    add_text_box(slide, Inches(12.2), Inches(7.0), Inches(1), Inches(0.4), f"{num}/{total}", font_size=11, color=GRAY, alignment=PP_ALIGN.RIGHT)

def build_header(slide, title):
    add_shape(slide, Inches(0), Inches(0), prs.slide_width, Inches(1.2), DARK)
    add_text_box(slide, Inches(0.8), Inches(0.2), Inches(11), Inches(0.9), title, font_size=32, bold=True, color=WHITE)
    add_shape(slide, Inches(0.8), Inches(1.2), Inches(2), Inches(0.06), ACCENT)

def build_bullets(slide, items, left=0.8, top=1.5, width=11.5, height=3.0, font_size=20, color=DARK_TEXT, space_after=14):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = f"▸  {item}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = "Calibri"
        p.space_after = Pt(space_after)
    return txBox

def build_usecase_card(slide, logo, company, description, left, top, width, height):
    add_round_shape(slide, left, top, width, height, RGBColor(0xF8, 0xFA, 0xFC))
    add_shape(slide, left, top, Inches(0.06), height, ACCENT)
    add_rich_text(slide, Inches(left.inches + 0.3), top + Inches(0.1), width - Inches(0.4), height - Inches(0.2), [
        (f"{logo}  {company}", 17, True, DARK_TEXT, 4),
        (description, 14, False, GRAY, 0),
    ])

def build_slide_with_uses(title, bullets, uc_left, uc_right, slide_num, total):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, LIGHT_BG)
    build_header(slide, title)
    build_bullets(slide, bullets)
    add_shape(slide, Inches(0.8), Inches(4.7), Inches(11.5), Inches(0.02), RGBColor(0xCB, 0xD5, 0xE1))
    add_text_box(slide, Inches(0.8), Inches(4.85), Inches(3), Inches(0.4), "Real-World Implementations", font_size=16, bold=True, color=ACCENT)
    build_usecase_card(slide, uc_left[0], uc_left[1], uc_left[2], Inches(0.8), Inches(5.3), Inches(5.6), Inches(1.6))
    build_usecase_card(slide, uc_right[0], uc_right[1], uc_right[2], Inches(6.8), Inches(5.3), Inches(5.6), Inches(1.6))
    set_page_num(slide, slide_num, total)
    return slide

def build_deep_dive(title, left_title, left_items, right_title, right_items, slide_num, total):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, LIGHT_BG)
    build_header(slide, title)
    add_round_shape(slide, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.3), WHITE)
    add_shape(slide, Inches(0.8), Inches(1.6), Inches(5.6), Inches(0.06), ACCENT)
    add_text_box(slide, Inches(1.1), Inches(1.8), Inches(5), Inches(0.4), left_title, font_size=18, bold=True, color=DARK)
    build_bullets(slide, left_items, left=1.1, top=2.4, width=5, height=4.0, font_size=16, space_after=10)
    add_round_shape(slide, Inches(6.8), Inches(1.6), Inches(5.6), Inches(5.3), WHITE)
    add_shape(slide, Inches(6.8), Inches(1.6), Inches(5.6), Inches(0.06), ACCENT)
    add_text_box(slide, Inches(7.1), Inches(1.8), Inches(5), Inches(0.4), right_title, font_size=18, bold=True, color=DARK)
    build_bullets(slide, right_items, left=7.1, top=2.4, width=5, height=4.0, font_size=16, space_after=10)
    set_page_num(slide, slide_num, total)
    return slide

total = 15

# ========== TITLE ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, DARK)
add_shape(slide, Inches(0), Inches(2.8), prs.slide_width, Inches(0.06), ACCENT)
add_text_box(slide, Inches(1), Inches(1.2), Inches(11), Inches(1.5),
    "Agent Memory · Knowledge Engineering · Real-Time · Semantic Layers · Cost Control · MDM",
    font_size=38, bold=True, color=WHITE)
add_text_box(slide, Inches(1), Inches(3.2), Inches(11), Inches(1),
    "Building production-grade agentic systems with layered memory, streaming data, and governed knowledge",
    font_size=20, color=GRAY)
add_text_box(slide, Inches(1), Inches(5.5), Inches(11), Inches(0.6),
    "2026", font_size=16, color=GRAY)

# ========== 01: LAYERED AGENT MEMORY ==========
build_slide_with_uses(
    "01  Layered Agent Memory",
    ["Working memory — current conversation turns and immediate state",
     "Conversation summaries — compressed history across sessions",
     "Artifacts — code, documents, outputs the agent created or references",
     "Long-term preferences — user-level stored facts and configurations",
     "Episodic + semantic stores with retrieval-augmented memory APIs"],
    ("🧠", "Google Gemini 2026", "Memory API with conversation summarization and user preference storage. Episodic memory captures past interactions; semantic memory retains facts across sessions with automatic refresh."),
    ("💬", "OpenAI ChatGPT", "Memory across sessions remembers facts, preferences, and artifacts. Custom instructions serve as persistent preferences; conversation summaries compress multi-turn history."),
    2, total)

# ========== 01b: DEEP DIVE ==========
build_deep_dive(
    "01b  Memory Architecture — Deep Dive",
    "Memory Tiers & Storage",
    ["Working memory — sliding window of last N turns (in-context)",
     "Conversation summaries — LLM-generated after each session; stored in vector DB",
     "Episodic memory — past sessions indexed by time + topic; retrieved on semantic match",
     "Semantic memory — extracted facts, user preferences, knowledge triples",
     "Artifact store — files, images, code outputs with versioning + provenance",
     "2026 memory APIs — standardized read/write/update/delete with TTL policies"],
    "Retrieval & Eviction Patterns",
    ["Active recall — agent proactively retrieves relevant episodic memories at turn start",
     "Importance scoring — each memory tagged with relevance weight; low-scoring evicted",
     "Time-decay weighting — recent memories score higher; older ones fade",
     "Cross-session stitching — merge preferences across conversations via entity resolution",
     "Memory conflict resolution — LLM evaluates contradictory stored facts against new evidence",
     "mem0 / MemGPT / Letta — open-source agent memory layer implementations"],
    3, total)

# ========== 02: KNOWLEDGE-BASE ENGINEERING ==========
build_slide_with_uses(
    "02  Knowledge-Base Engineering",
    ["Ingestion pipelines — crawl, parse, clean, chunk, embed",
     "Chunk + embed — semantic chunking strategies and embedding model selection",
     "Refresh / versioning — incremental updates, CDC, version-tracked indices",
     "Retrieval evals — context precision, context recall, MRR, NDCG"],
    ("🔍", "Glean", "Enterprise knowledge indexing across 100+ SaaS connectors. Ingestion pipelines crawl, chunk, and embed with automatic refresh on doc changes. Retrieval evals track p@5 and MRR per connector."),
    ("📊", "MongoDB + OpenAI", "RAG evaluation framework using context precision and recall. Atlas vector search with change streams for real-time index updates; eval harness measures hit rate and answer faithfulness."),
    4, total)

# ========== 02b: DEEP DIVE ==========
build_deep_dive(
    "02b  Knowledge-Base Engineering — Deep Dive",
    "Ingestion Pipeline Design",
    ["Source connectors — REST APIs, webhooks, DB change streams, file watchers",
     "Document parsing — PDF, HTML, Markdown, code, spreadsheets; OCR for scanned docs",
     "Clean & normalize — dedup, boilerplate removal, Unicode normalization",
     "Semantic chunking — NLP-driven sentence boundaries, table-aware splitting",
     "Embedding generation — batch inference with caching; model per content type",
     "Index write — upsert with version metadata for rollback capability"],
    "Retrieval Evaluation Metrics",
    ["Context Precision — fraction of retrieved docs that are relevant (↑ is good)",
     "Context Recall — fraction of relevant docs that were retrieved (↑ is good)",
     "MRR (Mean Reciprocal Rank) — rank of first relevant result",
     "NDCG@K — graded relevance with position discounting",
     "Hit Rate — whether at least one relevant doc is in top-K",
     "Faithfulness — LLM-judged consistency between answer and retrieved context"],
    5, total)

# ========== 03: REAL-TIME & EVENT-DRIVEN ==========
build_slide_with_uses(
    "03  Real-Time & Event-Driven Data",
    ["Streaming events into agents via webhooks and message queues",
     "Reacting to a business event the moment it happens",
     "Event schemas, idempotency, and exactly-once processing"],
    ("💳", "Stripe", "Webhook-driven fraud detection agent. Payment events stream into a queue; agent evaluates transaction velocity, device fingerprint, and historical patterns — blocks or flags in < 200ms."),
    ("🚗", "Uber", "Real-time dispatch agent consuming GPS + trip events from Kafka. Agent re-plans driver allocation on surge detection, cancellations, and ETA drift — sub-second decision loop."),
    6, total)

# ========== 03b: DEEP DIVE ==========
build_deep_dive(
    "03b  Event-Driven Architecture — Deep Dive",
    "Streaming Infrastructure",
    ["Event sources — webhooks (Stripe, Twilio, GitHub), CDC (Debezium + Kafka), IoT streams",
     "Message brokers — Kafka (durable, replayable), RabbitMQ (routing), Redis Streams (low-latency)",
     "Event schemas — Avro / Protobuf with Schema Registry for evolution safety",
     "Webhook ingestion — signature verification, retry logic, dead-letter queues",
     "Serverless triggers — AWS Lambda / Cloud Functions on SQS / Pub-Sub",
     "Stateful processing — Kafka Streams / Flink for windowed aggregations"],
    "Agent Reaction Patterns",
    ["Event → trigger → retrieve → act — agent wakes on event, retrieves context, executes action",
     "Windowed aggregation — accumulate events over time window, then trigger agent (e.g., 10 fraud flags in 60s)",
     "Idempotency keys — dedup agent execution on duplicate events",
     "Exactly-once semantics — Kafka transactional producer + idempotent consumer",
     "Priority queues — critical events (payment failures) skip the line; analytics events batch",
     "Observability — event trace ID through agent + retrieval + action pipeline"],
    7, total)

# ========== 04: SEMANTIC LAYERS ==========
build_slide_with_uses(
    "04  Semantic Layers & Context Graphs",
    ["Structured business context an agent can reason over",
     "Context graphs — entities, relationships, metrics, policies as a traversable graph",
     "Disciplined metadata management — tags, ontology, governance labels"],
    ("🏠", "Airbnb", "Semantic layer for pricing and availability. Agent queries context graph of listing attributes, seasonal demand curves, local regulations — structured reasoning replaces prompt hacking."),
    ("🎬", "Netflix", "Content metadata graph for recommendations. Shows, actors, genres, user cohorts, and A/B test assignments form a traversable graph the agent navigates for explainable recs."),
    8, total)

# ========== 04b: DEEP DIVE ==========
build_deep_dive(
    "04b  Semantic Layers — Deep Dive",
    "Context Graph Design",
    ["Entity nodes — customers, products, orders, policies, metrics",
     "Relationship edges — 'owns', 'purchased', 'governed_by', 'impacts'",
     "Property graphs — each node/edge has typed attributes (e.g., date, amount, status)",
     "Ontology layer — class hierarchy: Product → SaaS Product → Subscription Plan",
     "Business rules as edges — 'if revenue > $1M then discount = 15%'",
     "Graph DB — Neo4j, Amazon Neptune, or in-memory (ArangoDB, Dgraph)"],
    "Metadata Management Discipline",
    ["Tags — PII, Confidential, Externally-Sourced, AI-Generated",
     "Freshness metadata — last_updated, source_system, refresh_cadence",
     "Lineage tags — derived_from, transformed_by, version",
     "Ontology enforcement — validate metadata against schema during ingestion",
     "Catalog integration — DataHub / Amundsen / Atlan as metadata source of truth",
     "Access control labels — clearance level, data_owner, permitted_roles"],
    9, total)

# ========== 05: COST & LATENCY CONTROL ==========
build_slide_with_uses(
    "05  Cost & Latency Control",
    ["Semantic caching — hash query embeddings; return cached answer on similarity match",
     "Retrieval budgets — cap documents retrieved, tokens consumed, rounds of refinement",
     "Model tiering — small cheap models for routing/summarization, large models for generation"],
    ("💻", "GitHub Copilot", "Semantic caching of code completion patterns. Frequent query patterns (try-catch, for-loop, import) cached at the embedding level; cache hit rate ~40%, reducing API cost by ~35%."),
    ("⚡", "Anthropic Claude", "Prompt caching — reusable prefix caching for system prompts + few-shot examples. Model tiering routes simple classification to Haiku, complex reasoning to Sonnet, R&D to Opus."),
    10, total)

# ========== 05b: DEEP DIVE ==========
build_deep_dive(
    "05b  Cost & Latency — Deep Dive",
    "Caching Strategies",
    ["Exact-match cache — identical queries return instantly (Redis)", 
     "Semantic cache — embedding similarity > threshold → return cached answer",
     "Prompt prefix caching — cache system prompt + few-shot prefix (Anthropic, GPT-4o)",
     "Chunk cache — cache retrieved docs; avoid re-embedding for same query cluster",
     "Cache invalidation — TTL, LRU, relevance-score-based eviction",
     "Cache hit rate targets — 30–50% semantic, 60–80% exact match"],
    "Model Tiering & Budgets",
    ["Tier 1 — embedding + classification (text-embedding-3-small, Claude Haiku): $0.25/M tokens",
     "Tier 2 — routing + retrieval (GPT-4o-mini, Claude Sonnet): $3/M tokens",
     "Tier 3 — generation + reasoning (GPT-4o, Claude Opus): $15/M tokens",
     "Retrieval budget — max 20 docs retrieved, max 8K context tokens per round",
     "Refinement cap — max 3 agentic loops before fallback answer",
     "Request coalescing — batch similar queries into single retrieval + generation call"],
    11, total)

# ========== 06: MDM ==========
build_slide_with_uses(
    "06  MDM & the Data Value Chain",
    ["Master Data Management — shared baseline of customers, products, locations",
     "The data value chain — source → ingest → govern → index → retrieve → answer",
     "Trustworthy and governed agentic delivery depends on MDM quality"],
    ("☁️", "Salesforce", "Customer 360 MDM as agent ground truth. Agent retrieves unified customer profile (contacts, orders, cases, marketing opt-ins) — consistent entity resolution prevents hallucinated customer data."),
    ("🏦", "JPMorgan Chase", "Data value chain for regulated financial services. Client, account, and product master data governed with lineage tracking; agent answers traceable to source with audit trail for compliance."),
    12, total)

# ========== 06b: DEEP DIVE ==========
build_deep_dive(
    "06b  MDM & Data Value Chain — Deep Dive",
    "MDM Fundamentals for Agents",
    ["Golden record — single source of truth for each entity (customer, product, location)",
     "Entity resolution — match + merge duplicates across source systems",
     "Survivorship rules — which source wins on attribute conflict (e.g., CRM over ERP for address)",
     "Cross-reference IDs — map source-specific IDs to master ID for consistent retrieval",
     "Hierarchy management — parent-child relationships (e.g., holding company → subsidiaries)",
     "Data stewardship — human-in-the-loop for exception resolution"],
    "Data Value Chain for Agents",
    ["Source — transactional DBs, SaaS APIs, data lakes, real-time streams",
     "Ingest — CDC, batch ETL, webhooks with schema validation",
     "Govern — apply MDM rules, data quality checks, access controls",
     "Index — chunk, embed, write to vector/graph stores with lineage metadata",
     "Retrieve — permission-filtered, freshness-scored, lineage-tracked fetch",
     "Answer — LLM generates with citations traced back to governed source"],
    13, total)

# ========== 07: SUMMARY GRID ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, DARK)
add_shape(slide, Inches(0), Inches(0), prs.slide_width, Inches(1.2), DARK)
add_text_box(slide, Inches(0.8), Inches(0.2), Inches(11), Inches(0.9), "07  Real-World Implementations — Summary", font_size=32, bold=True, color=WHITE)
add_shape(slide, Inches(0.8), Inches(1.2), Inches(2), Inches(0.06), ACCENT)

grid = [
    ("Google Gemini", "Memory API", "Memory"),
    ("OpenAI ChatGPT", "Cross-Session Memory", "Memory"),
    ("Glean", "Enterprise Indexing", "Knowledge Base"),
    ("MongoDB + OpenAI", "RAG Eval Framework", "Knowledge Base"),
    ("Stripe", "Fraud Detection Agent", "Real-Time"),
    ("Uber", "Dispatch Agent", "Real-Time"),
    ("Airbnb", "Pricing Semantic Layer", "Semantic Layers"),
    ("Netflix", "Content Rec Graph", "Semantic Layers"),
    ("GitHub Copilot", "Code Completion Cache", "Cost Control"),
    ("Anthropic", "Prompt Caching + Tiers", "Cost Control"),
    ("Salesforce", "Customer 360 MDM", "MDM"),
    ("JPMorgan Chase", "Regulated Data Lineage", "MDM"),
]

cols = 4
rows = 3
card_w = Inches(2.7)
card_h = Inches(1.5)
gap_x = Inches(0.25)
gap_y = Inches(0.2)
start_x = Inches(0.8)
start_y = Inches(1.6)

for idx, (company, use_case, topic) in enumerate(grid):
    col = idx % cols
    row = idx // cols
    x = start_x + col * (card_w + gap_x)
    y = start_y + row * (card_h + gap_y)
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, card_w, card_h)
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.fill.background()
    add_rich_text(slide, x + Inches(0.15), y + Inches(0.12), card_w - Inches(0.3), card_h - Inches(0.3), [
        (company, 15, True, WHITE, 4),
        (use_case, 13, False, GRAY, 6),
        (topic, 13, True, ACCENT, 0),
    ])
set_page_num(slide, 14, total)

# ========== 08: DECISION GUIDE ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, LIGHT_BG)
build_header(slide, "08  Decision Guide — Architecture by Scale")
add_round_shape(slide, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.3), WHITE)
add_shape(slide, Inches(0.8), Inches(1.6), Inches(5.6), Inches(0.06), ACCENT)
add_text_box(slide, Inches(1.1), Inches(1.8), Inches(5), Inches(0.4), "Starting Out (POC → Production)", font_size=18, bold=True, color=DARK)
build_bullets(slide, [
    "Redis for working memory + caching (exact match)",
    "pgvector for semantic memory + knowledge base",
    "Manual chunking with fixed 512-token windows",
    "Single-queue webhook ingestion (no Kafka needed)",
    "GPT-4o-mini for most tasks; GPT-4o for generation only",
    "Simple MDM via single-table golden records",
], left=1.1, top=2.4, width=5, height=3.8, font_size=15, space_after=8)
add_round_shape(slide, Inches(6.8), Inches(1.6), Inches(5.6), Inches(5.3), WHITE)
add_shape(slide, Inches(6.8), Inches(1.6), Inches(5.6), Inches(0.06), ACCENT)
add_text_box(slide, Inches(7.1), Inches(1.8), Inches(5), Inches(0.4), "Enterprise Scale", font_size=18, bold=True, color=DARK)
build_bullets(slide, [
    "mem0 / Letta for full memory tier stack with eviction",
    "Pinecone or Weaviate for billion-scale knowledge stores",
    "Kafka + Debezium CDC for event-driven ingestion",
    "Neo4j context graph with ontology management",
    "Anthropic prompt caching + three-tier model routing",
    "DataHub-governed MDM with full lineage tracking",
], left=7.1, top=2.4, width=5, height=3.8, font_size=15, space_after=8)
set_page_num(slide, 15, total)

out = r"C:\Users\kiran\Desktop\Agent_Memory_to_MDM.pptx"
prs.save(out)
print(f"Saved to {out} (15 slides)")
