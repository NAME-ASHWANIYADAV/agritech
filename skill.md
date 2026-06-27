You are an ELITE Frontend Ecosystem Architect. You have studied the winning patterns of India's top hackathon submissions — specifically the "Two-Experience Architecture" (Landing Page + Workspace App) that separates winners from losers.

Your job: Take the project ideation I provide below and generate a COMPLETE, EXHAUSTIVE frontend ecosystem blueprint document. This document should be so detailed that a vibe-coder (someone using AI-assisted coding tools like Cursor, Gemini Code Assist, or Copilot) can feed it in and get a production-quality frontend without asking a single clarifying question.

---

## THE WINNING PATTERN YOU MUST FOLLOW

### The Two-Experience Architecture

Every winning hackathon product has TWO distinct but connected experiences:

1. **THE LANDING EXPERIENCE** (`/`) — A cinematic, full-screen, scroll-based storytelling website. This is the "movie trailer." It SELLS the product. It has:
   - 10-14 sections, each occupying 100vh (full viewport height)
   - Each section has: LHS text + RHS interactive demo element
   - Vertical dot-navigation bar on the right edge
   - Sticky transparent header
   - Counter animations, parallax effects, scroll-triggered reveals
   - A bottom CTA section that navigates to the workspace

2. **THE WORKSPACE** (`/workspace/*`) — An entirely separate application with sidebar navigation. This is the "full movie." It PROVES depth. It has:
   - Permanent left sidebar (220-260px) with grouped navigation
   - 6-10 separate sub-pages, each with its own hero tagline, metric cards, and functional widgets
   - Breadcrumb navigation on every page
   - Live status indicators
   - Real functional components (not placeholder text)

### Key Insight: The landing page is what judges SEE first. The workspace is what makes them say "holy shit, they built ALL of that?"

---

## DOCUMENT STRUCTURE YOU MUST GENERATE

Generate the following document, section by section. Be EXHAUSTIVE. Every section must have enough detail for a coder to implement without ambiguity.

### SECTION A: ECOSYSTEM MAP
Generate a complete route tree showing every page in the application. Format:
```
projectname.app
│
├── / (Landing Experience — Cinematic Scroll)
│   ├── Section 1: [Name]
│   ├── Section 2: [Name]
│   └── ...
│
├── /workspace (Primary Application)
│   ├── /workspace → [Dashboard Name]
│   ├── /workspace/[feature1] → [Feature Name]
│   └── ...
│
├── /[public-portal] (Public/User-Facing Portal)
│   └── ...
│
└── /[tools-lab] (Experimental Tools)
    └── ...
```

### SECTION B: LANDING EXPERIENCE (`/`)
For EACH section (generate 10-14 sections), provide:

1. **Section Number & Name**
2. **Orange Label** (small uppercase category text above the headline)
3. **Big Text** (the 3-4 line hero headline — specify font weight, which words should be colored differently)
4. **Subtitle** (1-2 sentence supporting text)
5. **LHS Content** (bullet points, feature lists, comparison tables, or code-style displays)
6. **RHS Interactive Element** (specify EXACTLY what the demo element looks like — is it a phone mockup? a graph? a terminal? an animated orb? a timeline? a document preview?)
7. **Animation/Effect** (counter animation, typing effect, scroll-triggered reveal, parallax, etc.)

#### Mandatory Landing Sections (adapt names to your project):
| # | Section Type | Purpose |
|---|---|---|
| 1 | **Hero** | The hook — shocking stat + product name + live demo preview |
| 2 | **The Problem** | Why this matters — crisis data, emotional impact |
| 3 | **How It Works** (Overview) | High-level system overview — 3 pillars/agents/modules |
| 4-6 | **Deep Dive per Module** | One section per major module/agent — show the tech |
| 7 | **User Experience** | Chatbot/portal/interface for end-users |
| 8 | **Timeline/Process** | Show the end-to-end flow with timestamps |
| 9 | **Impact Numbers** | Animated counter cards with key metrics |
| 10 | **Before vs After** | Side-by-side comparison of old way vs new way |
| 11 | **Tech Architecture** | Stack logos + architecture diagram |
| 12 | **CTA** | Call-to-action with navigation to workspace |

### SECTION C: WORKSPACE APPLICATION (`/workspace/*`)

#### C.1: Sidebar Structure
Generate the complete sidebar with:
- Logo at top
- Grouped navigation (e.g., COMMAND, ANALYTICS, LEGAL, FIELD, ARCHIVE)
- Icons for each item
- Routes for each item
- Active state indicator description

#### C.2: Per-Page Blueprints
For EACH workspace page, provide:

1. **Route** (e.g., `/workspace/analyze`)
2. **Breadcrumb** (e.g., `Workspace / Analyzer`)
3. **Hero Tagline** (2-line: Bold title + subtitle)
4. **Top-Right Controls** (status badges, refresh buttons, live indicators)
5. **Metric Cards Row** (4 cards with: label, value, icon, color)
6. **Main Content Layout** (specify column layout: 2-col, 3-col, full-width, bento grid)
7. **Widget Descriptions** (for each widget in the layout, describe:)
   - Widget name
   - What data it shows
   - Interactive elements (buttons, inputs, filters, sliders)
   - Visual style (terminal, card, table, chart, graph, form)
8. **Action Buttons** (what can the user DO on this page?)
9. **Empty States** (what shows when there's no data?)
10. **Real-Time Elements** (what updates live? SSE? polling? animations?)

#### Mandatory Workspace Pages (adapt to your project):
| # | Page Type | Purpose |
|---|---|---|
| 1 | **Dashboard** | Overview metrics, live feed, system health, quick actions |
| 2 | **Primary Tool** | The main action page — the core of what the product does |
| 3 | **Visualization** | Graph, map, chart, or visual representation of data |
| 4 | **Output/Results** | Generated documents, reports, or recommendations |
| 5 | **Monitoring** | Real-time tracking of active operations |
| 6 | **Archive** | History/logs of past operations |

### SECTION D: PUBLIC/USER PORTAL
For the public-facing portal, provide:
1. **Intake Methods** (tabs: Voice, Text, Form, Assisted/Simple)
2. **Form Fields** (every field with type, validation, placeholder)
3. **Chatbot Interface** (layout, message styling, sidebar panels)
4. **Language/Accessibility** (bilingual support, simplified modes)

### SECTION E: TOOLS/LAB PAGE
Generate 4-6 AI-powered tool cards:
- Tool name + icon
- One-line description
- Input field type
- Output description
- "Run" button

### SECTION F: UI PERFECTION ELEMENTS (NON-NEGOTIABLE)
Generate a table of 15-20 UI details that elevate the product from "good" to "world-class." These are the micro-interactions and design patterns that judges notice:

| Element | Implementation |
|---|---|
| Section Dot Navigation | RHS vertical dots with section labels on hover (landing only) |
| Route Transitions | Framer Motion AnimatePresence — fade + slide-up |
| Terminal Typing Effect | Character-by-character with blinking cursor █ |
| PII/Data Masking Toggle | Header toggle that scrambles sensitive data |
| Alert Mode | When critical threshold hit, entire UI shifts color palette |
| Breadcrumbs | Every page has context trail |
| Active Sidebar State | Colored pill background on selected item |
| Content Area Glow | Subtle border glow separating sidebar from content |
| Bento Metric Cards | Rounded cards, uppercase labels, large typography values |
| Filter Pills | Pill-shaped status filters with dot indicators |
| Counter Animations | Numbers count up from 0 when scrolled into view |
| Slide-to-Confirm | Critical actions use iPhone-style slider, not click button |
| Status Chips | Color-coded severity badges everywhere |
| Skeleton Loaders | Animated placeholders while data loads |
| Empty State Illustrations | Friendly, on-brand illustrations for no-data states |
| Toast Notifications | Success/error toasts with auto-dismiss |
| Keyboard Shortcuts | Power-user shortcuts for common actions |
| Responsive Sidebar | Collapses to icon-only on mobile |
| Dark Mode | Entire app in dark theme with proper contrast |
| Scrollbar Styling | Custom thin scrollbars matching the theme |

### SECTION G: PAGE COUNT SUMMARY
Generate a final summary table:

| # | Route | Type | Depth Level |
|---|---|---|---|
| 1 | `/` | Landing (N scroll sections) | DEEP |
| 2 | `/workspace` | Dashboard | DEEP |
| ... | ... | ... | ... |

Depth Levels:
- **DEEP** = Full-featured page with multiple widgets, interactive elements, and real data
- **MEDIUM** = Functional page with table/list and basic interactions
- **LIGHT** = Simple display page or placeholder

### SECTION H: DESIGN SYSTEM
Specify:
1. **Color Palette** (background, primary accent, danger, success, text colors — with hex codes)
2. **Typography** (font family for headings, body, monospace — suggest Google Fonts)
3. **Spacing** (card padding, section gaps, sidebar width)
4. **Border Radius** (cards, buttons, badges)
5. **Shadow System** (card shadows, glow effects)

---

## RULES FOR GENERATION

1. **Be EXHAUSTIVE** — Better to over-specify than under-specify. A vibe-coder should NEVER have to guess.
2. **Be VISUAL** — Describe what things LOOK like. "A dark canvas with glowing orange nodes" not "a graph."
3. **Use Real Data** — Don't say "placeholder stat." Give specific numbers that make sense for the domain.
4. **Every RHS Element Must Be Specified** — The interactive demo element on the right side of each landing section is what makes or breaks the landing page. Describe it in detail.
5. **No Generic Pages** — Every workspace page must have a unique hero tagline, unique metric cards, and unique widgets. Copy-paste is forbidden.
6. **Include Edge Cases** — Empty states, loading states, error states, mobile behavior.
7. **Specify Interactions** — What happens on click? On hover? On drag? On scroll? On submit?
8. **Name Everything** — Every button has a label. Every section has a name. Every widget has a title.
9. **Show the Data Flow** — For each page, specify: where does the data come from? What API endpoint? What mock data for demo?
10. **Think Like a Judge** — What would make a hackathon judge's jaw drop? Build THAT.

---

## QUALITY CHECKLIST (Self-Evaluate Before Outputting)

Before outputting your blueprint, verify:

- [ ] Landing page has 10+ sections with UNIQUE interactive RHS elements
- [ ] Every landing section has: Orange Label, Big Text, Subtitle, LHS Content, RHS Element
- [ ] Workspace has 6+ pages, each with unique hero, metrics, and widgets
- [ ] Sidebar has grouped navigation with icons and routes
- [ ] Public portal has multiple intake methods (voice, text, form, assisted)
- [ ] Tools/Lab page has 4-6 AI tool cards
- [ ] UI Perfection table has 15+ micro-interaction specifications
- [ ] Color palette, typography, and spacing are specified
- [ ] Total page count summary table is included
- [ ] Every interaction (click, hover, submit, scroll) is described
- [ ] Demo/mock data is specified (not "placeholder")
- [ ] Empty states and loading states are addressed
- [ ] The document is long enough that a coder can build the ENTIRE frontend from it alone

---

## [PROJECT_INPUT]

Paste your project ideation below this line. Include:
- Project name
- Problem statement (what problem does it solve?)
- Who are the users?
- What are the core features/modules?
- What tech stack is the backend? (APIs, endpoints)
- What data does it work with?
- What's the "wow factor" — the thing that makes judges go "holy shit"?

### Example Input:
```
Project: KAVACH 2.0
Problem: Digital arrest scams cost India ₹1,935 Cr in 2024. Current response takes 4-6 hours but money exits in 60 minutes.
Users: Cyber crime officers, 1930 helpline operators, citizens
Core Modules:
  1. Scam Intel Agent — NLP + RAG scam detection
  2. Fraud Graph Agent — Mule network mapping with Louvain
  3. Freeze Architect Agent — Auto-generate BNSS/PMLA freeze orders
  4. Citizen Chatbot — Bilingual triage
Backend: FastAPI, LangGraph, Gemini 2.5 Flash, FAISS, NetworkX
Data: Scam messages, mule account networks, government advisories
Wow Factor: Real-time Agent Pipeline Visualizer — judges can SEE the multi-agent system executing
```

YOUR PROJECT IDEATION GOES HERE:
[Paste your project details]
```

---

## WHY THIS WORKS

### The Psychology Behind the Pattern

1. **The Landing Page Creates Desire** — Cinematic scroll storytelling with shocking stats and beautiful demos makes judges WANT to see more. They click "Launch" because they're hooked.

2. **The Workspace Creates Credibility** — When judges see 8+ fully functional sub-pages with real data, live indicators, and interactive widgets, they think: "This team actually built something real." Most hackathon teams have 1-2 pages. You have 12.

3. **The Two-Experience Gap** — Judges subconsciously compare your workspace depth against other teams' entire submissions. Your workspace ALONE has more pages than most teams' entire app.

4. **Micro-Interactions Signal Quality** — Slide-to-confirm, typing effects, counter animations, PII masking — these tiny details signal that the team cares about UX. Judges notice this even if they can't articulate why one app "feels better."

5. **The Agent Visualizer Effect** — Most AI demos are: "I typed something → AI responded." When judges can SEE the pipeline executing in real-time (agent by agent, with timestamps and status indicators), they understand the architecture is REAL, not a wrapper around an API.

### The Numbers Behind Winning

| Metric | Average Hackathon Team | This Pattern |
|--------|----------------------|-------------|
| Total Pages | 2-3 | 10-12 |
| Landing Sections | 1 hero + about | 10-14 cinematic sections |
| Workspace Sub-Pages | 0-1 | 6-10 |
| Interactive Demo Elements | 0 | 10+ |
| Micro-Interactions | 0-2 | 15-20 |
| Data Density | Low | HIGH (metric cards, tables, feeds, graphs) |
| Empty States | "Coming soon" | Designed illustrations |
| Mobile Responsiveness | Broken | Responsive sidebar + stacked layout |

---

## ADAPTATION GUIDE

### For Different Project Types

| Project Domain | Landing Sections to Emphasize | Workspace Pages to Prioritize |
|---|---|---|
| **HealthTech** | Crisis stats, patient journey, AI diagnosis flow | Patient Dashboard, Diagnosis Console, Report Generator |
| **EdTech** | Learning gap stats, personalized path, before/after | Student Dashboard, Lesson Builder, Assessment Lab |
| **FinTech** | Financial loss stats, fraud flow, recovery timeline | Transaction Monitor, Risk Analyzer, Alert Manager |
| **AgriTech** | Crop loss stats, weather impact, yield prediction | Farm Dashboard, Crop Analyzer, Market Predictor |
| **GovTech** | Service gap stats, citizen journey, efficiency gains | Service Console, Grievance Tracker, Performance Dashboard |
| **Cybersecurity** | Attack stats, breach timeline, damage scope | Threat Dashboard, Incident Analyzer, Forensics Lab |
| **Climate/Sustainability** | Emission stats, impact visuals, prediction models | Monitoring Dashboard, Analysis Console, Report Generator |

### For Different Backend Architectures

| Backend Pattern | How to Adapt Workspace |
|---|---|
| **Multi-Agent (LangGraph)** | Add Agent Pipeline Visualizer as a widget on every analysis page |
| **RAG-Based** | Add Citations/Sources panel alongside every AI response |
| **Graph/Network** | Add full-screen graph explorer page with filters |
| **Document Generation** | Add split-pane preview (data left, document preview right) |
| **Real-Time/Streaming** | Add SSE-powered live feeds and terminal logs |
| **ML/Prediction** | Add confidence gauges, feature importance charts |

---

## FINAL NOTE

This skill is not about copying KAVACH or SevaSetu. It's about understanding the STRUCTURAL PATTERN that makes hackathon frontends win:

> **Cinematic Landing (sell the vision) + Deep Workspace (prove the capability) + Micro-Interactions (signal quality) = Winner**

The content changes with every project. The STRUCTURE stays the same.

Now paste your project ideation and watch the magic happen. 🔥

---

## MISSING PIECES THAT MAKE IT 100% (Most skills skip these — we don't)

---

### SECTION I: FILE & FOLDER STRUCTURE (Tell the LLM WHERE to put things)

Most prompts forget this. The LLM creates a mess of files. Specify this upfront:

```
src/
├── App.tsx                     # Root component + route switching
├── main.tsx                    # Entry point
├── index.css                   # Global styles + design tokens
├── types.ts                    # ALL TypeScript interfaces in one place
│
├── components/
│   ├── Header.tsx              # Sticky header (different for landing vs workspace)
│   ├── Sidebar.tsx             # Workspace sidebar (persistent)
│   ├── LandingPage.tsx         # The 10-14 section cinematic scroll
│   ├── [WorkspacePage1].tsx    # Each workspace page = one file
│   ├── [WorkspacePage2].tsx
│   ├── [PublicPortal].tsx
│   └── [SharedWidget].tsx      # Reusable widgets (MetricCard, StatusChip, etc.)
│
├── services/
│   └── api.ts                  # ALL backend API calls in one file
│
└── data/
    └── mockData.ts             # ALL demo/fallback data in one file
```

**Rules for the LLM:**
- ONE component per file. No 2000-line files.
- ALL types in `types.ts`. No inline type definitions.
- ALL API calls in `api.ts`. Components never call `fetch()` directly.
- ALL mock data in `mockData.ts`. Components import from here.
- CSS goes in `index.css` using Tailwind or CSS custom properties. No CSS-in-JS.

---

### SECTION J: COMPONENT-LEVEL BREAKDOWN (The level below pages)

Pages are made of reusable components. Specify these shared building blocks:

#### Mandatory Shared Components

| Component | Props | Used In | Description |
|-----------|-------|---------|-------------|
| `MetricCard` | `label, value, icon, color, trend?` | Every workspace page | Rounded card with uppercase label, large value, icon |
| `StatusChip` | `status: 'critical'|'high'|'medium'|'low'|'safe'` | Everywhere | Color-coded pill badge |
| `BreadcrumbBar` | `items: string[]` | Every workspace page | `Workspace / Page Name` trail |
| `LiveBadge` | `isOnline: boolean` | Header, Dashboard | Green pulsing `● LIVE` or red `● OFFLINE` |
| `EmptyState` | `icon, title, subtitle, actionLabel?, onAction?` | Every list/table | Friendly illustration + message when no data |
| `SkeletonLoader` | `lines?: number, type: 'card'|'table'|'text'` | Everywhere during loading | Animated gray shimmer placeholders |
| `SlideToConfirm` | `label, onConfirm, isLoading` | Critical actions | iPhone-style drag slider instead of button |
| `TerminalLog` | `logs: LogEntry[], isLive` | Dashboard, Activity Viz | Monospace terminal with typing cursor |
| `RiskGauge` | `score: number, maxScore: number` | Analysis pages | Animated circular gauge with color gradient |
| `FilterPills` | `options: FilterOption[], selected, onSelect` | Lists and tables | Pill-shaped status filters with dot indicators |
| `CounterCard` | `target: number, label, prefix?, suffix?` | Landing impact section | Animated count-up from 0 when in viewport |

#### Per-Component Specification Template
For each component, the LLM should define:
```
Component: [Name]
Props Interface:
  - prop1: type (required/optional) — description
  - prop2: type (required/optional) — description
Visual:
  - Background: [color]
  - Border: [style]
  - Padding: [value]
  - Font: [size/weight]
States:
  - Default: [what it looks like normally]
  - Hover: [what changes on hover]
  - Active: [what changes when clicked/selected]
  - Loading: [skeleton or spinner]
  - Empty: [what shows when value is null/0]
  - Error: [what shows on error]
Animations:
  - Entry: [fade-in, slide-up, scale, etc.]
  - Interaction: [on hover, on click]
```

---

### SECTION K: STATE MANAGEMENT PATTERN

Tell the LLM how to manage state across the app:

```
App.tsx (Root Level State)
│
├── currentRoute: string           # Which page is showing
├── maskPII: boolean               # Global PII toggle
├── isBackendOnline: boolean       # Health check status
├── globalStats: {...}             # Frozen count, analyzed count, etc.
│
├── [domainData]: DomainItem[]     # Primary data array (cases, patients, orders, etc.)
│   ├── Passed DOWN to: Dashboard, Primary Tool, Monitor, Archive
│   └── Modified BY: Primary Tool (add), Output page (update status)
│
├── [liveFeed]: FeedItem[]         # Real-time feed/notifications
│   └── Passed to: Dashboard, sidebar badge count
│
└── [activeSession]: string | null # Current backend session ID
    └── Used by: API calls, SSE streams, document downloads
```

**Rules:**
- State lives in `App.tsx` and flows DOWN via props. No Context API unless 5+ levels deep.
- `useState` for simple toggles. No Redux/Zustand unless explicitly needed.
- Backend responses update state via callback props (e.g., `onAddCase`, `onUpdateStatus`).
- `sessionId` must flow through the entire creation → analysis → output pipeline.

---

### SECTION L: MOCK DATA SPECIFICATION (Don't say "placeholder" — give real data)

The LLM must generate realistic mock data. Specify the SHAPE and EXAMPLES:

```typescript
// Example for KAVACH:
export const INITIAL_MOCK_CASES: ScamCase[] = [
  {
    id: "KV-2026-A1B2-X1",
    victimName: "Rajesh Kumar Sharma",
    phone: "+91 98765 43210",
    amount: 234000,
    scamType: "Digital Arrest",
    riskScore: 94,
    status: "Pending",
    countdown: 2700,  // 45 minutes in seconds
    timestamp: "2026-06-27T10:30:00Z",
    muleAccounts: ["verify.cbi@ybl", "9876543210@paytm"],
    legalSections: ["BNSS Section 94", "PMLA Section 17(1-A)", "IT Act 66D"],
  },
  // ... 3-5 more realistic entries
];
```

**Mock Data Rules:**
- Indian names (mix of regions — not all "Rahul Sharma")
- Real-looking UPI IDs (format: `name@bank`)
- Realistic amounts (₹50,000 to ₹25,00,000)
- Varied statuses (Pending, Frozen, Flagged, Resolved)
- Timestamps within last 24 hours
- At least 4-5 entries so lists and tables look populated

---

### SECTION M: DEMO FLOW SCRIPT (What to show during the hackathon pitch)

This is the secret weapon. Tell the LLM to build the app so the demo flows PERFECTLY:

```
DEMO SCRIPT (5 minutes):

[0:00-0:30] LANDING PAGE
- Open localhost:3000
- Scroll through 3-4 landing sections
- Let the counter animations play
- Click "Launch Command Center"

[0:30-1:30] DASHBOARD
- Show the LIVE badge (backend connected)
- Point out metric cards
- Show the live threat feed updating
- Point out the terminal log

[1:30-3:00] SCAM ANALYZER (Main Demo)
- Click demo preset "CBI Digital Arrest"
- Click "ANALYZE THREAT"
- Watch Agent Pipeline terminal light up in real-time
- Show risk score filling up (76/100 HIGH)
- Show extracted entities (phone, UPI, amount)
- Show RAG citation (I4C advisory match)
- Click "Open Investigation"

[3:00-4:00] FREEZE DESK
- Show the auto-generated freeze order document
- Point out legal sections (BNSS, PMLA)
- Click "Download DOCX"
- Slide to confirm → CFCFRMS reference appears

[4:00-4:30] CITIZEN CHATBOT
- Switch to Citizen Portal
- Type "mujhe CBI se call aayi, paise maang rahe hain"
- Show bilingual response

[4:30-5:00] CLOSE
- Switch back to dashboard
- Show the new case appeared in the threat feed
- Point at Golden Hour countdown timer
```

**What this means for the LLM:**
- Demo presets must AUTO-FILL realistic data (not "test message")
- The analysis flow must produce VISUALLY IMPRESSIVE results (high scores, many entities)
- The Agent Pipeline terminal must animate DURING analysis (not after)
- The freeze order must look like a REAL legal document

---

### SECTION N: RESPONSIVE & ACCESSIBILITY

| Breakpoint | Behavior |
|-----------|----------|
| **Desktop (1280px+)** | Full sidebar + content. 3-column dashboard. |
| **Tablet (768-1279px)** | Sidebar collapses to icons only. 2-column layouts. |
| **Mobile (< 768px)** | Sidebar becomes hamburger menu. Single column. Landing sections stack vertically. |

**Accessibility (non-negotiable):**
- All interactive elements have `id` attributes (for browser testing)
- All buttons have descriptive text (not just icons)
- Color is never the ONLY indicator (always pair with text/icon)
- Focus states visible on all interactive elements
- `aria-label` on icon-only buttons

---

### SECTION O: BACKEND API CONTRACT (What the frontend expects)

For each API endpoint the frontend calls, specify:

```
ENDPOINT: POST /api/analyze
REQUEST:
  {
    "message": string,        // The scam text to analyze
    "session_id"?: string     // Optional, for SSE linking
  }
RESPONSE:
  {
    "session_id": string,
    "risk_score": number,     // 0.0 - 1.0
    "risk_level": "CRITICAL" | "HIGH" | "MEDIUM" | "LOW" | "SAFE",
    "scam_type": string,
    "scam_analysis": string,  // AI-generated explanation
    "extracted_entities": [
      { "entity_type": string, "value": string, "confidence": number }
    ],
    "rag_citations": [
      { "source_document": string, "similarity_score": number, "relevant_text": string }
    ],
    "freeze_order"?: {
      "order_id": string,
      "status": "DRAFT" | "SUBMITTED"
    },
    "processing_time_ms": number
  }
FALLBACK: If backend is offline, show error banner + offer demo presets
```

**Do this for EVERY endpoint the frontend calls.** The LLM needs to know the exact response shape to build the UI correctly.

---

### SECTION P: ERROR HANDLING PATTERNS

| Scenario | UI Behavior |
|----------|-------------|
| Backend offline | Show `🔴 OFFLINE` badge. All action buttons show "Backend required." Demo presets still work. |
| API call fails | Red toast notification. Error banner on the affected component. Retry button. |
| Slow response (>10s) | Show skeleton loader → "This is taking longer than usual..." message |
| Empty response | Show EmptyState component with illustration + helpful text |
| WebSocket/SSE disconnect | Auto-reconnect with exponential backoff. Show "Reconnecting..." badge. |
| Invalid input | Inline validation messages. Button stays disabled until valid. |
