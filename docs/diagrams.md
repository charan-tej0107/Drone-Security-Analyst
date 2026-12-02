# Design diagrams

GitHub renders these Mermaid diagrams. In VS Code, use a Mermaid preview extension. To export PNGs for
the report, use <https://mermaid.live>.

## 1. System architecture

```mermaid
flowchart LR
    subgraph Inputs
        SIM["Drone simulator<br/>telemetry: time, GPS, alt,<br/>heading, battery, status"]
        TXT["Text frames<br/>'Frame 1 | Time: 00:01 |<br/>Location: Gate | Blue truck'"]
        VID["Video file<br/>OpenCV frame sampling"]
    end

    subgraph Vision["Vision analysis (pluggable)"]
        CLA["Claude VLM<br/>structured JSON"]
        HF["HF BLIP captions<br/>+ YOLOS-tiny boxes"]
        CV["OpenCV fallback<br/>saliency + HOG"]
        TP["Text parser<br/>objects from text"]
    end

    subgraph Core["Detection core"]
        TRK["Signature tracker<br/>visits · entries · zone moves"]
        RUL["Security rules engine<br/>9 rules · severity · cooldown"]
    end

    DB[("SQLite<br/>frames · objects · events · alerts<br/>+ FTS5 frame index + JPEGs")]

    subgraph Consumers
        AG["Analyst agent<br/>LangChain tools →<br/>Claude / Ollama / offline"]
        SUM["Summariser<br/>1-sentence + report"]
        UI["Streamlit dashboard"]
        CLI["run_cli.py"]
    end

    SIM --> Vision
    TXT --> TP
    VID --> Vision
    CLA & HF & CV & TP --> TRK
    TRK -- events --> DB
    TRK --> RUL
    RUL -- alerts --> DB
    Vision -- descriptions --> DB
    DB --> AG & SUM
    AG & SUM --> UI & CLI
```

## 2. What happens to one frame

```mermaid
sequenceDiagram
    autonumber
    participant D as Drone / source
    participant V as Vision backend
    participant T as Tracker
    participant R as Rules engine
    participant I as Indexer (SQLite + FTS5)
    participant O as Operator (dashboard)

    D->>V: frame + telemetry (time, zone, GPS, alt, battery)
    V-->>T: FrameAnalysis(description, objects[label, colour, make, activity, bbox])
    T->>T: match signature → new / re-appeared / moved / entered?
    T-->>I: SecurityEvent ("Blue Ford F150 spotted at Garage, 12:00")
    T->>R: frame + track history
    R->>R: night? loitering ≥ threshold? restricted zone? breach verb? repeat visits?
    R-->>I: Alert(severity, message, recommendation)
    R-->>O: live alert card + annotated evidence frame
    V-->>I: frame row + objects + FTS text (with synonyms, e.g. F150 → truck)
```

## 3. Alert decision flow (person in frame)

```mermaid
flowchart TD
    P[Person detected] --> A{Authorised?<br/>guard / staff}
    A -- yes --> X[No alert]
    A -- no --> N{Night window<br/>22:00–05:00?}
    N -- yes --> AH["after_hours_activity<br/>MEDIUM (HIGH at perimeter)"]
    N -- no --> Z
    AH --> Z{Restricted zone?<br/>Warehouse / Back Fence}
    Z -- yes --> RZ["restricted_zone<br/>CRITICAL at night, else HIGH"]
    Z -- no --> L
    RZ --> L{Same person, same zone<br/>≥3 sightings and ≥ threshold?}
    L -- yes --> LO["loitering · HIGH<br/>'loitering at Main Gate, 00:01'"]
    L -- no --> B
    LO --> B{Activity: climbing / forcing /<br/>trying a door?}
    B -- yes --> PB["perimeter_breach · CRITICAL<br/>→ escalate, track until handover"]
    B -- no --> E[Done – duplicates suppressed by cooldown]
    PB --> E
```

## 4. Agent with context management

```mermaid
flowchart TD
    Q["Operator question<br/>'When was it last seen?'"] --> M["ConversationMemory.resolve<br/>'it' → ford f150 (last entity)"]
    M --> B{LLM backend configured?}
    B -- Claude / Ollama --> P["Prompt = system rules<br/>+ SessionContext digest (bounded, ~2 KB)<br/>+ compressed older turns<br/>+ last 6 turns verbatim"]
    P --> L["LLM tool-use loop (≤ 8 steps)"]
    B -- no / failure --> OF["Offline planner<br/>intent + entity extraction"]
    L & OF --> T["LangChain tools<br/>search_frames · list_events · list_alerts<br/>object_history · zone_activity · overview"]
    T --> DB[(SQLite)]
    DB --> T --> AN["Grounded answer<br/>+ evidence frame ids + tool trace"]
    AN --> U["ConversationMemory.update<br/>store turn, compress oldest, track entities"]
```

## 5. Data model

```mermaid
erDiagram
    SESSIONS ||--o{ FRAMES : contains
    FRAMES ||--o{ OBJECTS : "detected in"
    FRAMES ||--o{ EVENTS : triggers
    FRAMES ||--o{ ALERTS : "evidence for"
    SESSIONS {
        text session_id PK
        text source "simulation | text | video"
        text vision_backend
    }
    FRAMES {
        int frame_id
        text ts
        text zone
        real lat
        real lon
        real altitude_m
        real battery_pct
        text description
        text objects_json
        text annotated_path
    }
    OBJECTS {
        text label
        text category
        text color
        text make
        text activity
        text signature "category:colour:make"
        text bbox
    }
    EVENTS {
        text event_type "detected | reappeared | zone_change | entered"
        text description
        int sighting_count
    }
    ALERTS {
        text rule
        text severity
        text message
        text recommendation
        int acknowledged
    }
```
