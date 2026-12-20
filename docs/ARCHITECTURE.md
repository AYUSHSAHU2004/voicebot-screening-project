# Architecture

The agent runs as a LiveKit worker. LiveKit assigns a room to `AgentServer`, which creates one
`AgentSession`, one `PresaleAgent`, and one `ConversationContext` for that call. The worker entry
function is at module scope so Linux process workers can import it.

```mermaid
flowchart LR
    Caller[Browser caller] <--> LK[LiveKit Cloud room]
    LK <--> Worker[AgentServer worker]
    Worker --> Session[AgentSession]
    Session --> Agent[PresaleAgent]
    Agent <--> Context[ConversationContext]

    Session --> STT[Sarvam realtime STT]
    Agent --> LLM[Sarvam LLM]
    LLM -. provider failure .-> Gemini[Gemini backup LLM]
    Agent --> TTS[Sarvam TTS]

    Config[Scenario YAML and prompt] --> Agent
    Agent --> Gate1[Input scope gate]
    Agent --> Gate2[Sentence output gate]
    Agent -. background after-turn review .-> Audit[LLM audit]

    Context --> Writer[CallRecordWriter]
    Writer --> Logs[(JSONL and final JSON volume)]
    Agent --> Booking[Booking tools]
    Booking --> DB[(SQLite data volume)]
```

## Speech-to-reply flow

```mermaid
sequenceDiagram
    participant C as Caller
    participant L as LiveKit room
    participant S as Sarvam STT
    participant A as PresaleAgent
    participant G1 as Gate 1
    participant M as LLM
    participant G2 as Gate 2
    participant T as Sarvam TTS
    participant R as Records and audit

    C->>L: Speak
    L->>S: Stream caller audio
    S-->>A: Final transcript and detected language
    A->>A: Decide language; update voice if needed
    A->>G1: Check caller text against scenario YAML
    alt Clear restricted question
        G1-->>A: Select a YAML redirect
        A->>T: Speak redirect
    else Allowed or mixed question
        G1-->>A: Continue with context note if needed
        A->>M: Send transcript and current language
        M-->>G2: Stream reply text
        G2->>G2: Hold and check complete sentences
        G2->>T: Release allowed text or a redirect
    end
    T-->>L: Publish reply audio
    L-->>C: Play reply
    par After the turn
        A->>R: Append the completed turn and metrics
        A->>R: Start background scope and sentiment audit
    end
    Note over A,R: On hang-up, drain pending work and write the final call JSON.
```

The audio session uses `vad=None` and `turn_detection="stt"`; Sarvam supplies server-side speech
boundaries. Final transcripts are saved as caller turns. Language changes update the configured
TTS language and speaker together. Gate 1 handles clear restricted inputs before generation. Gate 2
checks generated sentences before speech. The background audit reviews the exchange after the
reply, so it does not hold up that reply. Tool calls pass through Gate 2 unchanged.

Call records are written to JSONL as turns finish and to one final JSON on hang-up. Logs mask phone
numbers and email addresses. SQLite stores meeting slots and bookings. Its unique slot constraint
prevents two bookings for one slot.

## Main decisions

| Chosen | Option not used | Reason |
| --- | --- | --- |
| LiveKit Agents handles rooms, dispatch, audio tracks, and session lifecycle. | A custom WebRTC and call server. | It would duplicate room and worker lifecycle code already provided by LiveKit. |
| Sarvam handles realtime speech recognition, the main LLM, and speech output. | Separate primary vendors for each speech layer. | One bilingual speech stack keeps the streaming interfaces and voice selection together. Gemini is only an optional backup LLM. |
| Sarvam STT endpointing with `vad=None`. | A second local voice detector. | A second detector could disagree with Sarvam about when a turn starts or ends. |
| Pydantic-validated YAML holds scenario facts, limits, language lines, and scope data. | Hard-coded prompt and caller lines. | A scenario file can be checked at startup and changed without editing Python. |
| Gate 1 blocks clear restricted input; Gate 2 checks spoken output; a background audit records possible leaks. | Trusting the prompt or one LLM classifier alone. | The two synchronous gates can stop text before it reaches TTS. The audit adds a review record without delaying a normal reply. |
| SQLite for slots, JSONL plus final JSON for calls. | A hosted database for this local demo. | A single file is easy to run locally; JSONL can be recovered after an interrupted write. SQLite enforces the booking uniqueness rule. |
| The `AgentServer` entrypoint is module-level. | A nested function inside `create_server()`. | The nested function could not be imported by Linux process workers. The module-level callback is covered by a pickling test. |

The worker has a 90-second job drain and a 30-second process cleanup window. Compose gives shutdown
150 seconds. The settings were verified against the installed LiveKit Agents 1.9.3 package.
