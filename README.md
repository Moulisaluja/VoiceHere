# VoiceHere

VoiceHere is a real-time AI voice support agent for e-commerce businesses. It answers incoming phone calls, understands a caller's speech, retrieves live order and product information, speaks natural responses, handles interruptions, and escalates eligible requests to a human support team.

Built for Indian customer support conversations, the agent can respond naturally in English, Hindi, or Hinglish and is currently tailored for the Drumzz / ECKOWOODS product experience.

## What VoiceHere does

- Answers incoming calls through Plivo and a bidirectional WebSocket audio stream.
- Converts caller speech to text in real time with Sarvam AI streaming speech-to-text.
- Generates concise, voice-friendly support responses with Groq-hosted Llama models.
- Looks up Shopify orders using a customer's last four digits.
- Retrieves product details and presents short, spoken summaries.
- Transfers requests to a configured human phone number when escalation is appropriate.
- Ends the call after a clear goodbye or completion signal.
- Interrupts its own response when a caller starts speaking, enabling barge-in behavior.
- Records caller transcripts, agent responses, Plivo events, and call state in Supabase.
- Exposes a call-details API for a dashboard or external frontend.

## Key strengths

- **Real-time bidirectional voice:** Streams 8 kHz mulaw audio with Plivo and supports a continuous call experience.
- **Low-latency response handling:** Runs an LLM response in a lock-protected async task and cancels stale responses during interruptions.
- **Human escalation:** Uses Plivo REST transfer with configurable dial timeout and call-result handling.
- **Resilient infrastructure:** Database writes are performed in the background so Supabase outages do not interrupt live calls.
- **Reliable audio playback:** Caches the greeting and repeated TTS responses, with silence fallback for synthesis failures.
- **Structured agent decisions:** Uses strict JSON output for separate reply, escalation, and call-ending controls.
- **Conversation context:** Retains the last few caller/assistant exchanges for each active call.
- **Phone-number privacy:** Requests only the last four digits of an order number instead of the complete identifier.
- **Deployment ready:** Includes a FastAPI/Uvicorn server, Railway configuration, and Procfile support.

## Technology stack

| Area | Technology |
|---|---|
| Web server | Python, FastAPI, Uvicorn |
| Telephony | Plivo Voice API and bidirectional media streams |
| Speech-to-text | Sarvam AI realtime streaming |
| Text-to-speech | Sarvam AI Bulbul v3 |
| AI reasoning | Groq-hosted Llama models |
| E-commerce | Shopify Admin API |
| Persistence and call logs | Supabase REST API |
| HTTP networking | HTTPX |
| Audio transport | 8 kHz mulaw over WebSocket |
| Hosting | Railway |

## How a call flows

1. Plivo receives an incoming call and sends a POST request to `/incoming-call`.
2. The server verifies the Plivo V3 signature and returns XML that opens a media stream.
3. Plivo starts a bidirectional WebSocket at `/media-stream`.
4. Caller mulaw audio is converted to 16 kHz PCM and sent to Sarvam's realtime STT service.
5. Sarvam emits partial and final transcripts.
6. Partial speech can immediately cancel an active agent response.
7. The final transcript goes to the Groq model together with recent conversation context.
8. If a four-digit order suffix or email is detected, the agent checks Shopify before replying.
9. The response is converted to mulaw TTS and sent back to Plivo.
10. The agent escalates, hangs up, or waits for the next caller response according to the structured LLM decision.

## Project structure

```text
main.py       FastAPI app, Plivo webhooks, WebSocket media stream, call lifecycle
config.py     Environment loading and startup configuration validation
llm.py        Groq prompts, conversation state, order lookup context, structured replies
stt.py        Sarvam realtime speech-to-text streaming
tts.py        Sarvam text-to-speech and response caching
shopify.py    Shopify authentication and order/product lookup helpers
database.py   Supabase transcript and event persistence
tests/        Resilience and call-cancellation test cases
railway.toml  Railway build and start configuration
DEPLOYMENT.md Detailed Railway and Plivo deployment steps
```

## Requirements

- Python 3.10 or newer
- A Plivo account and Voice application
- A publicly reachable HTTPS server
- Sarvam AI API access
- A Groq API key
- Optional Shopify Admin API credentials
- Optional Supabase project credentials
- Railway or another ASGI-compatible hosting provider

## Local setup

1. Clone the repository and enter the project directory:

   ```bash
   git clone https://github.com/Moulisaluja/VoiceHere.git
   cd VoiceHere
   ```

2. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Create a `.env` file:

   ```dotenv
   # Plivo
   PLIVO_AUTH_ID=your_plivo_auth_id
   PLIVO_AUTH_TOKEN=your_plivo_auth_token

   # AI speech
   SARVAM_API_KEY=your_sarvam_api_key
   GROQ_API_KEY=your_groq_api_key
   LLM_MODEL_NAME=llama-3.1-8b-instant

   # Public server
   SERVER_URL=https://your-public-domain.example

   # Human escalation
   ESCALATE_PHONE=+91XXXXXXXXXX
   ESCALATE_CALLER_ID=

   # Optional Shopify Admin API
   SHOPIFY_STORE=your-store.myshopify.com
   SHOPIFY_CLIENT_ID=your_shopify_client_id
   SHOPIFY_CLIENT_SECRET=your_shopify_client_secret

   # Optional Supabase logging
   SUPABASE_URL=https://your-project.supabase.co
   SUPABASE_SERVICE_KEY=your_supabase_service_role_key

   # Optional API protection for the dashboard call-details endpoint
   RAILWAY_API_TOKEN=your_dashboard_bearer_token
   ```

4. Start the server:

   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```

5. Verify the service:

   ```bash
   curl http://localhost:8000/health
   ```

   The response should be:

   ```json
   {"status": "ok", "service": "voice-agent"}
   ```

## Environment variables

| Variable | Required | Purpose |
|---|---|---|
| `PLIVO_AUTH_ID` | Yes | Plivo account authentication |
| `PLIVO_AUTH_TOKEN` | Yes | Plivo signature verification and REST API calls |
| `SARVAM_API_KEY` | Yes | Realtime STT and TTS synthesis |
| `GROQ_API_KEY` | Yes | Groq language model access |
| `SERVER_URL` | Yes | Public HTTPS origin used in Plivo XML and WebSocket URLs |
| `ESCALATE_PHONE` | Yes | Destination phone number for human-agent transfers |
| `ESCALATE_CALLER_ID` | No | Optional caller ID for transfer calls |
| `LLM_MODEL_NAME` | No | Groq model; defaults to `llama-3.1-8b-instant` |
| `GROQ_REQUEST_TIMEOUT` | No | LLM request timeout in seconds; defaults to `4` |
| `GROQ_JSON_MAX_TOKENS` | No | Maximum response tokens; defaults to `512` |
| `PUBLIC_URL` | No | Overrides `SERVER_URL` for generated public callback URLs |
| `SHOPIFY_STORE` | For Shopify | Store hostname, such as `your-store.myshopify.com` |
| `SHOPIFY_CLIENT_ID` | For Shopify | Shopify app client ID |
| `SHOPIFY_CLIENT_SECRET` | For Shopify | Shopify app client secret |
| `SUPABASE_URL` | For logging | Supabase project REST URL |
| `SUPABASE_SERVICE_KEY` | For logging | Supabase service-role key |
| `RAILWAY_API_TOKEN` | No | Protects `GET /calls/{call_id}` with bearer authentication |

`DEEPGRAM_API_KEY` appears in the configuration/deployment compatibility notes, but the active realtime implementation uses `SARVAM_API_KEY` for STT and TTS.

## Plivo configuration

Create or configure a Plivo Voice application with the following answers:

- **Answer URL:** `https://your-public-domain.example/incoming-call`
- **Answer method:** `POST`
- **Hangup URL:** `https://your-public-domain.example/plivo/hangup`
- **Hangup method:** `POST`

The server also exposes `/plivo/transfer_xml` and `/plivo/dial_result` for human-call transfers. Both endpoints validate Plivo's V3 request signature.

For a full Railway setup, including public domains and CLI commands, see [DEPLOYMENT.md](DEPLOYMENT.md).

## API surface

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` / `POST` | `/health` | Service health check |
| `GET` | `/` | Plain-text service status |
| `POST` | `/incoming-call` | Plivo answer webhook; returns media-stream XML |
| `WebSocket` | `/media-stream` | Bidirectional call audio stream |
| `POST` | `/plivo/hangup` | Receive and persist call-hangup events |
| `POST` | `/plivo/transfer_xml` | Provide the Plivo dial instruction for escalations |
| `POST` | `/plivo/dial_result` | Return a result after a transfer attempt |
| `GET` | `/calls/{call_id}` | Retrieve transcript, events, and Plivo logs |

`GET /calls/{call_id}` accepts `Authorization: Bearer <RAILWAY_API_TOKEN>` when `RAILWAY_API_TOKEN` is configured.

## Supabase data

When Supabase is configured, VoiceHere writes to:

- `transcripts` — caller and assistant messages
- `plivo_logs` — incoming calls, stream state, transcripts, responses, hangups, and transfer events

Supabase errors are isolated from the live call. The active voice session continues even if persistence fails or is unavailable.

## Testing

Run the available unit tests with:

```bash
python -m unittest discover -s tests -v
```

The tests cover call-cancellation playback behavior and LLM fallback/resilience behavior.

## Deployment

Deploy with Railway or any platform that supports Python ASGI applications:

```bash
railway up
```

Configure the environment variables above, generate a public HTTPS domain, set `SERVER_URL` to that domain, and point the Plivo Voice application to `/incoming-call`.

See [DEPLOYMENT.md](DEPLOYMENT.md) for the complete deployment workflow.
