# VoiceHere — Railway Deployment Guide

## One-time setup

### 1. Install Railway CLI
```bash
npm install -g @railway/cli
```

### 2. Login
```bash
railway login
```

### 3. Initialise project (first time only)
```bash
railway init
```
Choose "Empty Project" when prompted. Give it a name e.g. `voicehere`.

### 4. Set all environment variables
```bash
railway variables set PLIVO_AUTH_ID=your_value
railway variables set PLIVO_AUTH_TOKEN=your_value
railway variables set DEEPGRAM_API_KEY=your_value
railway variables set GROQ_API_KEY=your_value
railway variables set SHOPIFY_STORE=your_value
railway variables set SHOPIFY_TOKEN=your_value
railway variables set ESCALATION_PHONE=+91XXXXXXXXXX
```
Leave SERVER_URL for the next step.

### 5. First deploy
```bash
railway up
```

### 6. Generate your permanent public URL
```bash
railway domain
```
Copy the URL shown e.g. `https://voicehere-production.up.railway.app`

### 7. Set SERVER_URL and redeploy
```bash
railway variables set SERVER_URL=https://voicehere-production.up.railway.app
railway up
```

---

## Verify deployment

### Test the webhook responds correctly
```bash
curl -X POST https://voicehere-production.up.railway.app/incoming-call
```
Expected response: Plivo XML containing your WebSocket URL.

### Test health check
```bash
curl https://voicehere-production.up.railway.app/health
```
Expected: `{"status":"ok","service":"voice-agent"}`

---

## Connect Plivo

1. Log into Plivo console → Voice → Applications
2. Open your application
3. Set Answer URL to:
   `https://voicehere-production.up.railway.app/incoming-call`
4. Method: POST
5. Save

---

## Make a real test call

Call your Plivo DID number from your phone.
Watch live logs:
```bash
railway logs
```
You should see:
- `Incoming call received, opening WebSocket stream`
- `Call started - Call ID: ...`
- `Received audio chunk: X bytes`

At this stage you will hear your own voice echoed back (Phase 2 echo test).

---

## Redeploy after code changes

Every time you update code locally:
```bash
git add .
git commit -m "describe your change"
git push
railway up
```

---

## Useful Railway commands

| Command | What it does |
|---|---|
| `railway up` | Deploy current code |
| `railway logs` | Stream live logs |
| `railway logs --tail 100` | Last 100 log lines |
| `railway variables` | List all env vars |
| `railway domain` | Show your public URL |
| `railway status` | Deployment status |
