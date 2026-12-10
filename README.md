# Nifty 250 Stock Tracker (GitHub Actions)

**Step 1:** the model researches the whole Nifty LargeMidcap 250 and picks the 5 best stocks to watch (`reports/SCREENING.md`, re-done weekly).
**Step 2:** it tracks those 5 5x/day (07:00, 09:00, 13:00, 15:00, 19:00 IST) for ~6 months.
Reads news (deals, products, management, regulatory, results), 3-year price history and fundamentals, then
writes **BUY / HOLD / SELL** (or ADD / HOLD / EXIT for stocks you own) to `reports/`.

## Setup (5 minutes)
1. Create a new GitHub repo, upload all these files (keep the `.github` folder).
2. Repo -> Settings -> Secrets and variables -> Actions -> New secret: `ANTHROPIC_API_KEY`
   (optional variable `CLAUDE_MODEL`, default `claude-sonnet-5-5`). Without the key it still runs on rule-based scoring.
3. Settings -> Actions -> General -> Workflow permissions -> **Read and write**.
4. Edit `config.yaml` only if needed: add stocks you already own under `portfolio` (they use up slots out of the 5); the rest are chosen automatically.
5. Actions tab -> "Stock Tracker" -> Run workflow (set force_rescreen = true for the first run; screening takes ~10-20 min).

## Output
- `reports/<SYMBOL>/latest.md` full report; `history.csv` every run's signal/score (for 6-month trend)
- `reports/SUMMARY.md` ranking of your 5 stocks

## Notes
- GitHub cron can run 5-30 min late and is not true 24x7. No news is missed: each run searches the last 1-14 days
  and de-duplicates against `data/state.json`.
- Scheduled workflows pause after 60 days of repo inactivity; the bot's commits keep it active.
- Picks refresh every `rescreen_every_days` (default 7); history of old picks stays in `reports/<SYMBOL>/`.
- Signals are rule-based + AI summaries, not guaranteed predictions or financial advice.
