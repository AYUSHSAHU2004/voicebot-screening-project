# Sentiment review set

Label the caller turns in `caller_turns.csv` by filling `your_label` with positive, neutral or
negative. Do this without opening `bot_labels_hidden.csv`. Match your labels by `sample_id`, then
compare against the separate key.

The current 30 rows come from saved LiveKit call logs and are phone/email masked. Those calls were
recorded before Phase 38 added sentiment to the Phase 21 audit, so the current answer key has no
bot labels. The exporter leaves missing historical labels blank rather than inventing them. After
new calls produce Phase 38 audit results, run:

```powershell
.venv\Scripts\python.exe -m scripts.export_sentiment_review
```

This refreshes both CSVs from the call records. If you have filled `your_label`, save a copy before
refreshing because the exporter rewrites the blind CSV. Keep the answer key closed until you finish
your labels.
