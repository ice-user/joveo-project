# Sample runs (not generated yet)

Samples must come from real Adzuna and model calls, so they need your keys in `.env`. Then run:

```powershell
python cli.py "Data Analyst" "Bangalore" --out samples/clear_data_analyst_bangalore
```

This request is expected to run without any question.

```powershell
python cli.py "Engineer" "Texas" --out samples/ambiguous_engineer_texas
```

This one should pause and ask which kind of engineer and which city.

Each folder gets `brief.json`, `brief.md` and `transcript.md`. Read them before committing.
