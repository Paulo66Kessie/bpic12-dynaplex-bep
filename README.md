# bpic12-dynaplex-bep
Dynamic task assignment of resources to case activities after a case arrives in a financial institution using dynaplex.

Before running the simulation, extract financial_log.zip and place financial_log.csv beside the v16 Python script. The simulation reads the extracted CSV, not the ZIP.

First time in terminal paste and run this: 
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt

Open PowerShell in the project folder and make sure financial_log.csv is in the same folder as the Python script. To run the six-policy comparison over 100 matched replications, set BASELINE_SEEDS = range(42, 142) in the script, then run:

.\.venv\Scripts\python.exe ".\BPIC12_DynaPlex_MDP_Final_v16_Comments_Added.py" --mode paired --csv ".\financial_log.csv"

To change the default number of replications, edit BASELINE_SEEDS. For example, range(42, 45) runs 3 replications. Python excludes the last number in the range.
