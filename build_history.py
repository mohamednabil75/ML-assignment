"""Build customer_history.csv (customer_id,completed_trips) for policy.py.
python build_history.py <your_CairoGo_pack_folder>
completed_trips = number of requests of that customer with request_failed == 0 in trips.csv + recent_labelled.csv."""
import os, sys, pandas as pd
pack = sys.argv[1]
frames = [pd.read_csv(os.path.join(pack, f), usecols=["customer_id", "request_failed"]) for f in ("trips.csv", "recent_labelled.csv")]
df = pd.concat(frames, ignore_index=True)
done = df[df.request_failed == 0]
hist = done.groupby("customer_id").size().rename("completed_trips").reset_index()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "customer_history.csv")
hist.to_csv(out, index=False)
print("wrote customer_history.csv", len(hist), "customers")
