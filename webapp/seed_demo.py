"""
Optional: fill the database with demo records so the Dashboard and History pages
have data to show during the presentation.

It adds the 61 TEST-SET patients (real UCI patients the models never trained on)
with made-up names, spread over the last 14 days.

Run from the project folder:   python webapp/seed_demo.py
Remove demo data later:        python webapp/seed_demo.py --clear
"""
import random
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as web  # noqa: E402  (loads models and creates the database)
import database as db  # noqa: E402

FIRST = ["Ramesh", "Sunita", "Anil", "Kavita", "Suresh", "Meena", "Rajesh", "Pooja", "Vijay",
         "Asha", "Prakash", "Neha", "Mahesh", "Rekha", "Sanjay", "Anjali", "Deepak", "Lata",
         "Manoj", "Priya", "Ashok", "Swati", "Dinesh", "Geeta", "Ravi", "Shobha"]
LAST = ["Patil", "Sharma", "Deshmukh", "Kulkarni", "Joshi", "Pawar", "Shinde", "Iyer",
        "Gupta", "Naik", "More", "Jadhav", "Rao", "Mehta", "Kale", "Shah"]
TAG = "[demo]"


def clear():
    con = sqlite3.connect(db.DB_PATH)
    n = con.execute("DELETE FROM predictions WHERE notes = ?", (TAG,)).rowcount
    con.commit()
    con.close()
    print(f"Removed {n} demo records.")


def seed():
    test = pd.read_csv(web.OUTPUT_DIR / "test_set.csv")
    rng = random.Random(7)
    con = sqlite3.connect(db.DB_PATH)
    admin_id = con.execute("SELECT id FROM users WHERE role = 'admin' ORDER BY id").fetchone()[0]
    cols = (["user_id", "patient_name", "patient_code", "phone", "notes"] + db.FEATURE_COLUMNS
            + ["svm_prob", "rf_prob", "lr_prob", "votes", "avg_prob", "risk_level", "result",
               "created_at"])
    rows = []
    for i, rec in test.iterrows():
        values = {c: (float(rec[c]) if c in web.NUMERIC_INPUTS else int(rec[c]))
                  for c in db.FEATURE_COLUMNS}
        res = web.predict(values)
        p = {m["name"]: m["prob"] for m in res["models"]}
        first = rng.choice(FIRST)
        when = (datetime.now() - timedelta(days=rng.randint(0, 13), hours=rng.randint(0, 8),
                                           minutes=rng.randint(0, 59)))
        rows.append([admin_id, f"{first} {rng.choice(LAST)}", f"OPD-{1001 + i}",
                    f"9{rng.randint(100000000, 999999999)}", TAG]
                    + [values[c] for c in db.FEATURE_COLUMNS]
                    + [p["SVM"], p["Random Forest"], p["Logistic Regression"], res["votes"],
                       res["avg"], res["level"], int(res["disease"]),
                       when.strftime("%Y-%m-%d %H:%M:%S")])
    rows.sort(key=lambda r: r[-1])
    con.executemany(f"INSERT INTO predictions ({', '.join(cols)}) "
                    f"VALUES ({', '.join('?' * len(cols))})", rows)
    con.commit()
    con.close()
    print(f"Added {len(rows)} demo records. Start the website and open the Dashboard.")


if __name__ == "__main__":
    clear() if "--clear" in sys.argv else seed()
