# Putting CardioPredict online (free) — PythonAnywhere

This gives your website a public link like `https://yourname.pythonanywhere.com`
that ma'am can open from any phone or laptop. Takes about 15 minutes.

## 1. Create an account
Go to **https://www.pythonanywhere.com** → *Pricing & signup* → **Create a Beginner account** (free).
Your username becomes part of the link, e.g. `vaishnavi` → `vaishnavi.pythonanywhere.com`.

## 2. Upload the project
1. Zip the `heart_disease_project` folder on your laptop.
2. In PythonAnywhere open the **Files** tab → **Upload a file** → upload the zip.
3. Open the **Consoles** tab → **Bash**, and run:
   ```
   unzip heart_disease_project.zip
   cd heart_disease_project
   pip install --user -r requirements.txt
   python run_all.py
   ```
   (`run_all.py` retrains the models with the server's scikit-learn version — about 1–2 minutes.)

## 3. Create the web app
1. Open the **Web** tab → **Add a new web app** → *Next* → **Manual configuration**
   → choose the newest **Python 3.x** → *Next*.
2. In the **Code** section set:
   - **Source code:** `/home/YOURUSERNAME/heart_disease_project/webapp`
   - **Working directory:** `/home/YOURUSERNAME/heart_disease_project`
3. Click the **WSGI configuration file** link, delete everything in it and paste:
   ```python
   import sys
   path = "/home/YOURUSERNAME/heart_disease_project/webapp"
   if path not in sys.path:
       sys.path.insert(0, path)
   from app import app as application
   ```
   Replace `YOURUSERNAME` with your PythonAnywhere username. Click **Save**.
4. In the **Static files** section add:
   - URL: `/static/` → Directory: `/home/YOURUSERNAME/heart_disease_project/webapp/static`
5. Click the green **Reload** button at the top.

## 4. Open it
Visit `https://YOURUSERNAME.pythonanywhere.com` and log in with `admin` / `admin123`.

**Change the admin password idea:** create your own account from the *Create account* page
for the demo, or tell ma'am the demo login.

### Optional: demo data online
In the Bash console:
```
cd heart_disease_project
python webapp/seed_demo.py
```
then press **Reload** on the Web tab.

### Notes
- Free accounts must click **"Run until 3 months from today"** on the Web tab once every
  3 months, or the site is switched off.
- If you see an error page, open the **Web** tab → **Error log** (bottom of the page) and
  send the last lines for help.
