# AI-Powered Railway Traffic Simulator
Discrete-event simulation (SimPy) of a single-line railway section modelled as a
NetworkX graph, with FCFS, rule-based and PPO dispatching, a live dashboard,
and SQLite run history.

## Features
- Two-way traffic, loop lengths, disruptions, timetable CSV import
- PPO agent (pure NumPy) deciding hold-or-go at stations
- Live Flask dashboard with pause, speed and event injection

## Run
pip install -r requirements.txt
python app.py
Open http://localhost:5000

## Retrain the PPO agent
python train.py --seconds 300

## Note
Decision-support simulation only, not a certified railway control system.

![Dashboard](UI_Screenshot.png)
