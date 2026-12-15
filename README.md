# AI-Powered Railway Traffic Simulator
![Dashboard](UI_Screenshot.png)
Built an AI-powered railway traffic simulator using NetworkX and SimPy, modeling stations/tracks as a graph and running discrete-event train simulations with a priority-based AI dispatch algorithm that reduced average delay.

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

# Result
PPO reduced average delay by roughly 39% versus FCFS and matched the rule-based policy.


