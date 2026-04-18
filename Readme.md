HOW TO RUN THE WEATHER FORECASTING SYSTEM

Requirements:
- Python 3.8 or higher
- Internet connection

Steps to run:

1. Extract this zip file to a folder

2. Open terminal/command prompt in that folder

3. Create virtual environment:
   Windows: python -m venv venv
   Mac/Linux: python3 -m venv venv

4. Activate virtual environment:
   Windows: venv\Scripts\activate
   Mac/Linux: source venv/bin/activate

5. Install requirements:
   pip install -r requirements.txt

6. Train the model:
   python train_model.py

7. Run the dashboard:
   python app.py

8. Open browser to: http://127.0.0.1:5000